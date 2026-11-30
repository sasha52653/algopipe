"""Cross-asset sequence model with richer return types and self-supervised pretraining (GPU pod).

  python3 seq2.py build                 # extra channels on top of seq.py's build -> cache/seq2_panel.npz
  python3 seq2.py pretrain              # masked-patch pretraining checkpoints (each uses data before its cutoff only)
  python3 seq2.py fit VARIANT           # X1 | X2 | X3 on the development window -> out/seq2_{VARIANT}_dev.npz

Per coin and bar, 10 channels over the last 180 4h bars (30 days, 30 daily patches of 6 bars) + a data mask:
raw log return, residual return (minus BTC and alt-index betas), cross-sectional rank of the bar's return among all
coins, high-low range, close location, relative dollar volume, taker imbalance, relative trade count, BTC return,
alt-index return (returns and range scaled by the coin's current volatility).
A temporal transformer encodes each coin; a second transformer attends across all coins in the same bar.
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
import neutral as N, bpanel as B, blong as L, seq as Q

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = f"{HERE}/cache"
HOUR = Q.HOUR
LW, PS = 180, 6                    # window bars, bars per patch
NP = LW // PS
DEV = Q.DEV
SMALL = os.environ.get("SEQ2_SMALL") == "1"          # CPU smoke test
VARIANTS = {"X1": dict(pre=False, hand=False), "X2": dict(pre=True, hand=False), "X3": dict(pre=True, hand=True)}
PRE_CUTS = [Q.DEV_FROM + pd.Timedelta(days=d) for d in (0, 180, 360, 540, 720, 900, 1080)]


def cmd_build():
    if not os.path.exists(f"{CACHE}/seq_rows.npz"):
        Q.cmd_build()
    W = B.load_binance()
    P = N.extend(B.BPanel(W, pd.Timestamp("2019-11-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))); del W; gc.collect()
    c, h, l = P.close, P.high, P.low
    btc = P.lret[P.factor]; alt = np.log1p(P.altret)
    resid = P.lret.sub(P.bf.mul(btc, axis=0)).sub(P.ba.mul(alt, axis=0))
    xsr = P.lret.rank(axis=1, pct=True) - 0.5
    dv = np.log((P.vol * c).replace(0, np.nan)); cnt = np.log(P.flow["count"].replace(0, np.nan))
    chans = [P.lret, resid, xsr, np.log(h / l), (c - l) / (h - l).replace(0, np.nan) - 0.5,
             dv - dv.rolling(180, min_periods=30).median(), 2 * P.flow["taker_buy_volume"] / P.vol.replace(0, np.nan) - 1,
             cnt - cnt.rolling(180, min_periods=30).median()]
    T, Na = c.shape
    C = np.stack([x.values.astype(np.float32) for x in chans] +
                 [np.broadcast_to(btc.values[:, None], (T, Na)).astype(np.float32), np.broadcast_to(alt.values[:, None], (T, Na)).astype(np.float32)])
    old = np.load(f"{CACHE}/seq_panel.npz")
    assert np.array_equal(old["idx"], P.idx.as_unit("ns").asi8), "panel index differs from seq.py build"
    np.savez(f"{CACHE}/seq2_panel.npz", C=C.astype(np.float16), sig=P.sigma.values.astype(np.float32), idx=old["idx"])
    print("seq2 channels", C.shape, flush=True)


class Data:
    SCALE = (0, 1, 3, 8, 9)            # channels divided by the coin's current volatility

    def __init__(self):
        p = np.load(f"{CACHE}/seq2_panel.npz"); r = np.load(f"{CACHE}/seq_rows.npz", allow_pickle=False)
        self.C = torch.from_numpy(p["C"].astype(np.float32)).to(DEV); self.sig = torch.from_numpy(p["sig"]).to(DEV)
        self.idx = p["idx"]; self.r = {k: r[k] for k in r.files}; self.ar = torch.arange(LW, device=DEV)
        self.cin = self.C.shape[0] + 1

    def window(self, ti, ai):
        ti = torch.as_tensor(ti, device=DEV); ai = torch.as_tensor(ai, device=DEV)
        idx = (ti[:, None] - (LW - 1) + self.ar).clamp(min=0)
        x = self.C[:, idx, ai[:, None]].permute(1, 2, 0).clone()                # (B, LW, C)
        s = self.sig[ti, ai].clamp(min=1e-4)[:, None]
        for k in self.SCALE:
            x[..., k] = x[..., k] / s
        m = torch.isfinite(x[..., :1]).float()
        x = torch.cat([torch.nan_to_num(x, 0.0).clamp(-10, 10), m], -1)
        return x.reshape(len(ti), NP, PS * self.cin)


class TempEnc(nn.Module):
    def __init__(self, din, d=64):
        super().__init__()
        self.patch = nn.Linear(din, d); self.pos = nn.Parameter(torch.zeros(1, NP, d)); self.mtok = nn.Parameter(torch.zeros(d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), 2)

    def forward(self, x, mask=None):
        h = self.patch(x)
        if mask is not None:
            h = torch.where(mask[..., None], self.mtok.expand_as(h), h)
        return self.enc(h + self.pos)


class CrossModel(nn.Module):
    def __init__(self, din, n_hand=0, d=64):
        super().__init__()
        self.te = TempEnc(din, d)
        self.hand = nn.Sequential(nn.Linear(n_hand, 64), nn.SiLU(), nn.Dropout(0.2)) if n_hand else None
        self.proj = nn.Linear(2 * d + (64 if n_hand else 0), d)
        self.xs = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, valid, hx=None):               # x (Nb*K, NP, din) for valid slots only
        z = self.te(x); e = torch.cat([z.mean(1), z[:, -1]], 1)
        if self.hand is not None:
            e = torch.cat([e, self.hand(hx)], 1)
        e = self.proj(e)
        Nb, K = valid.shape
        E = torch.zeros(Nb, K, e.shape[1], device=e.device, dtype=e.dtype); E[valid] = e
        out = self.head(self.xs(E, src_key_padding_mask=~valid)).squeeze(-1)
        return out[valid]


# ------------------------------------------------------------------------------------------------ pretraining
def cmd_pretrain():
    D = Data(); T, Na = D.C.shape[1:]
    close_ok = torch.isfinite(D.C[0]).cpu().numpy()                             # bars where the coin traded
    os.makedirs(f"{CACHE}/pre", exist_ok=True)
    idx = pd.to_datetime(D.idx, utc=True)
    for cut in PRE_CUTS:
        path = f"{CACHE}/pre/te_{cut.date()}.pt"
        if os.path.exists(path):
            continue
        hi = int(idx.searchsorted(cut - pd.Timedelta(hours=4 * 19)))            # windows end before cut minus purge
        tis = np.arange(LW, hi, 6 if not SMALL else 60)
        pairs = np.array([(t, a) for t in tis for a in np.nonzero(close_ok[t])[0]])
        torch.manual_seed(0); np.random.seed(0)
        te = TempEnc(PS * D.cin).to(DEV); dec = nn.Linear(64, PS * D.cin).to(DEV)
        opt = torch.optim.AdamW(list(te.parameters()) + list(dec.parameters()), lr=1e-3, weight_decay=1e-4)
        t0 = time.time(); bs = 2048 if not SMALL else 256
        for ep in range(2 if not SMALL else 1):
            perm = np.random.permutation(len(pairs))[: (len(pairs) if not SMALL else 2048)]
            tot = 0.0
            for i in range(0, len(perm), bs):
                b = pairs[perm[i:i + bs]]
                x = D.window(b[:, 0], b[:, 1])
                m = torch.rand(x.shape[:2], device=DEV) < 0.3
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                    rec = dec(te(x, m)).float()
                loss = ((rec - x) ** 2)[m].mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
            print(f"pretrain cut {cut.date()} epoch {ep + 1} pairs {len(pairs)} loss {tot / max(1, len(perm) // bs):.4f} {round(time.time() - t0)} s", flush=True)
        torch.save(te.state_dict(), path)
    print("PRETRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------ fine-tuning
def bar_groups(rows_idx, ti):
    """Group row indices by bar -> (bars, K) padded index matrix (-1 = empty)."""
    df = pd.DataFrame({"r": rows_idx, "t": ti[rows_idx]}).sort_values(["t", "r"])
    g = [v.values for _, v in df.groupby("t")["r"]]
    K = max(len(x) for x in g); M = -np.ones((len(g), K), dtype=np.int64)
    for i, x in enumerate(g):
        M[i, :len(x)] = x
    return M


def fit_block(D, tr, te_mask, var, block_start, seeds=(0, 1, 2), max_epochs=10, patience=2, nb=16):
    r = D.r; t = r["t"]
    trows = np.nonzero(tr)[0]; cut = np.quantile(t[trows], 0.9)
    G_tr, G_va, G_te = bar_groups(trows[t[trows] <= cut], r["ti"]), bar_groups(trows[t[trows] > cut], r["ti"]), bar_groups(np.nonzero(te_mask)[0], r["ti"])
    y = torch.from_numpy(np.nan_to_num(r["y18"].astype(np.float32))).to(DEV)
    HX = None
    if var["hand"]:
        hp = Q.hand_prep(r["X"][tr]); HX = hp(r["X"])
    ck = None
    if var["pre"]:
        ok = [c for c in PRE_CUTS if c.value <= block_start]
        ck = f"{CACHE}/pre/te_{ok[-1].date()}.pt"
    out = np.zeros(len(r["t"])); cnt = 0

    def run(m, G, train=False, opt=None):
        tot, n, preds = 0.0, 0, []
        order = np.random.permutation(len(G)) if train else np.arange(len(G))
        for i in range(0, len(G), nb):
            g = torch.as_tensor(G[order[i:i + nb]], device=DEV); valid = g >= 0; rows = g[valid]
            x = D.window(r["ti"][rows.cpu().numpy()], r["ai"][rows.cpu().numpy()])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"), torch.set_grad_enabled(train):
                p = m(x, valid, HX[rows] if HX is not None else None).float()
            if train:
                loss = ((p - y[rows]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            else:
                tot += float(((p - y[rows]) ** 2).sum()); n += len(rows); preds.append((rows.cpu().numpy(), p.detach().cpu().numpy()))
        return tot / max(n, 1), preds
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        m = CrossModel(PS * D.cin, 64 if var["hand"] else 0).to(DEV)
        if ck:
            m.te.load_state_dict(torch.load(ck, map_location=DEV))
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4 if ck else 1e-3, weight_decay=1e-4)
        best, state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            m.train(); run(m, G_tr, True, opt)
            m.eval(); v, _ = run(m, G_va)
            if v < best - 1e-5:
                best, state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(state); m.eval()
        _, preds = run(m, G_te)
        for rows, p in preds:
            out[rows] += p
        cnt += 1
    return out / cnt


def cmd_fit(name):
    var = VARIANTS[name]; D = Data(); r = D.r; t = r["t"]
    a, z = Q.DEV_FROM.value, Q.DEV_TO.value
    test = (t >= a) & (t < z); sub = L.subsample(t) & np.isfinite(r["y18"])
    pred = np.full(len(t), np.nan); t0 = time.time()
    blocks = L.blocks_from(a, z, 60)[: (1 if SMALL else None)]
    for k, (s, e) in enumerate(blocks):
        tr = sub & (t <= s - 19 * 4 * HOUR); te = test & (t >= s) & (t < e)
        if SMALL:
            tr &= t > s - 40 * 24 * HOUR; te &= t < s + 2 * 24 * HOUR
        if tr.sum() < (5000 if not SMALL else 100) or te.sum() == 0:
            continue
        p = fit_block(D, tr, te, var, s, seeds=(0,) if SMALL else (0, 1, 2), max_epochs=1 if SMALL else 10)
        pred[te] = p[te]
        print(f"{name} block {k + 1}/{len(blocks)} train {int(tr.sum())} test {int(te.sum())} | {round(time.time() - t0)} s", flush=True)
    np.savez(f"{HERE}/out/seq2_{name}_dev.npz", t=t[test], sym=r["sym"][test], pred=pred[test].astype(np.float32))
    print("FIT DONE", name, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    {"build": cmd_build, "pretrain": cmd_pretrain, "fit": lambda: cmd_fit(sys.argv[2])}[sys.argv[1]]()
