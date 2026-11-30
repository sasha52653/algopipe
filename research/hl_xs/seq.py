"""Sequence model on raw 4h bars (runs on a GPU pod).  Same rows, target and walk-forward as the current model.

  python3 seq.py build            # rows (same code path as the current model) + per-bar raw channels -> cache/seq_*.npz
  python3 seq.py fit MODEL WIN    # MODEL = seq | hybrid ; WIN = dev | binance | hl(not built here) -> out/seq_{MODEL}_{WIN}.npz

Inputs per row: the coin's last 84 bars (14 days) of 9 raw channels plus a data mask:
log return, high-low range, close location, relative dollar volume, taker imbalance, relative trade count,
BTC return, alt-index return (returns and range scaled by the coin's current volatility).
'hybrid' also gets the current model's 64 hand-built features.
"""
import gc, hashlib, json, os, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
import study as S, neutral as N, bpanel as B, bpanel2 as B2, blong as L

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = f"{HERE}/cache"
HOUR = 3600 * 10 ** 9
L_WIN = 84
DEV_FROM, DEV_TO = L.F1_FROM, L.F1_TO
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checksum(r, m):
    h = hashlib.sha1()
    h.update(r["t"][m].tobytes()); h.update("|".join(r["sym"][m].astype(str)).encode())
    h.update(np.nan_to_num(np.round(r["y18"][m].astype(np.float64), 3)).tobytes())
    return h.hexdigest()


def cmd_build():
    os.makedirs(CACHE, exist_ok=True)
    W = B.load_binance()
    rows = B2.binance_rows(W, L.CHUNKS, extended=False)
    m = (rows["t"] >= DEV_FROM.value) & (rows["t"] < DEV_TO.value)
    print("dev rows", int(m.sum()), "checksum", checksum(rows, m), flush=True)
    P = N.extend(B.BPanel(W, pd.Timestamp("2019-11-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC")))
    del W; gc.collect()
    c, h, l = P.close, P.high, P.low
    dv = np.log((P.vol * c).replace(0, np.nan))
    cnt = np.log(P.flow["count"].replace(0, np.nan))
    ch = {
        "r": P.lret, "hl": np.log(h / l), "cl": (c - l) / (h - l).replace(0, np.nan) - 0.5,
        "lv": dv - dv.rolling(180, min_periods=30).median(),
        "tbi": 2 * P.flow["taker_buy_volume"] / P.vol.replace(0, np.nan) - 1,
        "cnt": cnt - cnt.rolling(180, min_periods=30).median(),
    }
    T, Na = c.shape
    C = np.stack([ch[k].values.astype(np.float32) for k in ("r", "hl", "cl", "lv", "tbi", "cnt")])
    mk = np.stack([np.broadcast_to(P.lret[P.factor].values[:, None], (T, Na)), np.broadcast_to(np.log1p(P.altret.values)[:, None], (T, Na))]).astype(np.float32)
    C = np.concatenate([C, mk])
    sig = P.sigma.values.astype(np.float32)
    ti = P.idx.get_indexer(pd.to_datetime(rows["t"], utc=True))
    pos = {a: i for i, a in enumerate(P.assets)}; ai = np.array([pos[s] for s in rows["sym"].astype(str)])
    assert (ti >= 0).all()
    np.savez(f"{CACHE}/seq_panel.npz", C=C.astype(np.float16), sig=sig, idx=P.idx.as_unit("ns").asi8)
    np.savez(f"{CACHE}/seq_rows.npz", X=rows["X"], t=rows["t"], sym=rows["sym"].astype(str), y18=rows["y18"], ti=ti, ai=ai)
    print("built: channels", C.shape, "rows", len(ti), flush=True)


class Seq(nn.Module):
    def __init__(self, cin=9, d=64, n_hand=0):
        super().__init__()
        self.inp = nn.Linear(cin, d); self.pos = nn.Parameter(torch.zeros(1, L_WIN, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.hand = nn.Sequential(nn.Linear(n_hand, 64), nn.SiLU(), nn.Dropout(0.2)) if n_hand else None
        self.head = nn.Sequential(nn.Linear(2 * d + (64 if n_hand else 0), 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, hx=None):
        z = self.enc(self.inp(x) + self.pos)
        e = torch.cat([z.mean(1), z[:, -1]], 1)
        if self.hand is not None:
            e = torch.cat([e, self.hand(hx)], 1)
        return self.head(e).squeeze(-1)


class Data:
    def __init__(self):
        p = np.load(f"{CACHE}/seq_panel.npz"); r = np.load(f"{CACHE}/seq_rows.npz", allow_pickle=False)
        self.C = torch.from_numpy(p["C"].astype(np.float32)).to(DEV)          # (9, T, N)
        self.sig = torch.from_numpy(p["sig"]).to(DEV)
        self.r = {k: r[k] for k in r.files}
        self.ar = torch.arange(L_WIN, device=DEV)

    def window(self, ti, ai):
        ti = torch.as_tensor(ti, device=DEV); ai = torch.as_tensor(ai, device=DEV)
        idx = (ti[:, None] - (L_WIN - 1) + self.ar).clamp(min=0)              # (B, L)
        x = self.C[:, idx, ai[:, None]].permute(1, 2, 0)                      # (B, L, 9)
        s = self.sig[ti, ai].clamp(min=1e-4)[:, None]
        x = x.clone()
        for k in (0, 1, 6, 7):
            x[..., k] = x[..., k] / s
        mask = torch.isfinite(x[..., :1]).float()
        x = torch.nan_to_num(x, 0.0).clamp(-10, 10)
        return torch.cat([x, mask], -1)


def hand_prep(Xtr):
    lo, hi = np.nanpercentile(Xtr, 1, axis=0), np.nanpercentile(Xtr, 99, axis=0)
    Xc = np.clip(Xtr, lo, hi); mu, sd = np.nanmean(Xc, 0), np.nanstd(Xc, 0) + 1e-8
    return lambda X: torch.from_numpy(np.nan_to_num((np.clip(X, lo, hi) - mu) / sd, nan=0.0).astype(np.float32)).to(DEV)


def fit_block(D, tr, te, hybrid, seeds=(0, 1, 2), max_epochs=8, patience=2, bs=4096):
    r = D.r; t_tr = r["t"][tr]
    va_m = t_tr > np.quantile(t_tr, 0.9)
    itr, iva = np.nonzero(tr)[0][~va_m], np.nonzero(tr)[0][va_m]
    y = torch.from_numpy(np.nan_to_num(r["y18"].astype(np.float32))).to(DEV)
    hp = hand_prep(r["X"][tr]) if hybrid else None
    HX = hp(r["X"]) if hybrid else None
    ite = np.nonzero(te)[0]; out = np.zeros(len(ite))
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        m = Seq(n_hand=64 if hybrid else 0).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        best, state, bad = np.inf, None, 0

        def pred(ids):
            m.eval(); o = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                for i in range(0, len(ids), 2048 if DEV.type == "cpu" else 16384):
                    b = ids[i:i + (2048 if DEV.type == "cpu" else 16384)]
                    o.append(m(D.window(r["ti"][b], r["ai"][b]), HX[b] if hybrid else None).float())
            return torch.cat(o)
        for ep in range(max_epochs):
            m.train(); perm = np.random.permutation(itr)
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                    loss = ((m(D.window(r["ti"][b], r["ai"][b]), HX[b] if hybrid else None).float() - y[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            v = float(((pred(iva) - y[iva]) ** 2).mean())
            if v < best - 1e-5:
                best, state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(state)
        out += pred(ite).cpu().numpy()
    return ite, out / len(seeds)


def cmd_fit(model, win):
    D = Data(); r = D.r; t = r["t"]
    hybrid = model == "hybrid"
    if win == "dev":
        a, z, days = DEV_FROM.value, DEV_TO.value, 60
    else:
        a, z, days = DEV_TO.value, int(t.max()) + 4 * HOUR, 60
    test = (t >= a) & (t < z)
    sub = L.subsample(t) & np.isfinite(r["y18"])
    pred = np.full(len(t), np.nan); t0 = time.time()
    for k, (s, e) in enumerate(L.blocks_from(a, z, days)):
        tr = sub & (t <= s - 19 * 4 * HOUR); te = test & (t >= s) & (t < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        ite, p = fit_block(D, tr, te, hybrid); pred[ite] = p
        print(f"{model} {win} block {k + 1} train {int(tr.sum())} test {int(te.sum())} | {round(time.time() - t0)} s", flush=True)
    os.makedirs(f"{HERE}/out", exist_ok=True)
    np.savez(f"{HERE}/out/seq_{model}_{win}.npz", t=t[test], sym=r["sym"][test], pred=pred[test].astype(np.float32))
    print("FIT DONE", model, win, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    {"build": cmd_build, "fit": lambda: cmd_fit(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
