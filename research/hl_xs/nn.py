"""Neural net on the same 64 features, and a 50/50 ensemble with the current tree model.
Developed on Binance 2021-06..2024-08 against E0; rules frozen in out/nn_protocol.json before fitting.

  python3 nn.py protocol
  python3 nn.py fit                 # MLP walk-forward on the development window -> out/nn_mlp_dev.npz
  python3 nn.py evaldev             # -> out/results_nn_dev.json
  python3 nn.py confirm WHERE       # if adopted: MLP on binance (2024-08..) | hl (pooled, 2025-03..) -> out/nn_mlp_{WHERE}.npz
  python3 nn.py evalconfirm         # -> out/results_nn_confirm.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
import study as S, neutral as N, bpanel as B, blong as L, improve as I, tails as TL

HERE = os.path.dirname(os.path.abspath(__file__))
HOUR = I.HOUR
torch.set_num_threads(2)


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def prep_fit(X):
    lo, hi = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
    Xc = np.clip(X, lo, hi); mu, sd = np.nanmean(Xc, 0), np.nanstd(Xc, 0) + 1e-8
    return lo, hi, mu, sd


def prep_apply(X, st):
    lo, hi, mu, sd = st
    Z = (np.clip(X, lo, hi) - mu) / sd
    miss = np.isnan(X[:, [0]]).astype(np.float32) * 0 + np.isnan(X).any(axis=1, keepdims=True).astype(np.float32)
    return np.hstack([np.nan_to_num(Z, nan=0.0), miss]).astype(np.float32)


def fit_mlp(Xtr, ytr, ttr, Xte, seeds=(0, 1, 2), max_epochs=12, patience=2, bs=2048):
    st = prep_fit(Xtr); Ztr, Zte = prep_apply(Xtr, st), torch.from_numpy(prep_apply(Xte, st))
    cut = np.quantile(ttr, 0.9)                                  # last 10% of the training period = early-stopping set
    va = ttr > cut; trn = ~va
    Xa, ya = torch.from_numpy(Ztr[trn]), torch.from_numpy(ytr[trn].astype(np.float32))
    Xv, yv = torch.from_numpy(Ztr[va]), torch.from_numpy(ytr[va].astype(np.float32))
    out = np.zeros(len(Xte))
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        m = MLP(Ztr.shape[1]); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        best, best_state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            m.train(); perm = torch.randperm(len(Xa))
            for i in range(0, len(Xa), bs):
                idx = perm[i:i + bs]; opt.zero_grad()
                loss = ((m(Xa[idx]) - ya[idx]) ** 2).mean(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                v = float(((m(Xv) - yv) ** 2).mean())
            if v < best - 1e-5:
                best, best_state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(best_state); m.eval()
        with torch.no_grad():
            out += m(Zte).numpy()
    return out / len(seeds)


def walk(train, y, test, blocks):
    pred = np.full(len(test["t"]), np.nan)
    sub = L.subsample(train["t"]) & np.isfinite(y); purge = 19 * 4 * HOUR
    for k, (s, e) in enumerate(blocks):
        tr = sub & (train["t"] <= s - purge); te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        t0 = time.time()
        pred[te] = fit_mlp(train["X"][tr], y[tr], train["t"][tr], test["X"][te])
        print(f"  block {k + 1}/{len(blocks)} train {int(tr.sum())} {round(time.time() - t0)} s", flush=True)
    return pred


def cmd_fit():
    r = I.load(I.RV2); r["X"] = r["X"][:, :64]
    m = (r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)
    test = {k: r[k][m] for k in ("X", "t", "sym")}
    pred = walk(r, r["y18"].astype(float), test, L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, 60))
    np.savez(f"{HERE}/out/nn_mlp_dev.npz", t=test["t"], sym=test["sym"], pred=pred); print("MLP dev done", flush=True)


def ensemble(P, a, b):
    return I.rank_mix(P, [a, b])


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5))); del W; gc.collect()
    Fd = B.binance_funding(P)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    w = lambda p: (lambda z: L.to_wide(P, z["t"], z["sym"], z["pred"]))(np.load(f"{HERE}/out/{p}.npz", allow_pickle=False))
    e0, mlp = w("imp_E0_baseline"), w("nn_mlp_dev")
    out = TL.compare(P, Fd, a0, a1, {"E0_current": e0, "N1_mlp": mlp, "N2_ensemble": ensemble(P, e0, mlp)}, I.segments)
    m = np.isfinite(e0) & np.isfinite(mlp) & P.elig.values
    out["corr_tree_vs_mlp_predictions"] = round(float(pd.DataFrame(np.where(m, e0, np.nan)).rank(axis=1).corrwith(pd.DataFrame(np.where(m, mlp, np.nan)).rank(axis=1), axis=1).mean()), 3)
    b = out["E0_current"]
    out["decisions"] = {n: bool(out[n]["dIC_t"] >= 2.0 and out[n]["top5_net"] >= b["top5_net"]) for n in ("N1_mlp", "N2_ensemble")}
    json.dump(out, open(f"{HERE}/out/results_nn_dev.json", "w"), indent=1)
    print("rank corr tree vs MLP", out["corr_tree_vs_mlp_predictions"], "| DECISIONS", out["decisions"], flush=True)


def cmd_confirm(where):
    dec = json.load(open(f"{HERE}/out/results_nn_dev.json"))["decisions"]
    if not any(dec.values()):
        print("nothing adopted", flush=True); return
    rb = I.load(I.RV2); rb["X"] = rb["X"][:, :64]
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: rb[k][rb["t"] >= a] for k in ("X", "t", "sym")}; train, y, days = rb, rb["y18"].astype(float), 60
    else:
        rh = I.load(I.RH2); rh["X"] = rh["X"][:, :64]; a, z = L.hl_t0()
        test = {k: rh[k][rh["t"] >= a] for k in ("X", "t", "sym")}
        train = {"X": np.concatenate([rb["X"], rh["X"]]), "t": np.concatenate([rb["t"], rh["t"]])}
        y = np.concatenate([rb["y18"], rh["y18"]]).astype(float); days = 30
    pred = walk(train, y, test, L.blocks_from(a, z, days))
    np.savez(f"{HERE}/out/nn_mlp_{where}.npz", t=test["t"], sym=test["sym"], pred=pred); print("confirm", where, "done", flush=True)


def cmd_evalconfirm():
    dec = json.load(open(f"{HERE}/out/results_nn_dev.json"))["decisions"]; res = {"adopted": dec}
    W = B.load_binance(); zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    zn = np.load(f"{HERE}/out/nn_mlp_binance.npz", allow_pickle=False)
    cur, new = L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), L.to_wide(P, zn["t"], zn["sym"], zn["pred"])
    res["binance_2024_2026"] = TL.compare(P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx),
                                          {"current": cur, "N1_mlp": new, "N2_ensemble": ensemble(P, cur, new)})
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False); zn = np.load(f"{HERE}/out/nn_mlp_hl.npz", allow_pickle=False)
    cur, new = L.to_wide(P, z["t"], z["sym"], z["pred"]), L.to_wide(P, zn["t"], zn["sym"], zn["pred"])
    res["hyperliquid_2025_2026"] = TL.compare(P, Fd, t0, len(P.idx), {"current": cur, "N1_mlp": new, "N2_ensemble": ensemble(P, cur, new)})
    json.dump(res, open(f"{HERE}/out/results_nn_confirm.json", "w"), indent=1)


def cmd_protocol():
    json.dump({"frozen_at": "2026-11-27, before any fit",
               "N1_mlp": "MLP 64-128-64-1 (SiLU, dropout 0.2, AdamW lr 1e-3, wd 1e-4, batch 2048), same 64 features (clipped at the 1st/99th pct and standardised on each block's training rows, missing -> 0 plus a missing flag), same target y18, early stopping on the last 10% of each training period, 3 seeds; same walk-forward as E0",
               "N2_ensemble": "50/50 average of per-bar percentile ranks of E0 and the MLP",
               "rule": "adopt if paired IC gain t >= 2 AND top-5 net >= E0 (same rule as the earlier ranking changes)",
               "confirmation": "once, for adopted variants only, on Binance 2024-08..2026-11 and Hyperliquid 2025-03..2026-11 (both used before)"},
              open(f"{HERE}/out/nn_protocol.json", "w"), indent=1); print("protocol written")


if __name__ == "__main__":
    c = sys.argv[1]
    {"protocol": cmd_protocol, "fit": cmd_fit, "evaldev": cmd_evaldev, "evalconfirm": cmd_evalconfirm,
     "confirm": lambda: cmd_confirm(sys.argv[2])}[c]()
