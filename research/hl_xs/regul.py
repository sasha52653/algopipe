"""Regularization program for model C: wider seed ensembles, a plateau ensemble of neighbouring settings, and a linear
ridge model on per-bar feature ranks. Developed on Binance 2021-06 .. 2024-08 only; one confirmation for an adopted
variant. Earlier programs already covered single settings (sweep.py: 30 random LightGBM settings, model C on a plateau),
bigger trees, LambdaRank and horizon blends (improve.py); this one tests averaging and the most constrained model.

  python3 regul.py protocol           # out/regul_protocol.json, written before anything is fitted
  python3 regul.py fit NAME           # one development fit -> out/regul/d_{NAME}.npz
  python3 regul.py evaldev            # read-out and decision -> out/results_regul_dev.json
  python3 regul.py confirm WHERE      # adopted variant (and the current model) on binance | hl -> out/regul/c_{WHERE}_*.npz
  python3 regul.py evalconfirm        # -> out/results_regul_confirm.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
import study as S, neutral as N, bpanel as B, blong as L, improve as I, sweep as SW

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/regul"
HOUR = I.HOUR
CUR = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
           subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0)
SETUP = dict(target="y18", transform=None, purge=19, row_step=3, window_days=None, drop=None, refit_days=60)
NEIGHBOURS = ["A06", "A07", "A22"]          # the three best random settings of the earlier screen (top-5 net >= S0)
RIDGE_ALPHA_PER_ROW = 0.01                   # alpha = 0.01 x training rows, on per-bar ranks centred at 0

# fits: name -> (kind, lgb params or None, seeds)
FITS = {"R0_current": ("lgb", CUR, 3), "R1_seeds10": ("lgb", CUR, 10), "R3_ridge": ("ridge", None, 1)}


def neighbour_params():
    p = json.load(open(f"{HERE}/out/sweep_protocol.json"))
    c = {x["name"]: x for x in p["configs"]}
    return {n: c[n]["lgb"] for n in NEIGHBOURS}


for _n, _p in [("A06", None), ("A07", None), ("A22", None)]:
    FITS[f"N_{_n}"] = ("lgb", _n, 3)


def ranks(X, t):
    """Per-bar percentile rank of every column, centred at 0 (missing -> 0)."""
    df = pd.DataFrame(X); df["t"] = t
    R = df.groupby("t").rank(pct=True).to_numpy() - 0.5
    return np.nan_to_num(R, nan=0.0)


def walk(kind, params, train, ytr_all, test, cols, blocks, seeds):
    pred = np.full(len(test["t"]), np.nan)
    sub = ((train["t"] // (4 * HOUR)) % SETUP["row_step"] == 0) & np.isfinite(ytr_all)
    purge = SETUP["purge"] * 4 * HOUR
    if kind == "ridge":
        Rtr_all = ranks(train["X"][:, cols], train["t"]); Rte_all = ranks(test["X"][:, cols], test["t"])
    for k, (s, e) in enumerate(blocks):
        tr = sub & (train["t"] <= s - purge)
        te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        if kind == "ridge":
            m = Ridge(alpha=RIDGE_ALPHA_PER_ROW * int(tr.sum())).fit(Rtr_all[tr], ytr_all[tr])
            pred[te] = m.predict(Rte_all[te])
        else:
            lp = dict(params, subsample_freq=1, verbose=-1, n_jobs=1)
            Xtr, ytr, Xte = train["X"][tr][:, cols], ytr_all[tr], test["X"][te][:, cols]
            pred[te] = np.mean([lgb.LGBMRegressor(random_state=sd, **lp).fit(Xtr, ytr).predict(Xte) for sd in range(seeds)], axis=0)
        print(f"  block {k + 1}/{len(blocks)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())}", flush=True)
    return pred


def fit_spec(name):
    kind, params, seeds = FITS[name]
    if isinstance(params, str):
        params = neighbour_params()[params]
    return kind, params, seeds


def cmd_fit(name):
    os.makedirs(OUT, exist_ok=True)
    kind, params, seeds = fit_spec(name)
    r = I.load(I.RV2)
    test = {k: v[(r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)] for k, v in r.items() if k != "names"}
    t0 = time.time()
    pred = walk(kind, params, r, SW.target(r, SETUP), test, list(range(64)), L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, SETUP["refit_days"]), seeds)
    I.save(f"{OUT}/d_{name}.npz", {"t": test["t"], "sym": test["sym"], "pred": pred})
    print(name, "done", int(np.isfinite(pred).sum()), "predictions", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ variants (signals)
VARIANTS = {
    "R1_seeds10": ["R1_seeds10"],
    "R2_plateau": ["R0_current", "N_A06", "N_A07", "N_A22"],          # equal-weight average of per-bar ranks
    "R3_ridge": ["R3_ridge"],
    "R4_trees_ridge": ["R0_current", "R3_ridge"],
}


def signal(P, wide, name):
    parts = [wide[f] for f in VARIANTS[name]]
    raw = parts[0] if len(parts) == 1 else I.rank_mix(P, parts)
    return N.bucket_demean(P, raw)


LATE = ("2023", "2024 Jan-Jul")


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    Fd = B.binance_funding(P); _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    bars = list(range(a0, a1 - 18, 18)); idx = P.idx[a0 + 18:a1]
    wide = {}
    for f in FITS:
        z = np.load(f"{OUT}/d_{f}.npz", allow_pickle=False); wide[f] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    z = np.load(f"{HERE}/out/imp_E0_baseline.npz", allow_pickle=False)
    out = {"determinism_R0_vs_E0_max_abs_diff": float(np.nanmax(np.abs(wide["R0_current"] - L.to_wide(P, z["t"], z["sym"], z["pred"]))))}
    from scipy.stats import rankdata

    def icb(Sg):
        o = []
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)

    sigs = {"R0_current": N.bucket_demean(P, wide["R0_current"])}
    sigs.update({v: signal(P, wide, v) for v in VARIANTS})
    ic0 = icb(sigs["R0_current"]); ref = {}
    for name, Sg in sigs.items():
        x = icb(Sg); d = x - ic0
        r = {"ic": np.nanmean(x), "ic_t": np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()),
             "dIC": np.nanmean(d), "dIC_t": (np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if name != "R0_current" else 0.0}
        for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
            st, nf = L.book_stats(P, Wt, a0, a1, Fd)
            r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"] = st["net"], st["sharpe"], st["maxdd"]
            seg = I.segments(nf, idx); r[f"{bn}_segments"] = seg; r[f"{bn}_late"] = sum(seg[k] for k in LATE)
            if name == "R0_current":
                ref[bn] = nf
            else:
                dd = N.day(nf, b=6) - N.day(ref[bn], b=6)
                r[f"{bn}_d_net"] = dd.mean() * 365 * 100; r[f"{bn}_d_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
        out[name] = {k: (round(float(v), 4) if not isinstance(v, dict) else {kk: round(vv, 1) for kk, vv in v.items()}) for k, v in r.items()}
        print(name, json.dumps(out[name]), flush=True)
    # decision, exactly as frozen in out/regul_protocol.json
    r0 = out["R0_current"]; ok = {}
    for v in VARIANTS:
        o = out[v]
        ok[v] = bool(o["top5_net"] >= r0["top5_net"] and o["top5_late"] >= r0["top5_late"] and o["dIC_t"] > -1.0)
    passed = [v for v in VARIANTS if ok[v]]
    out["passes"] = ok
    out["adopted"] = max(passed, key=lambda v: out[v]["top5_net"]) if passed else None
    print("DECISION", ok, "adopted:", out["adopted"], flush=True)
    json.dump(out, open(f"{HERE}/out/results_regul_dev.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ confirmation
def cmd_confirm(where):
    dev = json.load(open(f"{HERE}/out/results_regul_dev.json"))
    v = dev["adopted"]
    if v is None:
        print("nothing adopted; no confirmation run", flush=True); return
    rb = I.load(I.RV2)
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: x[rb["t"] >= a] for k, x in rb.items() if k != "names"}
        train, ytr, days = rb, SW.target(rb, SETUP), 60
    else:
        rh = I.load(I.RH2)
        a, z = L.hl_t0()
        test = {k: x[rh["t"] >= a] for k, x in rh.items() if k != "names"}
        keys = ["X", "t", "y6", "y18", "y42", "resx18"]
        train = {k: np.concatenate([rb[k], rh[k]]) for k in keys}
        ytr = np.concatenate([SW.target(rb, SETUP), SW.target(rh, SETUP)]); days = 30
    for f in VARIANTS[v]:
        path = f"{OUT}/c_{where}_{f}.npz"
        if os.path.exists(path):
            continue
        kind, params, seeds = fit_spec(f)
        t0 = time.time()
        pred = walk(kind, params, train, ytr, test, list(range(64)), L.blocks_from(a, z, days), seeds)
        I.save(path, {"t": test["t"], "sym": test["sym"], "pred": pred})
        print("confirm", where, f, "done", round(time.time() - t0), "s", flush=True)


def cmd_evalconfirm():
    dev = json.load(open(f"{HERE}/out/results_regul_dev.json")); v = dev["adopted"]
    if v is None:
        print("nothing adopted"); return
    res = {"adopted": v}

    def run(P, Fd, a0, a1, cur_raw, parts):
        new_raw = parts[0] if len(parts) == 1 else I.rank_mix(P, parts)
        o = {}
        for lab, raw in (("current", cur_raw), ("new", new_raw)):
            Sd = N.bucket_demean(P, raw)
            for bn, Wt in (("top5", N.book_top5(P, Sd)), ("neutral", N.book_bucketed(P, Sd))):
                st, _ = L.book_stats(P, Wt, a0, a1, Fd)
                o[f"{lab}|{bn}"] = {k: round(float(st[k]), 2) for k in ("net", "sharpe", "maxdd", "fund", "turn")}
        return o
    W = B.load_binance()
    zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    Fd = B.binance_funding(P); a0 = int(P.idx.get_indexer([L.F1_TO])[0])
    parts = []
    for f in VARIANTS[v]:
        z = np.load(f"{OUT}/c_binance_{f}.npz", allow_pickle=False); parts.append(L.to_wide(P, z["t"], z["sym"], z["pred"]))
    res["binance_2024_2026"] = run(P, Fd, a0, len(P.idx), L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), parts)
    print("BINANCE", json.dumps(res["binance_2024_2026"]), flush=True)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    parts = []
    for f in VARIANTS[v]:
        zz = np.load(f"{OUT}/c_hl_{f}.npz", allow_pickle=False); parts.append(L.to_wide(P, zz["t"], zz["sym"], zz["pred"]))
    res["hyperliquid_2025_2026"] = run(P, Fd, t0, T, L.to_wide(P, z["t"], z["sym"], z["pred"]), parts)
    print("HL", json.dumps(res["hyperliquid_2025_2026"]), flush=True)
    b, h = res["binance_2024_2026"], res["hyperliquid_2025_2026"]
    res["adopt"] = {bn: bool(b[f"new|{bn}"]["net"] > b[f"current|{bn}"]["net"] and h[f"new|{bn}"]["net"] > h[f"current|{bn}"]["net"]) for bn in ("top5", "neutral")}
    print("ADOPT", res["adopt"], flush=True)
    json.dump(res, open(f"{HERE}/out/results_regul_confirm.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ protocol
def cmd_protocol():
    os.makedirs(OUT, exist_ok=True)
    p = f"{HERE}/out/regul_protocol.json"
    assert not os.path.exists(p), "protocol already frozen"
    proto = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + ", before any fit of this program",
        "question": "does more regularization (averaging, or a linear model) make model C hold up better, especially in later years?",
        "development_window": "Binance 2021-06-01 to 2024-08-01 only (top-100 universe, 64 base features, 72h residual target); expanding training from 2020, refit every 60 days, training rows on every 3rd bar",
        "reference": "R0 = current model refit in this run (3 seeds); its difference from the stored E0 predictions is reported",
        "variants": {
            "R1_seeds10": "current settings, 10 seeds averaged",
            "R2_plateau": "equal-weight average of per-bar ranks of the current model and the three best neighbouring random settings of the earlier screen (A06, A07, A22), 3 seeds each",
            "R3_ridge": "ridge regression on per-bar percentile ranks of the 64 features (centred, missing = 0), alpha = 0.01 x training rows",
            "R4_trees_ridge": "equal-weight average of per-bar ranks of R0 and R3",
        },
        "metrics": "bucket-neutral rank IC on non-overlapping 72h bars (paired vs R0); top-5 and neutral books net of 7.5 bps/side and actual funding, 72h staggered; net by segment; late = 2023 + 2024 Jan-Jul",
        "decision": "a variant passes if top-5 net >= R0, top-5 late net >= R0's late net, and paired IC difference t > -1; adopted = the passing variant with the highest top-5 net; none passing -> model C stays",
        "confirmation": "once, only for the adopted variant: Binance 2024-08-01 to 2026-11-25 (Binance-only training, refit 60 days) and Hyperliquid 2025-03-12 to 2026-11-25 (pooled Binance + HL training, refit 30 days), against the stored current-model predictions on the same bars; adopt for a book only if that book's net beats the current model on BOTH windows; nothing changed after seeing it",
        "fits": {k: [v[0], v[1] if isinstance(v[1], str) else "current settings", v[2]] for k, v in FITS.items()},
    }
    json.dump(proto, open(p, "w"), indent=1); print("frozen", p)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("fit", "confirm"):
        {"fit": cmd_fit, "confirm": cmd_confirm}[c](sys.argv[2])
    else:
        {"protocol": cmd_protocol, "evaldev": cmd_evaldev, "evalconfirm": cmd_evalconfirm}[c]()
