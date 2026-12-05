"""Coin-history program: does model C improve with each coin's longer history? Two routes, developed on Binance
2021-06 .. 2024-08 only, one confirmation for an adopted variant.

  M1_memory   64 base features + 8 long-memory features of the coin's own history (and their per-bar ranks)
  M2_coin_id  64 base features + the coin's identity as a categorical input (strongly regularised)
  M3_both     both

  python3 memfeat.py protocol         # out/memfeat_protocol.json, before anything is fitted
  python3 memfeat.py prep             # memory features + coin codes aligned to the Binance and HL rows
  python3 memfeat.py fit NAME         # development fit -> out/memfeat/d_{NAME}.npz
  python3 memfeat.py evaldev          # -> out/results_memfeat_dev.json
  python3 memfeat.py confirm WHERE    # adopted variant on binance | hl -> out/memfeat/c_{WHERE}.npz
  python3 memfeat.py evalconfirm      # -> out/results_memfeat_confirm.json

All memory features use only information up to the bar: realised returns that end at or before t.
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
import study as S, neutral as N, bpanel as B, blong as L, improve as I, sweep as SW

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/memfeat"
HOUR = I.HOUR
CUR = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
           subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0)
CAT = dict(cat_smooth=50.0, cat_l2=10.0, min_data_per_group=1000, max_cat_threshold=16)
SETUP = dict(target="y18", transform=None, purge=19, row_step=3, refit_days=60)
MEM, MEM_HL = f"{B.BH}/rows_mem.npz", f"{B.BH}/rows_hl_mem.npz"
MEM_NAMES = ["rev3_180d", "rev3_365d", "rev1_90d", "rel_365d", "skew_180d", "res_90d", "volr_long", "surge_react_180d"]
VARIANTS = {"M1_memory": (True, False), "M2_coin_id": (False, True), "M3_both": (True, True)}


# ------------------------------------------------------------------------------------------------ features
def memory_features(P):
    """Long-memory features from the coin's own history (wide frames, information <= t)."""
    b = P.bpd; lc = np.log(P.close); lf = np.log(P.close[P.factor]); sig = P.sigma
    def resid(k):
        return (lc.diff(k) - P.beta.mul(lf.diff(k), axis=0)) / (sig * np.sqrt(k))
    z1, z3 = resid(b), resid(3 * b)
    def slope(z, lag, days):
        x = z.shift(lag); w = days * b
        return (x.rolling(w, min_periods=w // 2).cov(z) / x.rolling(w, min_periods=w // 2).var()).clip(-1, 1)
    F = {"rev3_180d": slope(z3, 3 * b, 180), "rev3_365d": slope(z3, 3 * b, 365), "rev1_90d": slope(z1, b, 90)}
    q = z3.sub(z3.where(P.elig).mean(axis=1), axis=0)                          # realised 3d return vs the universe
    F["rel_365d"] = q.where(P.elig).rolling(365 * b, min_periods=90 * b).mean()
    d1 = (lc.diff(b) - P.beta.mul(lf.diff(b), axis=0))[(np.arange(len(P.idx)) % b) == 0]   # daily residual returns
    F["skew_180d"] = d1.rolling(180, min_periods=90).skew().reindex(P.idx).ffill(limit=b - 1)
    F["res_90d"] = resid(90 * b)
    F["volr_long"] = np.log(sig / P.lret.rolling(180 * b, min_periods=90 * b).std())
    vs = np.log(P.dv.rolling(b).mean() / P.dv.rolling(7 * b).mean()).replace([np.inf, -np.inf], np.nan)
    w = 180 * b
    F["surge_react_180d"] = vs.shift(3 * b).rolling(w, min_periods=w // 2).corr(z3)
    for n in MEM_NAMES:
        F["xr_" + n] = F[n].where(P.elig).rank(axis=1, pct=True) - 0.5
    return F


def lookup(P, F, t, sym):
    ti = P.idx.as_unit("ns").asi8.searchsorted(t)
    ok = (ti < len(P.idx)) & (P.idx.as_unit("ns").asi8[np.minimum(ti, len(P.idx) - 1)] == t)
    col = {a: i for i, a in enumerate(P.assets)}
    ai = np.array([col.get(s, -1) for s in sym]); ok &= ai >= 0
    X = np.full((len(t), len(F)), np.nan, np.float32)
    for j, k in enumerate(F):
        v = F[k].to_numpy(np.float64)
        X[ok, j] = v[ti[ok], ai[ok]]
    X[~np.isfinite(X)] = np.nan
    return X, ok


def cmd_prep():
    rb = I.load(I.RV2)
    syms = sorted(set(rb["sym"].tolist())); code = {s: i for i, s in enumerate(syms)}
    W = B.load_binance()
    P = B.BPanel(W, W["close"].index[0], W["close"].index[-1]); del W; gc.collect()
    F = memory_features(P)
    X, ok = lookup(P, F, rb["t"], rb["sym"])
    I.save(MEM, {"X": X, "names": np.array(list(F)), "code": np.array([code[s] for s in rb["sym"]], np.float32)})
    print("binance memory rows", X.shape, "found", round(float(ok.mean()), 4), "| coverage in dev",
          [round(float(np.isfinite(X[(rb['t'] >= I.DEV_FROM.value) & (rb['t'] < I.DEV_TO.value), j]).mean()), 3) for j in range(len(MEM_NAMES))], flush=True)
    del P, F, X, rb; gc.collect()
    rh = I.load(I.RH2)
    Ph = S.Panel("native", "4h")
    F = memory_features(Ph)
    X, ok = lookup(Ph, F, rh["t"], rh["sym"])
    mp = {k: v["symbol"] for k, v in json.load(open(f"{HERE}/data/bnc/map.json")).items() if v}
    hc = np.array([code.get(mp.get(s, ""), np.nan) for s in rh["sym"]], np.float32)
    I.save(MEM_HL, {"X": X, "names": np.array(list(F)), "code": hc})
    print("hl memory rows", X.shape, "found", round(float(ok.mean()), 4), "| coin known on Binance", round(float(np.isfinite(hc).mean()), 3), flush=True)


# ------------------------------------------------------------------------------------------------ fitting
def design(r, m, mem, cid):
    parts = [r["X"][:, :64]]
    if mem:
        parts.append(m["X"])
    if cid:
        parts.append(m["code"][:, None])
    return np.hstack(parts).astype(np.float32), (parts[0].shape[1] + (m["X"].shape[1] if mem else 0)) if cid else None


def walk(X, cat, train_t, ytr_all, test_X, test_t, blocks, seeds=3):
    pred = np.full(len(test_t), np.nan)
    sub = ((train_t // (4 * HOUR)) % SETUP["row_step"] == 0) & np.isfinite(ytr_all)
    purge = SETUP["purge"] * 4 * HOUR
    lp = dict(CUR, subsample_freq=1, verbose=-1, n_jobs=1, **(CAT if cat is not None else {}))
    kw = {"categorical_feature": [cat]} if cat is not None else {}
    for k, (s, e) in enumerate(blocks):
        tr = sub & (train_t <= s - purge)
        te = (test_t >= s) & (test_t < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        pred[te] = np.mean([lgb.LGBMRegressor(random_state=sd, **lp).fit(X[tr], ytr_all[tr], **kw).predict(test_X[te]) for sd in range(seeds)], axis=0)
        print(f"  block {k + 1}/{len(blocks)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())}", flush=True)
    return pred


def cmd_fit(name):
    os.makedirs(OUT, exist_ok=True)
    mem, cid = VARIANTS[name]
    r, m = I.load(I.RV2), I.load(MEM)
    X, cat = design(r, m, mem, cid)
    te = (r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)
    t0 = time.time()
    pred = walk(X, cat, r["t"], SW.target(r, SETUP), X[te], r["t"][te], L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, SETUP["refit_days"]))
    I.save(f"{OUT}/d_{name}.npz", {"t": r["t"][te], "sym": r["sym"][te], "pred": pred})
    print(name, "done", int(np.isfinite(pred).sum()), "predictions,", X.shape[1], "inputs,", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ development read-out
LATE = ("2023", "2024 Jan-Jul")


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    Fd = B.binance_funding(P); _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    bars = list(range(a0, a1 - 18, 18)); idx = P.idx[a0 + 18:a1]
    wide = {}
    z = np.load(f"{HERE}/out/regul/d_R0_current.npz", allow_pickle=False); wide["R0_current"] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    for v in VARIANTS:
        z = np.load(f"{OUT}/d_{v}.npz", allow_pickle=False); wide[v] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    from scipy.stats import rankdata

    def icb(Sg):
        o = []
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)

    out = {}; ref = {}
    ic0 = icb(N.bucket_demean(P, wide["R0_current"]))
    for name, raw in wide.items():
        Sg = N.bucket_demean(P, raw); x = icb(Sg); d = x - ic0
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
    r0 = out["R0_current"]; ok = {}
    for v in VARIANTS:
        o = out[v]
        ok[v] = bool(o["top5_net"] > r0["top5_net"] and o["top5_late"] >= r0["top5_late"] and o["dIC_t"] >= 0.0)
    passed = [v for v in VARIANTS if ok[v]]
    out["passes"] = ok; out["adopted"] = max(passed, key=lambda v: out[v]["top5_net"]) if passed else None
    print("DECISION", ok, "adopted:", out["adopted"], flush=True)
    json.dump(out, open(f"{HERE}/out/results_memfeat_dev.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ confirmation
def cmd_confirm(where):
    v = json.load(open(f"{HERE}/out/results_memfeat_dev.json"))["adopted"]
    if v is None:
        print("nothing adopted; no confirmation run", flush=True); return
    mem, cid = VARIANTS[v]
    rb, mb = I.load(I.RV2), I.load(MEM)
    Xb, cat = design(rb, mb, mem, cid)
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        te = rb["t"] >= a
        args = (Xb, cat, rb["t"], SW.target(rb, SETUP), Xb[te], rb["t"][te]); sym = rb["sym"][te]; days = 60
    else:
        rh, mh = I.load(I.RH2), I.load(MEM_HL)
        Xh, _ = design(rh, mh, mem, cid)
        a, z = L.hl_t0()
        te = rh["t"] >= a
        X = np.vstack([Xb, Xh]); t = np.concatenate([rb["t"], rh["t"]]); y = np.concatenate([SW.target(rb, SETUP), SW.target(rh, SETUP)])
        args = (X, cat, t, y, Xh[te], rh["t"][te]); sym = rh["sym"][te]; days = 30
    t0 = time.time()
    pred = walk(*args, L.blocks_from(a, z, days))
    I.save(f"{OUT}/c_{where}.npz", {"t": args[5], "sym": sym, "pred": pred})
    print("confirm", where, v, "done", round(time.time() - t0), "s", flush=True)


def cmd_evalconfirm():
    v = json.load(open(f"{HERE}/out/results_memfeat_dev.json"))["adopted"]
    if v is None:
        print("nothing adopted"); return
    res = {"adopted": v}

    def run(P, Fd, a0, a1, cur, new):
        o = {}
        for lab, raw in (("current", cur), ("new", new)):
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
    zn = np.load(f"{OUT}/c_binance.npz", allow_pickle=False)
    res["binance_2024_2026"] = run(P, Fd, a0, len(P.idx), L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), L.to_wide(P, zn["t"], zn["sym"], zn["pred"]))
    print("BINANCE", json.dumps(res["binance_2024_2026"]), flush=True)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False); zn = np.load(f"{OUT}/c_hl.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = run(P, Fd, t0, T, L.to_wide(P, z["t"], z["sym"], z["pred"]), L.to_wide(P, zn["t"], zn["sym"], zn["pred"]))
    print("HL", json.dumps(res["hyperliquid_2025_2026"]), flush=True)
    b, h = res["binance_2024_2026"], res["hyperliquid_2025_2026"]
    res["adopt"] = {bn: bool(b[f"new|{bn}"]["net"] > b[f"current|{bn}"]["net"] and h[f"new|{bn}"]["net"] > h[f"current|{bn}"]["net"]) for bn in ("top5", "neutral")}
    print("ADOPT", res["adopt"], flush=True)
    json.dump(res, open(f"{HERE}/out/results_memfeat_confirm.json", "w"), indent=1)


def cmd_protocol():
    os.makedirs(OUT, exist_ok=True)
    p = f"{HERE}/out/memfeat_protocol.json"
    assert not os.path.exists(p), "protocol already frozen"
    proto = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + ", before any fit of this program",
        "question": "does each coin's longer history improve model C?",
        "development_window": "Binance 2021-06-01 to 2024-08-01 only (top-100 universe, 72h residual target); expanding training from 2020, refit every 60 days, rows on every 3rd bar, 3 seeds, current LightGBM settings",
        "reference": "R0 = current model, refit in the regularization program (identical to the stored E0 predictions)",
        "memory_features": {
            "rev3_180d / rev3_365d": "slope of the coin's realised 3-day residual return on its previous 3-day residual return, over 180 / 365 days (reversal < 0 < trend)",
            "rev1_90d": "same with 1-day returns over 90 days",
            "rel_365d": "the coin's mean realised 3-day residual return relative to the universe over 365 days",
            "skew_180d": "skew of daily residual returns over 180 days",
            "res_90d": "90-day residual return in volatility units",
            "volr_long": "log of 14-day over 180-day volatility",
            "surge_react_180d": "correlation of volume surge with the following 3-day residual return, over 180 days",
            "ranks": "each also as a per-bar percentile rank (16 inputs in all)",
        },
        "coin_id": "the coin's Binance symbol as a LightGBM categorical input (cat_smooth 50, cat_l2 10, min 1000 rows per category, at most 16 categories per split); on Hyperliquid mapped to the Binance symbol, unknown coins missing",
        "variants": {"M1_memory": "base + memory features", "M2_coin_id": "base + coin identity", "M3_both": "base + both"},
        "metrics": "bucket-neutral rank IC on non-overlapping 72h bars (paired vs R0); top-5 and neutral books net of 7.5 bps/side and actual funding, 72h staggered; net by segment; late = 2023 + 2024 Jan-Jul",
        "decision": "a variant passes if top-5 net > R0, top-5 late net >= R0's late net, and paired IC difference t >= 0; adopted = the passing variant with the highest top-5 net; none passing -> model C stays",
        "confirmation": "once, only for the adopted variant: Binance 2024-08-01 to 2026-11-25 (Binance-only training, refit 60 days) and Hyperliquid 2025-03-12 to 2026-11-25 (pooled Binance + HL training, refit 30 days), against the stored current-model predictions on the same bars; adopt for a book only if that book's net beats the current model on BOTH windows; nothing changed after seeing it",
    }
    json.dump(proto, open(p, "w"), indent=1); print("frozen", p)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("fit", "confirm"):
        {"fit": cmd_fit, "confirm": cmd_confirm}[c](sys.argv[2])
    else:
        {"protocol": cmd_protocol, "prep": cmd_prep, "evaldev": cmd_evaldev, "evalconfirm": cmd_evalconfirm}[c]()
