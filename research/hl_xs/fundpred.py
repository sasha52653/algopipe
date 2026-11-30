"""Test 7: predicting funding (Binance perps). Target: funding paid over the next 24h.
Compared: persistence (past 24h funding), premium-implied rate, LightGBM (walk-forward by year, trained only on earlier data).
Then the 1%-a-day trade with entry on the forecast instead of on past funding.
  python3 fundpred.py spec | run -> out/carry/fp_spec.json, out/carry/results_fundpred.json
"""
import glob, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
BH = "data/bhist"; IDX = pd.date_range("2020-01-01", "2026-11-26", freq="4h", tz="UTC"); ms = IDX.as_unit("ms").asi8
FEATS = ["f1", "f24", "f3d", "f7d", "p_c", "p8", "p1d", "p3d", "p_chg", "p_rng", "implied", "r1d", "r3d", "r7d", "vol7", "ldv", "dvr"]

def spec():
    json.dump({"written": "2026-11-27, before running",
               "target": "sum of funding over the next 24h (6 bars), Binance perps with 7-day average volume > $5M/day",
               "forecasts": {"persistence": "past 24h funding", "implied": "3 x (mean premium over last 8h + clamp(0.01% - premium, +-0.05%))",
                             "model": "LightGBM (300 trees, 31 leaves) on funding, premium, return and volume features; test years 2021..2026, each trained on all earlier data with a 2-day gap"},
               "accuracy_metrics": "pooled correlation, R2 and mean absolute error on 2021-2026 and on 2024-2026",
               "trade": "short perp + long spot (coins with Binance spot): enter when the signal >= X/day, exit when it < 0.1%/day, 0.3% round-trip cost; signal = past 24h funding vs model forecast, X in {0.5%, 1%}",
               "pass": "model entry beats past-funding entry on total net (sum over all events) AND mean net per day held, at both thresholds, on 2021-2026 and on 2022-2026"},
              open("out/carry/fp_spec.json", "w"), indent=1)

def rd(p, cols):
    if not os.path.exists(p) or os.path.getsize(p) < 100: return None
    df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    return df[~df.index.duplicated()][cols].reindex(IDX)

def fund(s):
    fs = [x for x in (f"{BH}/funding/{s}.csv", f"{BH}/funding_late/{s}.csv") if os.path.exists(x)]
    f = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates("calc_time")
    t = pd.to_numeric(f["calc_time"], errors="coerce").values; r = pd.to_numeric(f["rate"], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(r) & (t >= ms[0] - 4 * 3600 * 1000); b = np.searchsorted(ms, t[ok].astype(np.int64)); g = b < len(ms)
    a = np.full(len(ms), np.nan)
    if g.sum(): a[b[g].min():b[g].max() + 1] = np.bincount(b[g], weights=r[ok][g], minlength=len(ms))[b[g].min():b[g].max() + 1]
    return pd.Series(a, index=IDX)

def build():
    parts, side = [], {}
    for p in sorted(glob.glob(f"{BH}/funding/*.csv")):
        s = os.path.basename(p)[:-4]
        pk, pr = rd(f"{BH}/klines/{s}.csv", ["close", "high", "volume"]), rd(f"{BH}/prem/{s}.csv", ["p_c", "p_h", "p_l"])
        if pk is None or pr is None: continue
        F = fund(s); c = pk["close"]; lr = np.log(c).diff(); dv = c * pk["volume"]
        r = lambda x, n: x.rolling(n, min_periods=max(2, n // 2))
        d = pd.DataFrame(index=IDX)
        d["f1"], d["f24"], d["f3d"], d["f7d"] = F, F.rolling(6, min_periods=6).sum(), r(F, 18).sum() / 3, r(F, 42).sum() / 7
        d["p_c"], d["p8"], d["p1d"], d["p3d"] = pr["p_c"], r(pr["p_c"], 2).mean(), r(pr["p_c"], 6).mean(), r(pr["p_c"], 18).mean()
        d["p_chg"] = d["p1d"] - d["p3d"]; d["p_rng"] = r(pr["p_h"] - pr["p_l"], 6).mean()
        d["implied"] = 3 * (d["p8"] + (0.0001 - d["p8"]).clip(-0.0005, 0.0005))
        d["r1d"], d["r3d"], d["r7d"] = lr.rolling(6).sum(), lr.rolling(18).sum(), lr.rolling(42).sum()
        d["vol7"] = lr.rolling(42, min_periods=20).std(); d["ldv"] = np.log(r(dv, 6).sum() + 1); d["dvr"] = np.log((r(dv, 6).sum() + 1) / (r(dv, 42).sum() / 7 + 1))
        d["y"] = F.rolling(6, min_periods=6).sum().shift(-6)
        liq = (r(dv, 42).sum() / 7 > 5e6) & F.notna()
        sp = rd(f"{BH}/spot/{s}.csv", ["s_c"])
        side[s] = dict(F=F.fillna(0).values, pc=c.values, hi=pk["high"].values, sc=(sp["s_c"].values if sp is not None else None), f24=d["f24"].values)
        d = d[liq & d["f24"].notna()].copy(); d["sym"] = s; d["i"] = np.nonzero((liq & d.reindex(IDX)["f24"].notna()).values)[0] if False else IDX.get_indexer(d.index)
        parts.append(d)
    return pd.concat(parts), side

def events(sig, side, thr, i_from, exit_thr=0.001):
    """sig: dict sym -> array over IDX (NaN = no signal). Same mechanics as fund1pct.py."""
    out = []
    for s, sd in side.items():
        if sd["sc"] is None or s not in sig: continue
        g, sc, pc, Fv, hi = sig[s], sd["sc"], sd["pc"], sd["F"], sd["hi"]; n = len(IDX); i = max(i_from, 6)
        while i < n - 1:
            if np.isfinite(g[i]) and g[i] >= thr and np.isfinite(sc[i]) and np.isfinite(pc[i]):
                x = i + 1
                while x < min(i + 180, n - 1) and not (np.isfinite(g[x]) and g[x] < exit_thr): x += 1
                if np.isfinite(sc[x]) and np.isfinite(pc[x]):
                    fs = Fv[i + 1:x + 1].sum(); ba = (sc[x] / sc[i] - 1) - (pc[x] / pc[i] - 1)
                    out.append((s, i, (x - i) / 6, fs, ba, fs + ba - 0.003, np.nanmax(hi[i + 1:x + 1]) / pc[i] - 1))
                i = x + 6
            else: i += 1
    return pd.DataFrame(out, columns=["sym", "i", "days", "fund", "basis", "net", "maxrun"])

def summ(E):
    if not len(E): return {"n": 0}
    return {"n": len(E), "total_net_pct": round(E.net.sum() * 100, 1), "mean_net_pct": round(E.net.mean() * 100, 2), "median_net_pct": round(E.net.median() * 100, 2),
            "net_per_day_held_pct": round(E.net.sum() / E.days.sum() * 100, 3), "fund_per_day_held_pct": round(E.fund.sum() / E.days.sum() * 100, 3),
            "days_median": round(E.days.median(), 1), "win": round(float((E.net > 0).mean()), 3), "basis_mean_pct": round(E.basis.mean() * 100, 2), "maxrun_median_pct": round(E.maxrun.median() * 100, 1)}

def run():
    D, side = build(); print("rows", len(D), "coins", D.sym.nunique(), flush=True)
    D = D[np.isfinite(D[FEATS]).all(axis=1) | True]; yr = D.index.year.values; D["pred"] = np.nan
    for Y in range(2021, 2027):
        tr = (D.index < pd.Timestamp(f"{Y}-01-01", tz="UTC") - pd.Timedelta(days=2)) & D.y.notna(); te = yr == Y
        m = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=200, verbose=-1, random_state=0)
        m.fit(D.loc[tr, FEATS].values[::2], D.loc[tr, "y"].clip(-0.03, 0.03).values[::2]); D.loc[te, "pred"] = m.predict(D.loc[te, FEATS].values)
        print(Y, "train", int(tr.sum()), "test", int(te.sum()), flush=True)
    imp = dict(sorted(zip(FEATS, (m.feature_importances_ / m.feature_importances_.sum()).round(3)), key=lambda x: -x[1]))
    res = {"feature_importance_last_fit": {k: float(v) for k, v in imp.items()}, "accuracy": {}}
    T = D[D.pred.notna() & D.y.notna()]
    for name, m_ in (("2021_2026", T.index.year >= 2021), ("2024_2026", T.index.year >= 2024)):
        t = T[m_]; a = {}
        for f in ("f24", "implied", "pred"):
            x, y = t[f].fillna(0).values, t["y"].values
            a[{"f24": "persistence", "implied": "implied", "pred": "model"}[f]] = {"corr": round(float(np.corrcoef(x, y)[0, 1]), 3), "r2": round(float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3), "mae_bp": round(float(np.abs(y - x).mean() * 1e4), 2)}
        # the tail: when each forecast says >= 0.5%/day, what is realised?
        for f, nm in (("f24", "persistence"), ("pred", "model")):
            h = t[t[f] >= 0.005]; a[nm]["when_forecast_ge_0.5pct"] = {"n": len(h), "forecast_mean_pct": round(float(h[f].mean() * 100), 2), "realised_mean_pct": round(float(h.y.mean() * 100), 2)}
        # spikes caught early: realised next-24h >= 0.5% while past 24h < 0.25%
        sp = t[(t.y >= 0.005) & (t.f24 < 0.0025)]; a["fresh_spikes"] = {"n": len(sp), "model_forecast_median_pct": round(float(sp.pred.median() * 100), 3), "share_model_ge_0.25pct": round(float((sp.pred >= 0.0025).mean()), 3)}
        res["accuracy"][name] = a; print(name, json.dumps(a), flush=True)
    sigm = {s: np.full(len(IDX), np.nan) for s in side}
    for s, g in D[D.pred.notna()].groupby("sym"): sigm[s][g["i"].values] = g["pred"].values
    sigp = {s: sd["f24"] for s, sd in side.items()}
    res["trade"] = {}
    for start in ("2021-01-01", "2022-01-01"):
        i0 = int(IDX.get_indexer([pd.Timestamp(start, tz="UTC")])[0])
        for thr in (0.005, 0.01):
            for nm, sg in (("past_funding", sigp), ("model", sigm)):
                k = f"from_{start[:4]}_thr{thr*100:g}pct_{nm}"; res["trade"][k] = summ(events(sg, side, thr, i0)); print(k, res["trade"][k], flush=True)
    tr_ = res["trade"]
    res["pass"] = bool(all(tr_[f"from_{y}_thr{t}pct_model"].get("total_net_pct", -1e9) > tr_[f"from_{y}_thr{t}pct_past_funding"].get("total_net_pct", 0) and
                           tr_[f"from_{y}_thr{t}pct_model"].get("net_per_day_held_pct", -1e9) > tr_[f"from_{y}_thr{t}pct_past_funding"].get("net_per_day_held_pct", 0) for y in ("2021", "2022") for t in ("0.5", "1")))
    json.dump(res, open("out/carry/results_fundpred.json", "w"), indent=1); print("PASS", res["pass"], flush=True)

if __name__ == "__main__":
    {"spec": spec, "run": run}[sys.argv[1]]()
