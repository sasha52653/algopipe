"""ML model for the perp-spot spread: forecast the next 24h P&L of (short perp + long spot) = spread convergence + funding,
enter when the forecast clears costs.  Binance perp vs Binance spot, 4h bars.
  python3 spreadml.py spec | run -> out/carry/sm_spec.json, out/carry/results_spreadml.json
"""
import glob, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
import fundpred as FP
IDX = FP.IDX; BH = "data/bhist"; H = 6
FEATS = ["gap", "gap_1d", "gap_3d", "gap_chg", "gap_z", "gap_max1d", "p_c", "p8", "p1d", "p_rng", "f1", "f24", "f3d", "f7d", "r1", "r1d", "r3d", "r7d", "vol7",
         "tbi_p1", "tbi_p1d", "tbi_s1", "tbi_s1d", "share1d", "share_chg", "ldv_p", "ldv_s", "dvr_p", "dvr_s", "age"]

def spec():
    json.dump({"written": "2026-11-27, before running",
               "target": "next-24h P&L of short perp + long spot = (spot return - perp return) + funding received; training target clipped at +-5%",
               "universe": "Binance perps with Binance spot, both trading, perp 7d volume > $5M/day, spot 24h volume > $1M",
               "model": "LightGBM 400 trees / 31 leaves; test years 2021..2026, each trained on all earlier years with a 4-day gap",
               "trade": "enter when the forecast >= X (primary X = 0.5%; also 0.3% and 1%), exit when the forecast < 0.1% or after 30 days; cost 0.3% round trip (0.6% stress)",
               "baselines": {"gap_rule": "enter gap >= 0.5%, exit gap < 0.1%", "funding_rule": "enter past-24h funding >= 0.5%, exit < 0.1%"},
               "execution_check": "same trades entered and exited one 4h bar late",
               "pass": "on 2022-2026 at X = 0.5%: model beats both baselines on total net and on net per day held, total net stays positive at 0.6% cost and when executed one bar late"},
              open("out/carry/sm_spec.json", "w"), indent=1)

def build():
    parts, side = [], {}
    for p in sorted(glob.glob(f"{BH}/funding/*.csv")):
        s = os.path.basename(p)[:-4]
        sp, pk, pr = FP.rd(f"{BH}/spot/{s}.csv", ["s_c", "s_qv", "s_tbq"]), FP.rd(f"{BH}/klines/{s}.csv", ["close", "high", "volume", "taker_buy_volume"]), FP.rd(f"{BH}/prem/{s}.csv", ["p_c", "p_h", "p_l"])
        if sp is None or pk is None or pr is None: continue
        F = FP.fund(s); pc, sc = pk["close"], sp["s_c"]; ratio = pc / sc
        mult = 10 ** np.round(np.log10(np.nanmedian(ratio))); gap = ratio / mult - 1
        live = (F.notna().rolling(6, min_periods=1).max() > 0) & (pk["volume"].fillna(0) > 0) & (sp["s_qv"].fillna(0) > 0)
        gap = gap.where(live); r = lambda x, n: x.rolling(n, min_periods=max(2, n // 2)); lr = np.log(pc).diff(); pdv = pc * pk["volume"]; sdv = sp["s_qv"]
        d = pd.DataFrame(index=IDX)
        d["gap"], d["gap_1d"], d["gap_3d"] = gap, r(gap, 6).mean(), r(gap, 18).mean(); d["gap_chg"] = gap - d["gap_1d"]
        d["gap_z"] = (gap - r(gap, 42).mean()) / r(gap, 42).std(); d["gap_max1d"] = r(gap, 6).max()
        d["p_c"], d["p8"], d["p1d"], d["p_rng"] = pr["p_c"], r(pr["p_c"], 2).mean(), r(pr["p_c"], 6).mean(), r(pr["p_h"] - pr["p_l"], 6).mean()
        d["f1"], d["f24"], d["f3d"], d["f7d"] = F, F.rolling(6, min_periods=6).sum(), r(F, 18).sum() / 3, r(F, 42).sum() / 7
        d["r1"], d["r1d"], d["r3d"], d["r7d"], d["vol7"] = lr, lr.rolling(6).sum(), lr.rolling(18).sum(), lr.rolling(42).sum(), lr.rolling(42, min_periods=20).std()
        d["tbi_p1"] = 2 * pk["taker_buy_volume"] / pk["volume"] - 1; d["tbi_p1d"] = 2 * r(pk["taker_buy_volume"], 6).sum() / r(pk["volume"], 6).sum() - 1
        d["tbi_s1"] = 2 * sp["s_tbq"] / sdv - 1; d["tbi_s1d"] = 2 * r(sp["s_tbq"], 6).sum() / r(sdv, 6).sum() - 1
        p1, s1, p7, s7 = r(pdv, 6).sum(), r(sdv, 6).sum(), r(pdv, 42).sum() / 7, r(sdv, 42).sum() / 7
        d["share1d"] = s1 / (s1 + p1); d["share_chg"] = np.log((s1 + 1) / (s7 + 1)) - np.log((p1 + 1) / (p7 + 1))
        d["ldv_p"], d["ldv_s"], d["dvr_p"], d["dvr_s"] = np.log(p1 + 1), np.log(s1 + 1), np.log((p1 + 1) / (p7 + 1)), np.log((s1 + 1) / (s7 + 1))
        d["age"] = np.log1p(np.maximum(np.arange(len(IDX)) - int(np.argmax(pc.notna().values)), 0))
        conv = (sc.shift(-H) / sc - 1) - (pc.shift(-H) / pc - 1); fnd = F.fillna(0).rolling(H).sum().shift(-H)
        d["conv"], d["fnd"] = conv.where(live & live.shift(-H, fill_value=False)), fnd; d["y"] = d["conv"] + d["fnd"]
        ok = live & gap.notna() & (p7 > 5e6) & (s1 > 1e6) & d["f24"].notna()
        side[s] = dict(F=F.fillna(0).values, pc=pc.values, sc=sc.values, hi=pk["high"].values, gap=gap.values, f24=d["f24"].values, ok=ok.values, sdv=s1.values)
        d = d[ok].copy(); d["sym"] = s; d["i"] = IDX.get_indexer(d.index); parts.append(d)
    return pd.concat(parts), side

def sim(side, sig, thr, ex, i0, i1, cost=0.003, delay=0):
    out = []; n = len(IDX)
    for s, sd in side.items():
        g = sig[s]; sc, pc, Fv, okv = sd["sc"], sd["pc"], sd["F"], sd["ok"]; i = max(i0, 6)
        while i < min(i1, n - 2):
            if okv[i] and np.isfinite(g[i]) and g[i] >= thr:
                x = i + 1
                while x < min(i + 180, n - 2) and np.isfinite(sd["gap"][x]) and not (np.isfinite(g[x]) and g[x] < ex): x += 1
                if not np.isfinite(sd["gap"][x]): x = x - 1                       # market stopped trading: out at the last live bar
                a, b = i + delay, x + delay
                if b > a and all(np.isfinite(v) for v in (sc[a], pc[a], sc[b], pc[b])):
                    fs = Fv[a + 1:b + 1].sum(); cv = (sc[b] / sc[a] - 1) - (pc[b] / pc[a] - 1)
                    out.append((s, i, (b - a) / 6, fs, cv, fs + cv - cost, np.nanmax(sd["hi"][a:b + 1]) / pc[a] - 1, sd["sdv"][i] / 1e6, sd["gap"][i]))
                else:
                    out.append((s, i, 1 / 6, 0.0, 0.0, -cost, 0.0, sd["sdv"][i] / 1e6, sd["gap"][i]))
                i = x + 2
            else: i += 1
    return pd.DataFrame(out, columns=["sym", "i", "days", "fund", "conv", "net", "maxrun", "spot_m", "gap0"])

def summ(E, years):
    if not len(E): return {"n": 0, "total_net_pct": 0.0, "net_per_day_held_pct": 0.0}
    return {"n": len(E), "per_year": round(len(E) / years, 0), "coins": int(E.sym.nunique()), "total_net_pct": round(E.net.sum() * 100, 1), "mean_net_pct": round(E.net.mean() * 100, 3), "median_net_pct": round(E.net.median() * 100, 3),
            "win": round(float((E.net > 0).mean()), 3), "net_per_day_held_pct": round(E.net.sum() / E.days.sum() * 100, 3), "days_median": round(E.days.median(), 2),
            "conv_mean_pct": round(E.conv.mean() * 100, 3), "fund_mean_pct": round(E.fund.mean() * 100, 3), "worst_pct": round(E.net.min() * 100, 1), "p5_pct": round(E.net.quantile(.05) * 100, 2),
            "gap_at_entry_median_pct": round(E.gap0.median() * 100, 3), "spot_usd_24h_median_m": round(E.spot_m.median(), 1), "maxrun_p90_pct": round(E.maxrun.quantile(.9) * 100, 1)}

def run():
    D, side = build(); print("rows", len(D), "coins", D.sym.nunique(), flush=True)
    yr = D.index.year.values; D["pred"] = np.nan; D["pred_conv"] = np.nan
    P_ = dict(n_estimators=400, num_leaves=31, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=300, verbose=-1, random_state=0)
    for Y in range(2021, 2027):
        tr = (D.index < pd.Timestamp(f"{Y}-01-01", tz="UTC") - pd.Timedelta(days=4)) & D.y.notna(); te = yr == Y
        m = lgb.LGBMRegressor(**P_).fit(D.loc[tr, FEATS].values, D.loc[tr, "y"].clip(-0.05, 0.05).values); D.loc[te, "pred"] = m.predict(D.loc[te, FEATS].values)
        m2 = lgb.LGBMRegressor(**P_).fit(D.loc[tr, FEATS].values, D.loc[tr, "conv"].clip(-0.05, 0.05).values); D.loc[te, "pred_conv"] = m2.predict(D.loc[te, FEATS].values)
        print(Y, "train", int(tr.sum()), "test", int(te.sum()), flush=True)
    res = {"feature_importance_last_fit": {k: round(float(v), 3) for k, v in sorted(zip(FEATS, m.feature_importances_ / m.feature_importances_.sum()), key=lambda x: -x[1])[:12]}, "accuracy": {}}
    T = D[D.pred.notna() & D.y.notna()]
    for nm, msk in (("2021", T.index.year == 2021), ("2022_2026", T.index.year >= 2022), ("2024_2026", T.index.year >= 2024)):
        t = T[msk]; yc = t.y.clip(-0.05, 0.05); cc = t.conv.clip(-0.05, 0.05)
        a = {"rows": len(t), "corr_total": round(float(np.corrcoef(t.pred, yc)[0, 1]), 3), "corr_convergence": round(float(np.corrcoef(t.pred_conv, cc)[0, 1]), 3),
             "naive_corr_convergence(gap closes fully)": round(float(np.corrcoef(t.gap, cc)[0, 1]), 3), "corr_funding": round(float(np.corrcoef(t.pred - t.pred_conv, t.fnd)[0, 1]), 3)}
        for q in (0.003, 0.005, 0.01):
            h = t[t.pred >= q]; a[f"forecast_ge_{q*100:g}pct"] = {"n": len(h), "forecast_mean_pct": round(float(h.pred.mean() * 100), 3) if len(h) else None, "realised_mean_pct": round(float(h.y.mean() * 100), 3) if len(h) else None,
                                                                  "realised_conv_pct": round(float(h.conv.mean() * 100), 3) if len(h) else None, "realised_fund_pct": round(float(h.fnd.mean() * 100), 3) if len(h) else None}
        res["accuracy"][nm] = a; print(nm, json.dumps(a), flush=True)
    sigm = {s: np.full(len(IDX), np.nan) for s in side}
    for s, g in D[D.pred.notna()].groupby("sym"): sigm[s][g["i"].values] = g["pred"].values
    sigg = {s: sd["gap"] for s, sd in side.items()}; sigf = {s: sd["f24"] for s, sd in side.items()}
    gi = lambda d: int(IDX.get_indexer([pd.Timestamp(d, tz="UTC")])[0]); res["trade"] = {}
    for nm, a, b, yrs in (("2021", gi("2021-01-01"), gi("2022-01-01"), 1.0), ("2022_2026", gi("2022-01-01"), len(IDX), 4.9), ("2024_2026", gi("2024-01-01"), len(IDX), 2.9)):
        for k, sg, thr in (("model_0.3", sigm, 0.003), ("model_0.5", sigm, 0.005), ("model_1.0", sigm, 0.01), ("gap_rule", sigg, 0.005), ("funding_rule", sigf, 0.005)):
            E = sim(side, sg, thr, 0.001, a, b); r = summ(E, yrs)
            r["total_net_at_0.6pct_cost"] = round((E.net.sum() - 0.003 * len(E)) * 100, 1) if len(E) else 0.0
            E1 = sim(side, sg, thr, 0.001, a, b, delay=1); r["one_bar_late"] = {"total_net_pct": round(E1.net.sum() * 100, 1) if len(E1) else 0.0, "mean_net_pct": round(E1.net.mean() * 100, 3) if len(E1) else None}
            if len(E): r["by_year_total_net_pct"] = (E.groupby(IDX[E.i.values].year).net.sum() * 100).round(1).to_dict()
            res["trade"][f"{nm}_{k}"] = r; print(nm, k, json.dumps(r), flush=True)
            if nm == "2022_2026" and k == "model_0.5": E.assign(t=IDX[E.i.values]).to_csv("out/carry/events_spreadml.csv", index=False)
    t = res["trade"]; m = t["2022_2026_model_0.5"]
    res["pass"] = bool(all(m["total_net_pct"] > t[f"2022_2026_{b}"]["total_net_pct"] and m["net_per_day_held_pct"] > t[f"2022_2026_{b}"]["net_per_day_held_pct"] for b in ("gap_rule", "funding_rule"))
                       and m["total_net_at_0.6pct_cost"] > 0 and m["one_bar_late"]["total_net_pct"] > 0)
    json.dump(res, open("out/carry/results_spreadml.json", "w"), indent=1); print("PASS", res["pass"], flush=True)

if __name__ == "__main__":
    {"spec": spec, "run": run}[sys.argv[1]]()
