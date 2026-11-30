"""Spread convergence: perp trades above spot by >= X% -> short perp, long spot, exit when the gap closes (< 0.1%) or after 30 days.
Binance perp vs Binance spot, 4h closes, 2020-2026.  -> out/carry/results_spread.json
"""
import glob, json, os
import numpy as np, pandas as pd
import fundpred as FP
IDX = FP.IDX; BH = "data/bhist"; rows = []
for p in sorted(glob.glob(f"{BH}/funding/*.csv")):
    s = os.path.basename(p)[:-4]
    sp, pk = FP.rd(f"{BH}/spot/{s}.csv", ["s_c", "s_qv"]), FP.rd(f"{BH}/klines/{s}.csv", ["close", "high", "volume"])
    if sp is None or pk is None: continue
    F = FP.fund(s); Fv = F.fillna(0).values; f24 = F.rolling(6, min_periods=6).sum().values
    sc, pc, hi = sp["s_c"].values, pk["close"].values, pk["high"].values
    ratio = pc / sc; mult = 10 ** np.round(np.log10(np.nanmedian(ratio))); gap = ratio / mult - 1
    sdv = sp["s_qv"].rolling(6, min_periods=3).sum().values; n = len(IDX)
    pdv = (pk["close"] * pk["volume"]).rolling(6, min_periods=3).sum().values
    livep = (F.notna().rolling(6, min_periods=1).max() > 0).values & (pk["volume"].fillna(0).values > 0) & (sp["s_qv"].fillna(0).values > 0)   # both markets actually trading
    gap = np.where(livep, gap, np.nan)
    for thr in (0.005, 0.01, 0.02):
        i = 6
        while i < n - 1:
            if np.isfinite(gap[i]) and gap[i] >= thr and sdv[i] > 1e6 and pdv[i] > 1e6:
                x = i + 1
                while x < min(i + 180, n - 1) and not (np.isfinite(gap[x]) and gap[x] < 0.001): x += 1
                done = np.isfinite(gap[x])
                xx = x if done else int(np.max(np.nonzero(np.isfinite(gap[i:x + 1]))[0])) + i      # data ended (delisting): mark at the last price
                fs = Fv[i + 1:xx + 1].sum(); conv = (sc[xx] / sc[i] - 1) - (pc[xx] / pc[i] - 1)
                rows.append(dict(sym=s, t=IDX[i], thr=thr, gap0=gap[i], gap1=gap[xx], f24=f24[i], days=(xx - i) / 6, fund=fs, conv=conv, net=fs + conv - 0.003,
                                 maxgap=np.nanmax(gap[i:xx + 1]), maxrun=np.nanmax(hi[i:xx + 1]) / pc[i] - 1, closed=bool(gap[xx] < 0.001), spot_m=sdv[i] / 1e6))
                i = x + 6
            else: i += 1
E = pd.DataFrame(rows); E.to_csv("out/carry/events_spread.csv", index=False); res = {}
def summ(e):
    return {"n": len(e), "coins": int(e.sym.nunique()), "gap_at_entry_median_pct": round(e.gap0.median() * 100, 2), "days_median": round(e.days.median(), 2), "closed_share": round(float(e.closed.mean()), 3),
            "convergence_mean_pct": round(e.conv.mean() * 100, 2), "funding_mean_pct": round(e.fund.mean() * 100, 2), "net_mean_pct": round(e.net.mean() * 100, 2), "net_median_pct": round(e.net.median() * 100, 2),
            "net_at_0.6pct_cost_mean": round((e.net.mean() - 0.003) * 100, 2), "win": round(float((e.net > 0).mean()), 3), "worst_pct": round(e.net.min() * 100, 1), "p5_pct": round(e.net.quantile(.05) * 100, 2),
            "gap_widened_2x_share": round(float((e.maxgap > 2 * e.gap0).mean()), 3), "total_net_pct": round(e.net.sum() * 100, 0), "spot_usd_24h_median_m": round(e.spot_m.median(), 1)}
for thr in (0.005, 0.01, 0.02):
    e = E[E.thr == thr]; res[f"gap_ge_{thr*100:g}pct"] = summ(e) | {"by_year_n": e.groupby(e.t.dt.year).size().to_dict(), "by_year_net_mean_pct": (e.groupby(e.t.dt.year).net.mean() * 100).round(2).to_dict()}
    res[f"gap_ge_{thr*100:g}pct_since_2022"] = summ(e[e.t.dt.year >= 2022]); res[f"gap_ge_{thr*100:g}pct_since_2024"] = summ(e[e.t.dt.year >= 2024])
    print(thr, json.dumps(res[f"gap_ge_{thr*100:g}pct"])); print("  since 2022", json.dumps(res[f"gap_ge_{thr*100:g}pct_since_2022"])); print("  since 2024", json.dumps(res[f"gap_ge_{thr*100:g}pct_since_2024"]))
e = E[E.thr == 0.01]; print(e.nsmallest(8, "net")[["sym", "t", "gap0", "gap1", "days", "fund", "conv", "net", "maxgap"]].to_string())
json.dump(res, open("out/carry/results_spread.json", "w"), indent=1, default=str)
