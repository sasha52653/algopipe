"""The one validation shot of the pre-registered event trade, plus its neighbours for context only.
Pre-registered: long after drop z>=4 over 15 minutes with open interest down >=3%, coins >= $20M/day, held 60 minutes.
Pass: net > 0 with day-clustered t >= 2, and not carried by a handful of days.
Usage: validate.py EVENTS.parquet [OUT.json]"""
import sys, json, math
import numpy as np, pandas as pd

ev = pd.read_parquet(sys.argv[1]); n0 = len(ev)
ev = ev[np.isfinite(ev["net_long"]) & np.isfinite(ev["net_short"]) & np.isfinite(ev["mid_ret"]) & (ev["spread"] >= 0) & (ev["spread"] <= 0.05) & (ev["mid_ret"].abs() <= 0.5)
        & (ev["net_long"].abs() <= 0.6) & (ev["net_short"].abs() <= 0.6)].copy()          # the same bad-quote filter as on development
ev["day"] = ev["time"] // (86400 * 10**9); ev["month"] = pd.to_datetime(ev["time"], utc=True).dt.strftime("%Y-%m")


def pick(kind, N, doi, adv, h):
    return ev[(ev["kind"] == kind) & (ev["N"] == N) & (ev["doi"] <= doi) & (ev["adv"] >= adv) & (ev["h"] == h)]


def stat(x):
    r = x["net_long"].to_numpy(); n = len(r)
    if n < 2:
        return {"n": n}
    m = r.mean(); g = pd.Series(r - m).groupby(x["day"].to_numpy()).sum(); se = math.sqrt(float((g ** 2).sum())) / n
    byday = pd.Series(r).groupby(x["day"].to_numpy()).sum().sort_values(ascending=False); tot = float(r.sum())
    cnt = x.groupby("day")["coin"].nunique(); k = x["day"].map(cnt).to_numpy()
    return {"n": n, "days": int(g.size), "coins": int(x["coin"].nunique()), "net_bps": round(m * 1e4, 1), "t": round(m / se, 2) if se > 0 else 0.0,
            "gross_bps": round(float(x["mid_ret"].mean()) * 1e4, 1), "median_bps": round(float(np.median(r)) * 1e4, 1), "win": round(float((r > 0).mean()), 3),
            "sum_pct": round(tot * 100, 1), "top3_days_share": round(float(byday.head(3).sum() / tot), 2) if tot > 0 else None,
            "top5_days_share": round(float(byday.head(5).sum() / tot), 2) if tot > 0 else None,
            "without_top3_days_bps": round(float(byday.iloc[3:].sum() / max(1, n - int(x["day"].isin(byday.index[:3]).sum()))) * 1e4, 1),
            "days_positive": round(float((byday > 0).mean()), 2),
            "by_month": {a: [int(len(b)), round(float(b.mean()) * 1e4, 1)] for a, b in pd.Series(r).groupby(x["month"].to_numpy())},
            "by_coins_that_day": {lab: [int(s.sum()), round(float(r[s].mean()) * 1e4, 1)] for lab, s in (("1", k == 1), ("2", k == 2), ("3-10", (k >= 3) & (k <= 10)), (">10", k > 10)) if s.any()}}


out = {"rows_dropped": n0 - len(ev), "span": [str(pd.to_datetime(ev["time"].min(), utc=True)), str(pd.to_datetime(ev["time"].max(), utc=True))],
       "preregistered": stat(pick("drop4", 15, -0.03, 2e7, 60)),
       "neighbours": {"oi -1%, 15m, 60m": stat(pick("drop4", 15, -0.01, 2e7, 60)), "drop6 5m oi -1%, 60m": stat(pick("drop6", 5, -0.01, 2e7, 60)),
                      "drop4 5m oi -3%, 240m": stat(pick("drop4", 5, -0.03, 2e7, 240)), "prereg, hold 15m": stat(pick("drop4", 15, -0.03, 2e7, 15)),
                      "prereg, hold 240m": stat(pick("drop4", 15, -0.03, 2e7, 240)), "prereg, all coins >= $1M": stat(pick("drop4", 15, -0.03, 1e6, 60)),
                      "prereg, any oi": stat(pick("drop4", 15, 9e9, 2e7, 60))}}
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"))
