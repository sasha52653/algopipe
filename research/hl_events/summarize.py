"""The event study's tests: for each event definition, horizon and side, the net return per trade (after the measured
spread and fees), with a t clustered by day and a false-discovery control over all tests.
Usage: summarize.py EVENTS.parquet [OUT.json]"""
import sys, json, math
import numpy as np, pandas as pd

ev = pd.read_parquet(sys.argv[1])
n0 = len(ev)
ev = ev[np.isfinite(ev["net_long"]) & np.isfinite(ev["net_short"]) & np.isfinite(ev["mid_ret"]) & (ev["spread"] >= 0) & (ev["spread"] <= 0.05) & (ev["mid_ret"].abs() <= 0.5)
        & (ev["net_long"].abs() <= 0.6) & (ev["net_short"].abs() <= 0.6)].copy()
print("rows dropped as bad quotes (no or absurd impact prices, moves over 50%):", n0 - len(ev), "of", n0)
ev["day"] = ev["time"] // (86400 * 10**9)
dt = pd.to_datetime(ev["time"], utc=True); ev["half"] = dt.dt.year.astype(str) + "H" + np.where(dt.dt.month <= 6, "1", "2")
ev["fam"] = ev["kind"].str.replace(r"\d+$", "", regex=True); ev["K"] = ev["kind"].str.extract(r"(\d+)$")[0].fillna("0").astype(int)


def stat(x, day):
    n = len(x); m = x.mean()
    g = pd.Series(x - m).groupby(day).sum()
    se = math.sqrt(float((g ** 2).sum())) / n if n > 1 else float("nan")
    return m, (m / se if se > 0 else 0.0), g.size


rows = []
OI = {"any": lambda d: np.ones(len(d), bool), "oi falls >=1%": lambda d: d["doi"].to_numpy() <= -0.01, "oi falls >=3%": lambda d: d["doi"].to_numpy() <= -0.03,
      "oi rises >=1%": lambda d: d["doi"].to_numpy() >= 0.01}
ADV = {"all coins >= $1M/day": 1e6, "coins >= $20M/day": 2e7}
for (fam, K, N, h), d in ev.groupby(["fam", "K", "N", "h"], sort=True):
    for oname, of in (OI.items() if fam in ("drop", "spike") else [("any", OI["any"])]):
        for aname, amin in ADV.items():
            k = of(d) & (d["adv"].to_numpy() >= amin); x = d[k]
            if len(x) < 150:
                continue
            for side, col, sgn in (("long", "net_long", 1), ("short", "net_short", -1)):
                r = x[col].to_numpy(); m, t, nd = stat(r, x["day"].to_numpy())
                gross = sgn * x["mid_ret"].to_numpy(); adj = sgn * (x["mid_ret"] - x["btc_ret"]).to_numpy()
                hy = {k2: round(float(v.mean() * 1e4), 1) for k2, v in pd.Series(r).groupby(x["half"].to_numpy())}
                srt = np.sort(r)[::-1]; top = float(srt[:max(1, len(r) // 100)].sum() / r.sum()) if r.sum() > 0 else None
                rows.append({"event": f"{fam} z>={K}" + (f" over {N}m" if N else ""), "oi": oname, "coins": aname, "hold_min": int(h), "side": side, "n": int(len(r)), "days": int(nd),
                             "net_bps": round(float(m * 1e4), 1), "t": round(float(t), 2), "median_bps": round(float(np.median(r) * 1e4), 1), "win": round(float((r > 0).mean()), 3),
                             "gross_bps": round(float(gross.mean() * 1e4), 1), "vs_btc_bps": round(float(np.nanmean(adj) * 1e4), 1),
                             "cost_bps": round(float((gross.mean() - m) * 1e4), 1), "by_half": hy, "top1pct_share": None if top is None else round(top, 2),
                             "per_year": round(len(r) / ((ev["time"].max() - ev["time"].min()) / (365 * 86400e9)), 0)})
R = pd.DataFrame(rows)
p = np.array([0.5 * math.erfc(t / math.sqrt(2)) for t in R["t"]])              # one-sided: net > 0
order = np.argsort(p); n = len(p); kmax = 0
for rank, i in enumerate(order, 1):
    if p[i] <= 0.1 * rank / n:
        kmax = rank
R["discovery"] = False; R.loc[order[:kmax], "discovery"] = True
print(len(ev), "event-horizon rows;", ev.groupby("fam")["time"].nunique().to_dict())
print(n, "tests;", int(R["discovery"].sum()), "discoveries at a 10% false-discovery rate; tests with net > 0:", int((R["net_bps"] > 0).sum()))
S = R[R["discovery"]].sort_values("t", ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(S.head(40)[["event", "oi", "coins", "hold_min", "side", "n", "days", "per_year", "net_bps", "t", "median_bps", "win", "gross_bps", "vs_btc_bps", "cost_bps", "top1pct_share"]].to_string(index=False))
print("\nbest by t even if not discoveries:")
print(R.sort_values("t", ascending=False).head(15)[["event", "oi", "coins", "hold_min", "side", "n", "net_bps", "t", "gross_bps", "cost_bps", "by_half"]].to_string(index=False))
print("\nlargest gross reactions (before costs), n >= 300:")
G = R[R["n"] >= 300].sort_values("gross_bps", ascending=False).head(12)
print(G[["event", "oi", "coins", "hold_min", "side", "n", "gross_bps", "cost_bps", "net_bps", "t"]].to_string(index=False))
if len(sys.argv) > 2:
    json.dump(rows, open(sys.argv[2], "w"))
