"""Funding-rate carry (long spot, short perp) on Binance history, 2020-01..2026-11.
  python3 carry.py  -> out/carry/results.json
"""
import glob, json, os
import numpy as np, pandas as pd
BH = "data/bhist"
IDX = pd.date_range("2020-01-01", "2026-11-26", freq="4h", tz="UTC")
ms = IDX.as_unit("ms").asi8

def rd(p, cols):
    df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    return df[~df.index.duplicated()][cols].reindex(IDX)

pc, sc, fd, pdv, sdv = {}, {}, {}, {}, {}
for p in sorted(glob.glob(f"{BH}/funding/*.csv")):
    s = os.path.basename(p)[:-4]; q = f"{BH}/spot/{s}.csv"; k = f"{BH}/klines/{s}.csv"
    if not (os.path.exists(q) and os.path.getsize(q) > 100 and os.path.exists(k)):
        continue
    sp, pk = rd(q, ["s_c", "s_qv"]), rd(k, ["close", "volume"])
    fs = [x for x in (p, f"{BH}/funding_late/{s}.csv") if os.path.exists(x)]
    f = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates("calc_time")
    t = pd.to_numeric(f["calc_time"], errors="coerce").values; r = pd.to_numeric(f["rate"], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(r) & (t >= ms[0] - 4 * 3600 * 1000); b = np.searchsorted(ms, t[ok].astype(np.int64)); g = b < len(ms)
    a = np.full(len(ms), np.nan); agg = np.bincount(b[g], weights=r[ok][g], minlength=len(ms))
    if g.sum() == 0: continue
    a[b[g].min():b[g].max() + 1] = agg[b[g].min():b[g].max() + 1]
    pc[s], sc[s], fd[s] = pk["close"], sp["s_c"], a
    pdv[s], sdv[s] = pk["close"] * pk["volume"], sp["s_qv"]
PC, SC, PDV, SDV = (pd.DataFrame(d, index=IDX) for d in (pc, sc, pdv, sdv)); FD = pd.DataFrame(fd, index=IDX)
print("coins with perp+spot+funding:", PC.shape[1])
# hedged leg return: long spot, short perp (prefix ratio cancels in returns)
H = (SC.pct_change(fill_method=None) - PC.pct_change(fill_method=None))
live = PC.notna() & SC.notna() & FD.notna()
liq = (PDV.rolling(42, min_periods=30).sum() / 7 > 20e6) & (SDV.rolling(42, min_periods=30).sum() / 7 > 5e6) & live

def run(W, cost_bps):
    W = W.fillna(0.0)
    Wl = W.shift(1).fillna(0.0)                                          # positions held over the bar
    fund = (Wl * FD.fillna(0)).sum(axis=1)                               # short perp receives positive funding
    basis = (Wl * H.fillna(0)).sum(axis=1)
    cost = W.diff().abs().sum(axis=1).fillna(0) * 2 * cost_bps / 1e4    # two legs
    net = fund + basis - cost
    yrs = len(net) / (6 * 365)
    by = pd.DataFrame({"fund": fund, "basis": basis, "cost": cost, "net": net}).groupby(net.index.year).sum() * 100
    eq = net.cumsum(); dd = (eq.cummax() - eq).max() * 100
    d = net.resample("1D").sum()
    return {"net_pct_yr": round(net.sum() / yrs * 100, 1), "fund_pct_yr": round(fund.sum() / yrs * 100, 1),
            "basis_pct_yr": round(basis.sum() / yrs * 100, 1), "cost_pct_yr": round(cost.sum() / yrs * 100, 1),
            "sharpe": round(d.mean() / d.std() * np.sqrt(365), 2), "maxdd_pct": round(dd, 1), "worst_day_pct": round(d.min() * 100, 2),
            "avg_gross": round(W.sum(axis=1).mean(), 2), "by_year_net": by["net"].round(1).to_dict(), "by_year_fund": by["fund"].round(1).to_dict()}

res = {}
for s in ("BTCUSDT", "ETHUSDT"):
    W = pd.DataFrame(0.0, index=IDX, columns=PC.columns); W[s] = live[s].astype(float)
    res[f"static_{s}"] = run(W, 7.5)
W = pd.DataFrame(0.0, index=IDX, columns=PC.columns); W[["BTCUSDT", "ETHUSDT"]] = live[["BTCUSDT", "ETHUSDT"]].astype(float) / 2
res["static_btc_eth"] = run(W, 7.5)
# negative funding share
for s in ("BTCUSDT", "ETHUSDT"):
    f = FD[s].dropna(); f = f[f != 0]; res[f"neg_funding_share_{s}"] = round(float((f < 0).mean()), 3)
# rotating: top-N liquid coins by trailing 3d funding, only if trailing annualized > threshold, daily rebalance
tr = FD.rolling(18, min_periods=18).sum() * (365 / 3)                    # trailing 3d funding, annualized
for N in (5, 10):
    for thr in (0.10, 0.20):
        for cb in (7.5, 15):
            sig = tr.where(liq)
            rk = sig.rank(axis=1, ascending=False)
            W = ((rk <= N) & (sig > thr)).astype(float) / N
            W = W.where(pd.Series(np.arange(len(IDX)) % 6 == 0, index=IDX), np.nan).ffill()   # trade once a day
            res[f"rotate_top{N}_thr{int(thr*100)}_cost{cb}"] = run(W, cb)
json.dump(res, open("out/carry/results.json", "w"), indent=1)
for k, v in res.items():
    print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()})

# sticky rotation: enter when trailing 7d funding > enter_thr (annualized), hold until it drops below exit_thr; max N names, equal 1/N
tr7 = FD.rolling(42, min_periods=42).sum() * (365 / 7)
for N, ent, ex in ((10, 0.20, 0.05), (10, 0.30, 0.0), (20, 0.15, 0.03)):
    for cb in (7.5, 15):
        s7 = tr7.where(liq).values; held = np.zeros(s7.shape[1], bool); Wv = np.zeros_like(s7)
        for i in range(0, len(IDX)):
            if i % 6 == 0:
                x = s7[i]
                held &= np.nan_to_num(x, nan=-1) > ex
                cand = np.where(~held & (np.nan_to_num(x, nan=-1) > ent))[0]
                room = N - held.sum()
                if room > 0 and len(cand):
                    held[cand[np.argsort(-x[cand])][:room]] = True
            Wv[i] = held / N
        res[f"sticky_top{N}_in{int(ent*100)}_out{int(ex*100)}_cost{cb}"] = r = run(pd.DataFrame(Wv, index=IDX, columns=PC.columns), cb)
        print(f"sticky N{N} in{ent} out{ex} cost{cb}", {k: r[k] for k in ("net_pct_yr", "fund_pct_yr", "basis_pct_yr", "cost_pct_yr", "sharpe", "maxdd_pct", "avg_gross", "by_year_net")})
json.dump(res, open("out/carry/results.json", "w"), indent=1)
