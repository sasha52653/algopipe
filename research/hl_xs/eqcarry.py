"""Test 8: funding carry on HL tokenized-stock perps (trade.xyz): short the perp, hold the real share.
Daily marks at the stock's own closing time: stock close (Yahoo, with dividends) vs the perp's hourly close at that time.
  python3 eqcarry.py -> out/carry/results_eqcarry.json
"""
import glob, json, os
import numpy as np, pandas as pd
import study as S
_c4, _h4, _l4, _v4, _ = S.load_panel("4h"); _dv4 = (_c4 * _v4).rolling(42, min_periods=18).sum() / 7

def load(tk):
    y = json.load(open(f"data/eq/yahoo/{tk}.json")); p = json.load(open(f"data/eq/perp1h/{tk}.json"))
    try: r = y["chart"]["result"][0]; q = r["indicators"]["quote"][0]; m = r["meta"]
    except Exception: return None
    if not p or (m.get("currency") != "USD" and tk != "SP500") or not m.get("exchangeTimezoneName", "").startswith("America/New_York"): return None
    d = pd.DataFrame({"S": q["close"]}, index=pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize()).dropna()
    d = d[~d.index.duplicated()]
    d["tclose"] = (d.index + pd.Timedelta(hours=16)).tz_convert("UTC")
    div = {pd.Timestamp(int(k), unit="s", tz="UTC").tz_convert("America/New_York").normalize(): v["amount"] for k, v in (r.get("events", {}).get("dividends") or {}).items()}
    d["div"] = pd.Series(div).reindex(d.index).fillna(0.0) if div else 0.0
    P = pd.DataFrame(p, columns=["t", "c", "h", "l", "dv"]); P.index = pd.to_datetime(P["t"], unit="ms", utc=True).dt.round("1h"); P = P[~P.index.duplicated()]
    d["P"] = P["c"].reindex(d["tclose"]).values
    c4 = _c4[f"xyz:{tk}"]                                           # before the 1h history starts: 4h bar closing at 20:00 UTC (1h early in winter)
    d["P"] = d["P"].where(d["P"].notna() | (d["tclose"] >= P.index[0]).values, c4.reindex(d["tclose"].dt.floor("4h")).values)
    f = json.load(open(f"data/funding/xyz__{tk}.json")) if os.path.exists(f"data/funding/xyz__{tk}.json") else []
    if len(f) < 100: return None
    F = pd.Series([x[1] for x in f], index=pd.to_datetime([x[0] // 3600000 * 3600000 for x in f], unit="ms", utc=True)); F = F[~F.index.duplicated()].sort_index()
    cs = F.cumsum(); tc = d["tclose"].values
    at = cs.reindex(cs.index.union(pd.DatetimeIndex(d["tclose"]))).ffill().reindex(pd.DatetimeIndex(d["tclose"])).values
    d["fund"] = np.r_[np.nan, np.diff(at)]
    d.loc[d["tclose"] < F.index[0], "fund"] = np.nan
    d["dv"] = _dv4[f"xyz:{tk}"].reindex(d["tclose"].dt.floor("4h")).values
    d["sret"] = (d["S"] + d["div"]) / d["S"].shift(1) - 1; d["pret"] = d["P"] / d["P"].shift(1) - 1
    d["basis"] = d["sret"] - d["pret"]; d["gap"] = np.log(d["P"] / d["S"])
    # weekend / closed-hours risk for the short: perp high between one close and the next open, vs the perp at the close
    hi = P["h"]; nxt_open = (d.index.to_series().shift(-1) + pd.Timedelta(hours=9, minutes=30)).dt.tz_convert("UTC")
    run = []
    for a, b, pc in zip(d["tclose"], nxt_open, d["P"]):
        seg = hi[(hi.index > a) & (hi.index <= b)] if pd.notna(b) and a >= P.index[0] else hi.iloc[:0]
        run.append(seg.max() / pc - 1 if len(seg) and np.isfinite(pc) else np.nan)
    d["closed_run"] = run
    return d

names = sorted(os.path.basename(p)[:-5] for p in glob.glob("data/eq/perp1h/*.json"))
D, skipped = {}, []
for tk in names:
    d = load(tk) if os.path.exists(f"data/eq/yahoo/{tk}.json") else None
    if d is None or d["P"].notna().sum() < 30: skipped.append(tk); continue
    v = d.dropna(subset=["sret", "pret"]); c = np.corrcoef(v["sret"], v["pret"])[0, 1]
    if c < 0.97: skipped.append(f"{tk}(corr {c:.2f})"); continue
    bad = d["basis"].abs() > 0.15                                   # split or data error days
    d.loc[bad, ["basis", "sret", "pret"]] = np.nan; d.attrs["corr"] = c; d.attrs["bad_days"] = int(bad.sum()); D[tk] = d
print("names", len(D), "| skipped", skipped)
days = sorted(set().union(*[set(d.index) for d in D.values()]))
W = lambda col: pd.DataFrame({k: d[col] for k, d in D.items()}).reindex(days)
FU, BA, DV, GAP, PR, DIV, S_ = W("fund"), W("basis"), W("dv"), W("gap"), W("pret"), W("div"), W("S")
live = FU.notna() & BA.notna() & (DV > 1e6)
yrs = lambda n: n / 252
per = {}
for k, d in D.items():
    m = live[k]; n = int(m.sum())
    if n < 20: continue
    g = (GAP[k] - GAP[k].rolling(20, min_periods=5).median())[m]
    per[k] = {"days": n, "fund_pct_yr": round(FU[k][m].sum() / yrs(n) * 100, 1), "basis_pct_yr": round(BA[k][m].sum() / yrs(n) * 100, 1), "div_pct_yr": round((DIV[k] / S_[k].shift(1))[m].sum() / yrs(n) * 100, 2),
              "basis_daily_sd_pct": round(BA[k][m].std() * 100, 2), "gap_sd_pct": round(g.std() * 100, 2), "neg_funding_days": round(float((FU[k][m] < 0).mean()), 2),
              "perp_usd_day_m": round(float(DV[k][m].median() / 1e6), 1), "corr": round(d.attrs["corr"], 3), "worst_closed_run_pct": round(float(d["closed_run"].max() * 100), 1)}
def run(Wt, cost_bps):
    Wt = Wt.fillna(0.0); Wl = Wt.shift(1).fillna(0.0)
    fund = (Wl * FU.fillna(0)).sum(axis=1); basis = (Wl * BA.fillna(0)).sum(axis=1); cost = Wt.diff().abs().sum(axis=1).fillna(0) * (cost_bps + 2) / 1e4
    act = Wl.sum(axis=1) > 0; net = (fund + basis - cost)[act.idxmax():]; n = len(net); g = Wl.sum(axis=1)[net.index].mean(); eq = net.cumsum()
    mo = (net.groupby(net.index.strftime("%Y-%m")).sum() * 100).round(2).to_dict()
    return {"from": str(net.index[0].date()), "net_pct_yr": round(net.sum() / yrs(n) * 100, 1), "fund_pct_yr": round(fund[net.index].sum() / yrs(n) * 100, 1), "basis_pct_yr": round(basis[net.index].sum() / yrs(n) * 100, 1),
            "cost_pct_yr": round(cost[net.index].sum() / yrs(n) * 100, 1), "sharpe": round(net.mean() / net.std() * np.sqrt(252), 2), "maxdd_pct": round((eq.cummax() - eq).max() * 100, 2),
            "worst_day_pct": round(net.min() * 100, 2), "avg_deployed": round(g, 2), "net_per_deployed_pct_yr": round(net.sum() / yrs(n) * 100 / max(g, 1e-9), 1), "avg_names": round(float((Wl > 0).sum(axis=1)[net.index].mean()), 1), "by_month_net": mo}
res = {"n_names": len(D), "skipped": skipped, "window": [str(days[0].date()), str(days[-1].date())]}
Weq = live.astype(float).div(live.sum(axis=1).replace(0, np.nan), axis=0)
tr7 = FU.rolling(5, min_periods=4).sum() * (252 / 5)
def sticky(N_, ent, ex):
    sig = tr7.where(live).values; held = np.zeros(sig.shape[1], bool); Wv = np.zeros_like(sig)
    for i in range(len(sig)):
        x = np.nan_to_num(sig[i], nan=-1); held &= x > ex
        cand = np.where(~held & (x > ent))[0]; room = N_ - held.sum()
        if room > 0 and len(cand): held[cand[np.argsort(-x[cand])][:room]] = True
        Wv[i] = held / N_
    return pd.DataFrame(Wv, index=live.index, columns=live.columns)
for cb in (7.5, 15):
    res[f"all_names_equal_cost{cb}"] = run(Weq, cb)
    res[f"sticky_top10_in15_out3_cost{cb}"] = run(sticky(10, 0.15, 0.03), cb)
    res[f"sticky_top10_in25_out5_cost{cb}"] = run(sticky(10, 0.25, 0.05), cb)
    big = [k for k in ("XYZ100", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "META") if k in live]
    Wb = live[big].astype(float).div(live[big].sum(axis=1).replace(0, np.nan), axis=0).reindex(columns=live.columns)
    res[f"mega_caps_equal_cost{cb}"] = run(Wb, cb)
cr = pd.concat([d["closed_run"] for d in D.values()]).dropna()
res["closed_hours_perp_rise_pct"] = {"p50": round(cr.quantile(.5) * 100, 2), "p95": round(cr.quantile(.95) * 100, 2), "p99": round(cr.quantile(.99) * 100, 2), "max": round(cr.max() * 100, 1)}
allf = FU.where(live).stack(); res["funding_all_name_days"] = {"mean_pct_yr": round(allf.mean() * 252 * 100, 1), "median_pct_yr": round(allf.median() * 252 * 100, 1), "share_negative": round(float((allf < 0).mean()), 3)}
res["per_name"] = dict(sorted(per.items(), key=lambda x: -x[1]["fund_pct_yr"]))
json.dump(res, open("out/carry/results_eqcarry.json", "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict) and "net_pct_yr" in v: print(k, {a: b for a, b in v.items() if a != "by_month_net"})
print(res["closed_hours_perp_rise_pct"], res["funding_all_name_days"])
t = pd.DataFrame(res["per_name"]).T; print(t[t.basis_pct_yr.abs() > 8].to_string()); print(t.head(12).to_string()); print(t.tail(8).to_string()); print(t[["fund_pct_yr", "basis_pct_yr", "basis_daily_sd_pct", "gap_sd_pct"]].describe().round(2).to_string())
