"""Funding carry on Hyperliquid: short HL perp, long Binance spot (and, for comparison, short Binance perp).
  python3 hlcarry.py -> out/carry/results_hl.json
"""
import json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B

P = S.Panel("native", "4h"); IDX = P.idx
Fh, _ = N.load_funding(P); Fh[0] = np.nan                 # bar 0 collects all earlier funding
mp = {k: v["symbol"] for k, v in json.load(open("data/bnc/map.json")).items() if v}

def rd(p, cols):
    if not os.path.exists(p) or os.path.getsize(p) < 100: return None
    df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    return df[~df.index.duplicated()][cols].reindex(IDX)

ms = IDX.as_unit("ms").asi8
def bfund(s):
    fs = [x for x in (f"{B.BH}/funding/{s}.csv", f"{B.BH}/funding_late/{s}.csv") if os.path.exists(x)]
    a = np.full(len(ms), np.nan)
    if not fs: return a
    f = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates("calc_time")
    t = pd.to_numeric(f["calc_time"], errors="coerce").values; r = pd.to_numeric(f["rate"], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(r) & (t >= ms[0] - 4 * 3600 * 1000); b = np.searchsorted(ms, t[ok].astype(np.int64)); g = b < len(ms)
    if g.sum(): a[b[g].min():b[g].max() + 1] = np.bincount(b[g], weights=r[ok][g], minlength=len(ms))[b[g].min():b[g].max() + 1]
    return a

cols, SC, SDV, BC, BF, HC, HF, HDV = [], {}, {}, {}, {}, {}, {}, {}
for j, a in enumerate(P.assets):
    s = mp.get(a)
    if not s: continue
    sp = rd(f"{B.BH}/spot/{s}.csv", ["s_c", "s_qv"]); pk = rd(f"{B.BH}/klines/{s}.csv", ["close"])
    if sp is None or pk is None: continue
    cols.append(a); SC[a], SDV[a], BC[a], BF[a] = sp["s_c"], sp["s_qv"], pk["close"], bfund(s)
    HC[a], HF[a], HDV[a] = P.close[a], Fh[:, j], P.dv[a]
D = lambda d: pd.DataFrame(d, index=IDX)[cols]
SC, SDV, BC, BF, HC, HF, HDV = map(D, (SC, SDV, BC, BF, HC, HF, HDV))
print("HL coins with Binance spot:", len(cols), "| window", IDX[0].date(), "->", IDX[-1].date())
sret = SC.pct_change(fill_method=None)
legs = {"hl": (HC.pct_change(fill_method=None), HF), "binance": (BC.pct_change(fill_method=None), BF)}
liq = (HDV.rolling(42, min_periods=30).sum() / 7 > 5e6) & (SDV.rolling(42, min_periods=30).sum() / 7 > 5e6) & HF.notna() & BF.notna() & SC.notna() & HC.notna()

def run(W, venue, cost_perp, cost_spot=10.0):
    pr, F = legs[venue]; W = W.fillna(0.0); Wl = W.shift(1).fillna(0.0)
    fund = (Wl * F.fillna(0)).sum(axis=1); basis = (Wl * (sret - pr).fillna(0)).sum(axis=1)
    cost = W.diff().abs().sum(axis=1).fillna(0) * (cost_perp + cost_spot) / 1e4
    net = fund + basis - cost; yrs = len(net) / (6 * 365)
    d = net.resample("1D").sum(); eq = net.cumsum()
    gross = W.sum(axis=1).mean()
    q = pd.DataFrame({"fund": fund, "basis": basis, "net": net}).groupby(net.index.to_period("Q").astype(str)).sum() * 100
    return {"net_pct_yr": round(net.sum() / yrs * 100, 1), "fund_pct_yr": round(fund.sum() / yrs * 100, 1), "basis_pct_yr": round(basis.sum() / yrs * 100, 1),
            "cost_pct_yr": round(cost.sum() / yrs * 100, 1), "sharpe": round(d.mean() / d.std() * np.sqrt(365), 2), "maxdd_pct": round((eq.cummax() - eq).max() * 100, 1),
            "worst_day_pct": round(d.min() * 100, 2), "avg_deployed": round(gross, 2), "net_per_deployed_pct_yr": round(net.sum() / yrs * 100 / max(gross, 1e-9), 1),
            "by_quarter_net": q["net"].round(1).to_dict(), "by_quarter_fund": q["fund"].round(1).to_dict(), "by_quarter_basis": q["basis"].round(1).to_dict()}

res = {"window": [str(IDX[0]), str(IDX[-1])], "n_coins": len(cols)}
for venue, cp in (("hl", 4.5), ("binance", 5.0)):
    for name, cs in (("BTC", ["BTC"]), ("ETH", ["ETH"]), ("BTC_ETH", ["BTC", "ETH"])):
        W = pd.DataFrame(0.0, index=IDX, columns=cols); W[cs] = liq[cs].astype(float) / len(cs)
        res[f"{venue}_static_{name}"] = run(W, venue, cp)
    # sticky rotation on trailing 7d funding (annualized), decided on HL funding for both venues so the coins are the same
    tr7 = HF.rolling(42, min_periods=42).sum() * (365 / 7)
    if venue == "binance": tr7b = BF.rolling(42, min_periods=42).sum() * (365 / 7)
    for N_, ent, ex in ((10, 0.20, 0.05), (10, 0.30, 0.0), (20, 0.15, 0.03)):
        sig = (tr7 if venue == "hl" else tr7b).where(liq).values
        held = np.zeros(len(cols), bool); Wv = np.zeros_like(sig)
        for i in range(len(IDX)):
            if i % 6 == 0:
                x = np.nan_to_num(sig[i], nan=-1); held &= x > ex
                cand = np.where(~held & (x > ent))[0]; room = N_ - held.sum()
                if room > 0 and len(cand): held[cand[np.argsort(-x[cand])][:room]] = True
            Wv[i] = held / N_
        for cp2, tag in ((cp, ""), (cp * 2, "_2xcost")):
            res[f"{venue}_sticky_top{N_}_in{int(ent*100)}_out{int(ex*100)}{tag}"] = run(pd.DataFrame(Wv, index=IDX, columns=cols), venue, cp2, 10.0 * (2 if tag else 1))
# funding level comparison on the same coins and bars
both = HF.notna() & BF.notna()
for a in ("BTC", "ETH"):
    m = both[a]; res[f"funding_ann_{a}"] = {"hl": round(HF[a][m].sum() / (m.sum() / 2190) * 100, 1), "binance": round(BF[a][m].sum() / (m.sum() / 2190) * 100, 1),
                                         "hl_neg_share_bars": round(float((HF[a][m] < 0).mean()), 3)}
hf_m = HF.where(liq).stack(); bf_m = BF.where(liq).stack()
res["funding_ann_liquid_avg"] = {"hl": round(hf_m.mean() * 2190 * 100, 1), "binance": round(bf_m.mean() * 2190 * 100, 1)}
mo = pd.DataFrame({"hl_btc": HF["BTC"], "bn_btc": BF["BTC"], "hl_eth": HF["ETH"], "bn_eth": BF["ETH"]}).resample("ME").sum() * (365 / 30.4) * 100
res["monthly_funding_ann"] = {str(k.date())[:7]: v for k, v in mo.round(1).to_dict("index").items()}
json.dump(res, open("out/carry/results_hl.json", "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict) and "net_pct_yr" in v:
        print(k, {kk: v[kk] for kk in ("net_pct_yr", "fund_pct_yr", "basis_pct_yr", "cost_pct_yr", "sharpe", "maxdd_pct", "worst_day_pct", "avg_deployed", "net_per_deployed_pct_yr")})
    elif not isinstance(v, dict) or k.startswith("funding"):
        print(k, v)
