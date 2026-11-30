"""Which high-funding HL coins can be hedged, and how: Binance spot vs Binance perp (perp-perp funding spread).
  python3 hlcarry2.py -> out/carry/results_hl2.json
"""
import json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B

P = S.Panel("native", "4h"); IDX = P.idx; ms = IDX.as_unit("ms").asi8
Fh, _ = N.load_funding(P); Fh[0] = np.nan
mp = {k: v["symbol"] for k, v in json.load(open("data/bnc/map.json")).items() if v}

def rd(p, cols):
    if not p or not os.path.exists(p) or os.path.getsize(p) < 100: return None
    df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    return df[~df.index.duplicated()][cols].reindex(IDX)

def bfund(s):
    fs = [x for x in (f"{B.BH}/funding/{s}.csv", f"{B.BH}/funding_late/{s}.csv") if os.path.exists(x)]
    a = np.full(len(ms), np.nan)
    if not fs: return a
    f = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates("calc_time")
    t = pd.to_numeric(f["calc_time"], errors="coerce").values; r = pd.to_numeric(f["rate"], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(r) & (t >= ms[0] - 4 * 3600 * 1000); b = np.searchsorted(ms, t[ok].astype(np.int64)); g = b < len(ms)
    if g.sum(): a[b[g].min():b[g].max() + 1] = np.bincount(b[g], weights=r[ok][g], minlength=len(ms))[b[g].min():b[g].max() + 1]
    return a

A = [a for a in P.assets if a != P.factor or True]
HF = pd.DataFrame(Fh, index=IDX, columns=P.assets); HC = P.close; HDV = P.dv
SC, SDV, BC, BDV, BF = {}, {}, {}, {}, {}
for a in P.assets:
    s = mp.get(a)
    sp = rd(f"{B.BH}/spot/{s}.csv" if s else None, ["s_c", "s_qv"]); pk = rd(f"{B.BH}/klines/{s}.csv" if s else None, ["close", "volume"])
    nan = pd.Series(np.nan, index=IDX)
    SC[a], SDV[a] = (sp["s_c"], sp["s_qv"]) if sp is not None else (nan, nan)
    BC[a], BDV[a] = (pk["close"], pk["close"] * pk["volume"]) if pk is not None else (nan, nan)
    BF[a] = pd.Series(bfund(s), index=IDX) if s else nan
SC, SDV, BC, BDV, BF = (pd.DataFrame(d, index=IDX)[P.assets] for d in (SC, SDV, BC, BDV, BF))
d7 = lambda x: x.rolling(42, min_periods=30).sum() / 7
hl_liq = d7(HDV) > 5e6
tr7 = HF.rolling(42, min_periods=42).sum() * (365 / 7)

# 1) where is the high funding?  coin-bars with HL trailing 7d funding > 20%/yr and HL volume > $5M/day
hi = (tr7 > 0.20) & hl_liq
cat = pd.DataFrame("no Binance listing", index=IDX, columns=P.assets)
cat = cat.mask(BC.notna(), "Binance perp only (no spot)")
cat = cat.mask(BC.notna() & SC.notna(), "Binance spot, thin (<$5M/day)")
cat = cat.mask(BC.notna() & SC.notna() & (d7(SDV) > 5e6), "Binance spot, liquid")
fund_next = HF.shift(-1).fillna(0)                                     # funding actually received over the next bar
res = {"high_funding_by_hedgeability": {}}
tot = (fund_next.where(hi)).sum().sum()
for c in ("Binance spot, liquid", "Binance spot, thin (<$5M/day)", "Binance perp only (no spot)", "no Binance listing"):
    m = hi & (cat == c)
    res["high_funding_by_hedgeability"][c] = {"share_of_coin_bars": round(float(m.values.sum() / hi.values.sum()), 3),
                                              "share_of_funding": round(float(fund_next.where(m).sum().sum() / tot), 3),
                                              "avg_funding_while_high_pct_yr": round(float(fund_next.where(m).stack().mean() * 2190 * 100), 1)}
nb = (hi & (cat == "no Binance listing")).sum().sort_values(ascending=False)
res["top_unlisted_high_funding_coins"] = nb[nb > 0].head(15).astype(int).to_dict()

# 2) hedges, sticky top-10 (enter 7d funding > 20%/yr, exit < 5%)
def run(W, hedge_ret, hedge_fund, cost_bps):
    W = W.fillna(0.0); Wl = W.shift(1).fillna(0.0)
    fund = (Wl * HF.fillna(0)).sum(axis=1) - (Wl * hedge_fund.fillna(0)).sum(axis=1)
    basis = (Wl * (hedge_ret - HC.pct_change(fill_method=None)).fillna(0)).sum(axis=1)
    cost = W.diff().abs().sum(axis=1).fillna(0) * cost_bps / 1e4
    net = fund + basis - cost; yrs = len(net) / 2190; d = net.resample("1D").sum(); eq = net.cumsum(); g = W.sum(axis=1).mean()
    q = net.groupby(net.index.to_period("Q").astype(str)).sum() * 100
    return {"net_pct_yr": round(net.sum() / yrs * 100, 1), "fund_spread_pct_yr": round(fund.sum() / yrs * 100, 1), "basis_pct_yr": round(basis.sum() / yrs * 100, 1),
            "cost_pct_yr": round(cost.sum() / yrs * 100, 1), "sharpe": round(d.mean() / d.std() * np.sqrt(365), 2), "maxdd_pct": round((eq.cummax() - eq).max() * 100, 1),
            "worst_day_pct": round(d.min() * 100, 2), "avg_deployed": round(g, 2), "net_per_deployed_pct_yr": round(net.sum() / yrs * 100 / max(g, 1e-9), 1),
            "by_quarter_net": q.round(1).to_dict()}

def sticky(sig, N_=10, ent=0.20, ex=0.05):
    sig = sig.values; held = np.zeros(sig.shape[1], bool); Wv = np.zeros_like(sig)
    for i in range(len(IDX)):
        if i % 6 == 0:
            x = np.nan_to_num(sig[i], nan=-1); held &= x > ex
            cand = np.where(~held & (x > ent))[0]; room = N_ - held.sum()
            if room > 0 and len(cand): held[cand[np.argsort(-x[cand])][:room]] = True
        Wv[i] = held / N_
    return pd.DataFrame(Wv, index=IDX, columns=P.assets)

zero = pd.DataFrame(0.0, index=IDX, columns=P.assets)
bliq = d7(BDV) > 20e6
spread7 = (HF - BF).rolling(42, min_periods=42).sum() * (365 / 7)
setups = {
  "spot_hedge_liquid_spot": (tr7.where(hl_liq & (d7(SDV) > 5e6) & SC.notna() & HF.notna()), SC.pct_change(fill_method=None), zero, 14.5),
  "perp_hedge_all_binance_perps": (tr7.where(hl_liq & bliq & BF.notna() & HF.notna()), BC.pct_change(fill_method=None), BF, 9.5),
  "perp_hedge_on_spread": (spread7.where(hl_liq & bliq & BF.notna() & HF.notna()), BC.pct_change(fill_method=None), BF, 9.5),
  "perp_hedge_no_spot_coins_only": (tr7.where(hl_liq & bliq & BF.notna() & HF.notna() & ~(SC.notna() & (d7(SDV) > 5e6))), BC.pct_change(fill_method=None), BF, 9.5),
}
for k, (sig, hr, hf, c) in setups.items():
    W = sticky(sig)
    res[k] = run(W, hr, hf, c); res[k + "_2xcost"] = run(W, hr, hf, 2 * c)
# 3) unhedgeable: what the funding is worth vs the coin's own residual move (short HL perp, hedged with BTC beta only)
sig = tr7.where(hl_liq & BC.isna() & HF.notna()); W = sticky(sig)
btc = HC[P.factor].pct_change(fill_method=None)
res["no_hedge_venue_btc_beta_hedge"] = run(W, pd.DataFrame({a: btc for a in P.assets}, index=IDX), zero, 9.0)
json.dump(res, open("out/carry/results_hl2.json", "w"), indent=1)
print(json.dumps(res["high_funding_by_hedgeability"], indent=1)); print(res["top_unlisted_high_funding_coins"])
for k, v in res.items():
    if isinstance(v, dict) and "net_pct_yr" in v: print(k, {kk: v[kk] for kk in v if kk != "by_quarter_net"})
