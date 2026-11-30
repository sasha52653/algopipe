"""HYPE and PURR: short HL perp, long HL spot (both on Hyperliquid). -> out/carry/results_hlspot.json"""
import json, time, urllib.request
import numpy as np, pandas as pd
import study as S, neutral as N
def post(d): return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(d).encode(), headers={"Content-Type": "application/json"}), timeout=30).read())
P = S.Panel("native", "4h"); IDX = P.idx; Fh, _ = N.load_funding(P); Fh[0] = np.nan
HF = pd.DataFrame(Fh, index=IDX, columns=P.assets)
res = {}
for coin, spot in (("HYPE", "@107"), ("PURR", "PURR/USDC")):
    c = post({"type": "candleSnapshot", "req": {"coin": spot, "interval": "4h", "startTime": int(IDX[0].timestamp() * 1000), "endTime": int(time.time() * 1000)}})
    s = pd.Series({pd.Timestamp(x["T"] + 1, unit="ms", tz="UTC").floor("4h"): float(x["c"]) for x in c})
    v = pd.Series({pd.Timestamp(x["T"] + 1, unit="ms", tz="UTC").floor("4h"): float(x["v"]) * float(x["c"]) for x in c})
    s, v = s.reindex(IDX), v.reindex(IDX)
    live = s.notna() & P.close[coin].notna() & HF[coin].notna()
    w = live.astype(float); wl = w.shift(1).fillna(0)
    fund = wl * HF[coin].fillna(0); basis = wl * (s.pct_change(fill_method=None) - P.close[coin].pct_change(fill_method=None)).fillna(0)
    cost = w.diff().abs().fillna(0) * (4.5 + 7.0) / 1e4
    net = fund + basis - cost; yrs = live.sum() / 2190; d = net[live].resample("1D").sum(); eq = net.cumsum()
    res[coin] = {"from": str(IDX[live.values.argmax()].date()), "net_pct_yr": round(net.sum() / yrs * 100, 1), "fund_pct_yr": round(fund.sum() / yrs * 100, 1),
                 "basis_pct_yr": round(basis.sum() / yrs * 100, 1), "sharpe": round(d.mean() / d.std() * np.sqrt(365), 2), "maxdd_pct": round((eq.cummax() - eq).max() * 100, 1),
                 "worst_day_pct": round(d.min() * 100, 2), "spot_vol_usd_day_median": round(float(v[live].rolling(6).sum().median()) / 1e6, 1),
                 "perp_vol_usd_day_median": round(float((P.dv[coin][live]).rolling(6).sum().median()) / 1e6, 1),
                 "by_quarter_net": (net.groupby(net.index.to_period("Q").astype(str)).sum() * 100).round(1)[lambda x: x != 0].to_dict()}
    print(coin, res[coin])
json.dump(res, open("out/carry/results_hlspot.json", "w"), indent=1)
