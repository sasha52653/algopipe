"""The news_general paper book replayed on one month at Hyperliquid prices: positions, trades and the posts behind them.
Signals: general_month.py's scores by the net trained to 24 November 2026 (signals.json). Prices, funding, volume: Hyperliquid's public API.
Rules as market.py's Book: position = 0.12 x mean clipped score of the coin's posts of the last 24 hours x min(1% / 4-hour volatility, 2); hedge spread over the 20 most traded coins.
Fills about 5 minutes after the close; fee 4.5 bps, each coin's half spread (median of 24-30 December from the live recorder), hourly funding."""
import json, os, sys, time
import numpy as np, pandas as pd
from fetch_hl import candles, funding, ms, asset
SIG = json.load(open("signals.json")); HS = json.load(open("half_spread.json")); C4 = json.load(open("c4h.json")); H4 = 240; FEE = 4.5e-4; T0, TE = ms("2026-11-30 04:00") // 60000, ms("2026-12-30 04:00") // 60000; G = np.arange(T0, TE + 1, H4)
cl = pd.DataFrame({c: {t // 60000 + H4: p for t, _, p, _ in v["c"]} for c, v in C4.items()}).sort_index(); vo = pd.DataFrame({c: {t // 60000 + H4: q * p for t, _, p, q in v["c"]} for c, v in C4.items()}).sort_index(); cl = cl[cl.index <= TE]; r4 = cl.pct_change(fill_method=None); vol = r4.rolling(180, min_periods=36).std(); dv = vo.rolling(6, min_periods=6).sum()
posts = [dict(p, z=float(np.clip(p["score"], -3, 3))) for p in SIG["posts"]]; on = [p for p in posts if p["coin"] in cl and np.isfinite(cl[p["coin"]].get(p["T"], np.nan)) and np.isfinite(vol[p["coin"]].get(p["T"], np.nan))]; off = [p for p in posts if p not in on]; coins = sorted({p["coin"] for p in on}); print("signals", len(posts), "on Hyperliquid", len(on), "coins", len(coins), "| not tradable:", sorted({p["coin"] for p in off}))
W = pd.DataFrame(0.0, index=G, columns=coins); live = {}
for T in G[:-1]:
    for c in coins:
        z = [p for p in on if p["coin"] == c and p["T"] <= T < p["T"] + 1440]
        if z: W.loc[T, c] = .12 * np.mean([p["z"] for p in z]) * min(.01 / vol[c][T], 2); live[T, c] = z
HG = {T: [c for c in dv.loc[T].where(cl.loc[T].notna()).sort_values(ascending=False).index[:20]] for T in G}; members = sorted({c for v in HG.values() for c in v})
f = "m15.json"; M = json.load(open(f)) if os.path.exists(f) else {}
for c in coins:
    if c not in M: M[c] = [(x["t"] // 60000, *(float(x[k]) for k in "ohlc")) for x in candles(C4[c]["name"], "15m", ms("2026-11-29"), ms("2026-12-30 05:00"))]; time.sleep(1.5)
json.dump(M, open(f, "w")); f = "fund.json"; FU = json.load(open(f)) if os.path.exists(f) else {}
for c in sorted(set(coins) | set(members)):
    if c not in FU: FU[c] = funding(C4[c]["name"], ms("2026-11-30 03:00"), ms("2026-12-30 05:00")); time.sleep(1.5)
json.dump(FU, open(f, "w")); m15 = {c: pd.DataFrame(v, columns=["t", "o", "h", "l", "c"]).set_index("t") for c, v in M.items()}
fd = {c: (np.array([t / 60000 for t, _ in v]), np.array([q for _, q in v])) for c, v in FU.items()}; fsum = lambda c, a, b: float(fd[c][1][(fd[c][0] > a + 1) & (fd[c][0] <= b + 1)].sum()) if c in fd and len(fd[c][0]) else 0.0
hs = lambda c: HS.get(c, .0025); fill = lambda c, T: (lambda x: x.o + (x.c - x.o) / 3)(m15[c].loc[T]) if T in m15[c].index else cl[c][T]
rows, hd, bycoin = [], {}, {c: [] for c in coins}
for i, T in enumerate(G):
    row = dict(T=int(T), news=0.0, hedge=0.0, funding=0.0, cost=0.0); P = G[i - 1] if i else None; ret = {}
    if i:
        for c in coins:
            w = W.loc[P, c]
            if w: ret[c] = r = cl[c][T] / cl[c][P] - 1; fu = -w * fsum(c, P, T); row["news"] += w * r; row["funding"] += fu; bycoin[c].append((int(T), w * r, fu, 0.0))
        for c, w in hd.items(): ret[c] = r = np.nan_to_num(cl[c].get(T, np.nan) / cl[c][P] - 1); row["hedge"] += w * r; row["funding"] += -w * fsum(c, P, T)
    net = W.loc[T].sum(); new = {c: -net / 20 for c in HG[T]} if abs(net) > 1e-12 else {}
    for c in coins:
        o = W.loc[P, c] * (1 + ret.get(c, 0)) if i else 0.0; d = W.loc[T, c] - o
        if abs(d) > 1e-9: k = abs(d) * (FEE + hs(c)) + d * (fill(c, T) / cl[c][T] - 1); row["cost"] -= k; bycoin[c].append((int(T), 0.0, 0.0, -k))
    for c in set(hd) | set(new): d = new.get(c, 0) - hd.get(c, 0) * (1 + ret.get(c, 0)); row["cost"] -= abs(d) * (FEE + hs(c))
    hd = new; row["net"] = row["news"] + row["hedge"] + row["funding"] + row["cost"]; row["size"] = float(W.loc[T].abs().sum()); rows.append(row)
L = pd.DataFrame(rows); trades = []
for c in coins:
    w = W[c].to_numpy(); s = np.sign(w); i = 0
    while i < len(G):
        if s[i] == 0: i += 1; continue
        j = i
        while j + 1 < len(G) and s[j + 1] == s[i]: j += 1
        a, b = int(G[i]), int(G[j + 1]); p0, p1 = fill(c, a), fill(c, b); used = {(p["source"], p["id"]): p for T in G[i:j + 1] for p in live[T, c]}; pl = [x for x in bycoin[c] if a < x[0] < b]; end = [x for x in bycoin[c] if x[0] == b and x[1:3] != (0.0, 0.0)] + ([x for x in bycoin[c] if x[0] == b and x[3]] if s[j + 1 if j + 1 < len(G) else j] == 0 else []); st = [x for x in bycoin[c] if x[0] == a and x[3]]
        q = np.array([x[1:] for x in pl + end + st]).sum(0); hz = [np.mean([r4[k].get(T, 0) for k in HG[P]]) for P, T in zip(G[i:j + 1], G[i + 1:j + 2])]
        trades.append(dict(id=0, coin=c, side="long" if s[i] > 0 else "short", open=a, close=b, hours=(b - a) // 60, entry=float(f"{p0:.6g}"), exit=float(f"{p1:.6g}"), move=round(float(s[i] * (p1 / p0 - 1) * 100), 2), market=round(float((np.prod(1 + np.array(hz)) - 1) * 100), 2), size=round(float(np.abs(w[i:j + 1]).max() * 100), 2), result=round(float(q.sum() * 100), 4), price=round(float(q[0] * 100), 4), funding=round(float(q[1] * 100), 4), cost=round(float(q[2] * 100), 4), posts=[{k: p[k] for k in ("source", "id", "ms", "T", "score", "title", "text", "url")} for p in sorted(used.values(), key=lambda p: p["ms"])])); i = j + 1
trades.sort(key=lambda t: (t["open"], t["coin"])); [t.update(id=k + 1) for k, t in enumerate(trades)]
day = pd.Series(L.net.to_numpy(), index=pd.to_datetime((L["T"] - 1) * 60, unit="s").dt.date).groupby(level=0).sum() if False else L.assign(d=pd.to_datetime((L["T"] - 1) * 60, unit="s").dt.strftime("%Y-%m-%d")).groupby("d").net.sum(); eq = L.net.cumsum(); R = pd.Series([t["result"] for t in trades])
S = dict(net=round(L.net.sum() * 100, 2), news=round(L.news.sum() * 100, 2), hedge=round(L.hedge.sum() * 100, 2), funding=round(L.funding.sum() * 100, 2), cost=round(L.cost.sum() * 100, 2), fall=round(float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max() * 100), 2), sharpe=round(float(day.mean() / day.std() * 365 ** .5), 2), trades=len(trades), wins=int((R > 0).sum()), scored=SIG["scored"], signals=len(posts), tradable=len(on), size=round(L["size"].mean() * 100, 1), worst_day=round(day.min() * 100, 2), best_day=round(day.max() * 100, 2)); print(S); print("coin sums against the book, gap", round(R.sum() - sum(sum(x[1:]) for v in bycoin.values() for x in v) * 100, 6))
D = pd.DataFrame(trades); print(D.groupby("side").result.agg(["count", "sum", "mean"]).round(3)); print(D.groupby("coin").result.agg(["count", "sum"]).sort_values("sum").round(3).pipe(lambda x: pd.concat([x.head(6), x.tail(8)]))); print(D.sort_values("result")[["coin", "side", "open", "hours", "move", "size", "result"]].pipe(lambda x: pd.concat([x.head(6), x.tail(8)])).to_string())
json.dump(dict(summary=S, trades=trades, ledger=rows, cut=SIG["cut"], off=[{k: p[k] for k in ("coin", "T", "score", "source")} for p in off], live=SIG["live"]), open("result.json", "w")); print("DONE")
