"""Test 3: HL order-book snapshot -> real trading costs and capacity for the top-5 book and the listing short. -> out/results_hlbook.json"""
import json, time, urllib.request
import numpy as np, pandas as pd
import study as S, neutral as N, blong as L, strat4 as T
def post(d):
    for k in range(4):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(d).encode(), headers={"Content-Type": "application/json"}), timeout=30).read())
        except Exception: time.sleep(1 + k)
P = N.extend(S.Panel("native", "4h")); z = np.load("out/predL_C_pooled.npz", allow_pickle=False)
model = L.to_wide(P, z["t"], z["sym"], z["pred"]); top5 = N.book_top5(P, N.bucket_demean(P, model))
last = P.idx >= P.idx[-1] - pd.Timedelta(days=90)
freq = pd.Series((np.abs(top5[last]) > 0).sum(axis=0), index=P.assets); freq = freq[freq > 0]
f = P.close.notna().idxmax(); first = {a: (None if f[a] == P.idx[0] else f[a]) for a in P.assets}
Wl, _, _ = T.listing_book(P, first, 1, 30, "btc", 0.40, 1e6)
lfreq = pd.Series((Wl[last] < 0).sum(axis=0), index=P.assets); lfreq = lfreq[lfreq > 0]
meta, ctx = post({"type": "metaAndAssetCtxs"}); info = {u["name"]: dict(maxLev=u["maxLeverage"], **c) for u, c in zip(meta["universe"], ctx)}
capped = post({"type": "perpsAtOpenInterestCap"}) or []
SIZES = [1e3, 5e3, 1e4, 2.5e4, 5e4, 1e5, 2.5e5]
def walk(levels, usd):
    got, cost = 0.0, 0.0
    for lv in levels:
        px, sz = float(lv["px"]), float(lv["sz"]); take = min(sz * px, usd - got)
        cost += take * px if False else take; got += take
        if got >= usd - 1e-9: return True
    return False
def slip(levels, mid, usd, side):
    got = 0.0; acc = 0.0
    for lv in levels:
        px, sz = float(lv["px"]), float(lv["sz"]); take = min(sz * px, usd - got)
        acc += take * (abs(px / mid - 1)); got += take
        if got >= usd - 1e-9: return acc / usd * 1e4
    return None                                             # not fillable within the levels returned
coins = sorted(set(freq.index) | set(lfreq.index) | {"BTC", "ETH", "SOL", "HYPE"})
book = {}
for c in coins:
    best = None
    for nsf in (None, 4, 3):
        q = {"type": "l2Book", "coin": c} | ({"nSigFigs": nsf} if nsf else {})
        b = post(q); time.sleep(0.15)
        if not b or not b.get("levels") or not b["levels"][0] or not b["levels"][1]: break
        bids, asks = b["levels"]; mid = (float(bids[0]["px"]) + float(asks[0]["px"])) / 2
        row = {"half_spread_bp": round((float(asks[0]["px"]) - float(bids[0]["px"])) / 2 / mid * 1e4, 2)} if best is None else best
        for s in SIZES:
            k = f"{int(s)}"
            if row.get(k) is None:
                a, bb = slip(asks, mid, s, 1), slip(bids, mid, s, -1)
                row[k] = round((a + bb) / 2, 2) if a is not None and bb is not None else None
        best = row
        if all(best.get(f"{int(s)}") is not None for s in SIZES): break
    if best:
        i = info.get(c, {}); best.update(maxLev=i.get("maxLev"), day_ntl_vlm_m=round(float(i.get("dayNtlVlm", 0)) / 1e6, 2), oi_usd_m=round(float(i.get("openInterest", 0)) * float(i.get("markPx", 0)) / 1e6, 2))
        book[c] = best
FEE = 4.5
def cost_at(c, usd):
    r = book.get(c); 
    if not r: return None
    xs = [s for s in SIZES if r.get(f"{int(s)}") is not None]
    if not xs: return None
    if usd <= xs[0]: v = r[f"{int(xs[0])}"]
    elif usd > xs[-1]: return None
    else: v = float(np.interp(usd, xs, [r[f"{int(s)}"] for s in xs]))
    return v + FEE
def book_cost(fr, order_frac, A):
    w, tot, miss = 0.0, 0.0, 0.0
    for c, n in fr.items():
        v = cost_at(c, A * order_frac(c))
        if v is None: miss += n; continue
        tot += v * n; w += n
    return (tot / w if w else None), miss / fr.sum()
res = {"snapshot_utc": pd.Timestamp.utcnow().isoformat(), "note": "single snapshot on a Saturday (weekend liquidity is thinner)", "coins_at_oi_cap_now": capped,
       "top5_coins_90d": len(freq), "listing_coins_90d": len(lfreq), "book": book, "capacity": {}}
nl = max(float((Wl[last] < 0).sum(axis=1)[(Wl[last] < 0).sum(axis=1) > 0].mean()), 1.0)
for A in (1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6, 1e7):
    c5, m5 = book_cost(freq, lambda c: 0.1 / L.H, A)                 # one sub-book's entry per coin per bar
    cl, ml = book_cost(lfreq, lambda c: 0.5 / nl, A)                   # listing basket: full position per name
    res["capacity"][f"{int(A)}"] = {"top5_cost_per_side_bp": round(c5, 2) if c5 else None, "top5_share_unfillable": round(m5, 3),
                                    "listing_cost_per_side_bp": round(cl, 2) if cl else None, "listing_share_unfillable": round(ml, 3)}
    print(int(A), res["capacity"][f"{int(A)}"], flush=True)
hs = pd.Series({c: v["half_spread_bp"] for c, v in book.items()})
res["top5_half_spread_bp_weighted"] = round(float((hs.reindex(freq.index) * freq).sum() / freq[hs.reindex(freq.index).notna()].sum()), 2)
json.dump(res, open("out/results_hlbook.json", "w"), indent=1); print("coins", len(book), "capped", capped, "top5 weighted half-spread", res["top5_half_spread_bp_weighted"])
