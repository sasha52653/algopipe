"""Test 7: the frozen listing-short rule on OKX USDT perps (crypto only). -> out/results_valid_okx.json"""
import glob, json, os
import numpy as np, pandas as pd
import neutral as N, bpanel as B, strat4 as T
ins = {i["instId"]: int(i["listTime"]) for i in json.load(open("data/okx/instruments.json"))}
idx = pd.date_range("2021-04-01", "2026-11-28", freq="4h", tz="UTC")
cols = {k: {} for k in ("close", "high", "low", "volume")}
for p in glob.glob("data/okx/*-USDT-SWAP.json"):
    s = os.path.basename(p)[:-5]; r = json.load(open(p))
    if len(r) < 10: continue
    a = np.array(r); t = pd.to_datetime(a[:, 0].astype(np.int64) + 4 * 3600 * 1000, unit="ms", utc=True)      # bar close
    df = pd.DataFrame(a[:, 1:], index=t, columns=["o", "h", "l", "c", "vol", "volccy", "volq"])
    df = df[~df.index.duplicated()].reindex(idx)
    cols["close"][s], cols["high"][s], cols["low"][s] = df["c"], df["h"], df["l"]; cols["volume"][s] = df["volq"] / df["c"]
W = {k: pd.DataFrame(v) for k, v in cols.items()}
W["taker_buy_volume"] = W["volume"] * 0 + 0.0; W["count"] = W["volume"] * 0 + 0.0
first = {s: (pd.Timestamp(ins[s], unit="ms", tz="UTC") if s in ins and ins[s] >= idx[0].value // 10**6 + 86400000 else None) for s in W["close"].columns}
res = {"coins_with_data": int(W["close"].shape[1]), "listings_by_year": pd.Series([v.year for v in first.values() if v is not None]).value_counts().sort_index().to_dict(),
       "limits": "live instruments only (delisted missing); funding not included"}
for name, a, z in (("2021_06_2024_08", "2021-06-01", "2024-08-01"), ("2024_08_2026_11", "2024-08-01", "2026-11-28")):
    P = N.extend(B.BPanel(W, pd.Timestamp(a, tz="UTC") - pd.Timedelta(days=45), pd.Timestamp(z, tz="UTC"), factor="BTC-USDT-SWAP"))
    a0 = int(P.idx.get_indexer([pd.Timestamp(a, tz="UTC")], method="bfill")[0]); a1 = len(P.idx)
    Fd = np.zeros((len(P.idx), len(P.assets)))
    Wl, nmean, share = T.listing_book(P, first, 1, 30, "btc", 0.40, 5e6)
    o, nf, st = T.run(P, Wl, 1, a0, a1, Fd); o["avg_names"] = round(nmean, 1); o["share_bars_active"] = round(share, 2)
    q = pd.Series(nf, index=P.idx[st:st + len(nf)]); o["by_year_net_pct"] = (q.groupby(q.index.year).sum() * 100).round(1).to_dict()
    res[name] = o; print(name, json.dumps(o), flush=True)
w = res["2024_08_2026_11"]; res["pass"] = bool(w["net"] > 0 and w["sharpe"] >= 1)
json.dump(res, open("out/results_valid_okx.json", "w"), indent=1); print("PASS", res["pass"])
