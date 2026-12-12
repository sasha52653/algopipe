"""Spot-market tables for the council, keyed by ASSET so that every panel (Hyperliquid or Binance) reads the same series
and a claim written on them can be replicated on the other exchange unchanged.

From the store's Binance spot and perp 4h bars and the fetched Upbit (KRW, 4h) and Coinbase (USD, daily) candles:

ext:spot      snapshot, 4h    basis    Binance perp close / Binance spot close - 1 (same coin)
                              kr_prem  the coin's price on Upbit over its Binance spot price, relative to the same ratio
                                       for BTC (so it is the coin's own Korean premium, net of the won's general premium)
ext:spotflow  interval, 4h    sp_qv    dollars traded on Binance spot          sp_tb  of which taker buys
                              pf_qv    dollars traded on the Binance perp      pf_tb  of which taker buys
                              kr_qv    dollars traded on Upbit (won converted at the BTC-implied rate)
ext:cb        snapshot, 1d    cb_prem  the coin's Coinbase price over Binance spot, relative to BTC's
                              cb_btc   Coinbase BTC-USD over Binance BTCUSDT - 1 (one market-wide number: US demand)
ext:cbflow    interval, 1d    cb_qv    dollars traded on Coinbase

A bar's values are known at its close. Units: a coin whose perp trades in thousands (1000PEPE) is matched to its spot
price by the nearest power of ten; a coin whose prices still disagree by more than 30% (another token with the same
ticker) is dropped from that source.
Usage: build.py STORE SPOT_DIR [check]"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from bt.data.store import Store

H4 = 4 * 3600 * 10**9; DAY = 6 * H4
TABLES = {"spot": ("snapshot", 5.0, ["basis", "kr_prem"], "Spot markets against the perp: the Binance perp's premium over Binance spot (basis) and the coin's own price premium on Upbit, Korea's retail exchange (kr_prem)"),
          "spotflow": ("interval", None, ["sp_qv", "sp_tb", "pf_qv", "pf_tb", "kr_qv"], "Dollars traded per 4h: Binance spot (sp_qv, taker buys sp_tb), Binance perp (pf_qv, taker buys pf_tb), Upbit (kr_qv)"),
          "cb": ("snapshot", 30.0, ["cb_prem", "cb_btc"], "Coinbase daily: the coin's own price premium on Coinbase relative to BTC's (cb_prem) and the market-wide Coinbase BTC premium over Binance (cb_btc)"),
          "cbflow": ("interval", None, ["cb_qv"], "Dollars traded on Coinbase per day")}


def bars(root, sub):
    fs = sorted(glob.glob(os.path.join(root, "raw", "binance_archive", sub, "4h", "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["time", "instrument", "close", "volume", "quote_volume", "taker_buy_volume"]) for f in fs], ignore_index=True)
    d = d.drop_duplicates(["time", "instrument"], keep="last")
    d["sym"] = d["instrument"].str.split(":").str[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        d["tb"] = np.where(d["volume"] > 0, d["taker_buy_volume"] / d["volume"] * d["quote_volume"], 0.0)
    return d[["time", "sym", "close", "quote_volume", "tb"]]


def ns(t: pd.Series) -> np.ndarray:
    return pd.to_datetime(t, utc=True).dt.tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy()


def unit(ratio: pd.Series):
    """The power of ten that brings a price ratio to about one, or None when it does not (another token)."""
    r = ratio[np.isfinite(ratio) & (ratio > 0)]
    if len(r) < 30:
        return None
    k = 10.0 ** np.round(np.log10(r.median()))
    return k if abs(r.median() / k - 1) < 0.3 else None


def long(df, key, fields):
    out = [pd.DataFrame({"time": df["time"].to_numpy(np.int64), "instrument": df[key].to_numpy(object), "field": f, "value": df[f].to_numpy(float), "avail_time": df["time"].to_numpy(np.int64)}) for f in fields]
    o = pd.concat(out, ignore_index=True)
    return o[np.isfinite(o["value"])]


def main(root, spot_dir, check=None):
    st = Store(root); sym = pd.read_csv(os.path.join(st.root, "meta", "symbols.csv"))
    a_of = {i.split(":")[2]: a for a, i in zip(sym["asset"], sym["instrument"]) if i.startswith("binance:perp:")}
    pf = bars(st.root, "bars").rename(columns={"close": "pf_c", "quote_volume": "pf_qv", "tb": "pf_tb"})
    sp = bars(st.root, "spot").rename(columns={"close": "sp_c", "quote_volume": "sp_qv", "tb": "sp_tb"})
    a_sp = {re.sub(r"^10+", "", k): a for k, a in a_of.items()}               # the spot pair of 1000PEPEUSDT is PEPEUSDT
    pf["asset"] = pf["sym"].map(a_of); sp["asset"] = sp["sym"].map(lambda x: a_sp.get(x, a_of.get(x)))
    one = lambda d: d[d["asset"].notna()].drop(columns="sym").drop_duplicates(["time", "asset"], keep="last")
    m = one(pf).merge(one(sp), on=["time", "asset"], how="outer").sort_values(["asset", "time"])
    ks = {a: unit(g["pf_c"] / g["sp_c"]) for a, g in m.groupby("asset")}
    m["k"] = m["asset"].map(ks).astype(float)                                 # spot price in the perp's units = sp_c * k
    m["sp_u"] = m["sp_c"] * m["k"]; m["basis"] = m["pf_c"] / m["sp_u"] - 1
    m.loc[m["basis"].abs() > 0.5, "basis"] = np.nan
    btc = m[m["asset"] == "BTC"].set_index("time")["sp_c"]
    # Upbit: won per coin; the won's rate is implied by BTC (won per BTC on Upbit / dollars per BTC on Binance)
    kr = []
    for f in sorted(glob.glob(os.path.join(spot_dir, "upbit", "KRW-*.parquet"))):
        a = os.path.basename(f)[4:-8]; d = pd.read_parquet(f)
        if len(d):
            kr.append(pd.DataFrame({"time": ns(d["open_time"]) + H4, "asset": a, "kr_c": d["close"].to_numpy(float), "kr_v": d["value_krw"].to_numpy(float)}))
    kr = pd.concat(kr, ignore_index=True) if kr else pd.DataFrame(columns=["time", "asset", "kr_c", "kr_v"])
    if kr["time"].dtype != np.int64 or (len(kr) and kr["time"].iloc[0] < 10**17):       # datetime64 in another unit
        raise ValueError("Upbit times are not nanoseconds")
    fx = (kr[kr["asset"] == "BTC"].set_index("time")["kr_c"] / btc).dropna().rename("fx")          # won per dollar, with Korea's premium in it
    kr = kr.merge(fx, left_on="time", right_index=True, how="inner"); kr["kr_usd"] = kr["kr_c"] / kr["fx"]; kr["kr_qv"] = kr["kr_v"] / kr["fx"]
    m = m.merge(kr[["time", "asset", "kr_usd", "kr_qv"]], on=["time", "asset"], how="left")
    k2 = {a: unit(g["kr_usd"] / g["sp_c"]) for a, g in m[m["kr_usd"].notna()].groupby("asset")}
    ok = m["asset"].map(lambda a: k2.get(a) is not None)
    m["kr_prem"] = np.where(ok, m["kr_usd"] / (m["sp_c"] * m["asset"].map(k2).astype(float)) - 1, np.nan)
    m.loc[~ok, "kr_qv"] = np.nan; m.loc[m["kr_prem"].abs() > 0.5, "kr_prem"] = np.nan
    # Coinbase: daily; Binance spot's close at the same day end
    cb = []
    for f in sorted(glob.glob(os.path.join(spot_dir, "coinbase", "*-USD.parquet"))):
        a = os.path.basename(f)[:-12]; d = pd.read_parquet(f)
        if len(d):
            cb.append(pd.DataFrame({"time": ns(d["open_time"]) + DAY, "asset": a, "cb_c": d["close"].to_numpy(float), "cb_qv": (d["close"] * d["volume"]).to_numpy(float)}))
    cb = pd.concat(cb, ignore_index=True) if cb else pd.DataFrame(columns=["time", "asset", "cb_c", "cb_qv"])
    if len(cb) and cb["time"].iloc[0] < 10**17:
        raise ValueError("Coinbase times are not nanoseconds")
    cb = cb.merge(m[["time", "asset", "sp_c"]], on=["time", "asset"], how="inner")
    cbb = cb[cb["asset"] == "BTC"].set_index("time"); cb_btc = (cbb["cb_c"] / cbb["sp_c"] - 1).rename("cb_btc")
    k3 = {a: unit(g["cb_c"] / g["sp_c"]) for a, g in cb.groupby("asset")}
    cb = cb[cb["asset"].map(lambda a: k3.get(a) is not None)].merge(cb_btc, left_on="time", right_index=True, how="inner")
    cb["cb_prem"] = (cb["cb_c"] / (cb["sp_c"] * cb["asset"].map(k3).astype(float))) / (1 + cb["cb_btc"]) - 1
    cb.loc[cb["cb_prem"].abs() > 0.5, "cb_prem"] = np.nan
    rep = {"assets": int(m["asset"].nunique()), "with_spot": int(sum(v is not None for v in ks.values())), "upbit": int(sum(v is not None for v in k2.values())),
           "upbit_dropped": sorted(a for a, v in k2.items() if v is None), "coinbase": int(cb["asset"].nunique()), "coinbase_dropped": sorted(a for a, v in k3.items() if v is None),
           "from": str(pd.Timestamp(int(m["time"].min()), tz="UTC"))[:10], "to": str(pd.Timestamp(int(m["time"].max()), tz="UTC"))[:16],
           "basis_bps_median_abs": round(float(m["basis"].abs().median() * 1e4), 1), "kr_prem_pct_q": [round(float(x) * 100, 2) for x in m["kr_prem"].quantile([0.05, 0.5, 0.95])],
           "cb_prem_pct_q": [round(float(x) * 100, 2) for x in cb["cb_prem"].quantile([0.05, 0.5, 0.95])], "cb_btc_bps_q": [round(float(x) * 1e4, 1) for x in cb_btc.quantile([0.05, 0.5, 0.95])],
           "spot_share_median": round(float((m["sp_qv"] / (m["sp_qv"] + m["pf_qv"])).median()), 3), "kr_share_median": round(float((m["kr_qv"] / (m["kr_qv"] + m["sp_qv"])).median()), 3)}
    print(json.dumps(rep, indent=1), flush=True)
    if check:
        return
    data = {"spot": long(m, "asset", ["basis", "kr_prem"]), "spotflow": long(m, "asset", ["sp_qv", "sp_tb", "pf_qv", "pf_tb", "kr_qv"]),
            "cb": long(cb, "asset", ["cb_prem", "cb_btc"]), "cbflow": long(cb, "asset", ["cb_qv"])}
    os.makedirs(os.path.join(st.root, "meta"), exist_ok=True)
    for name, (kind, age, fields, desc) in TABLES.items():
        meta = {"description": desc, "kind": kind, "key": "asset", "venue": "binance", "fields": fields, "point_in_time": True,
                "license": "public market data: Binance archive, Upbit and Coinbase public APIs", "draft": "built-in (research/spot/build.py)"}
        if age:
            meta["max_age_hours"] = age
        json.dump(meta, open(os.path.join(st.root, "meta", f"ext_{name}.json"), "w"), indent=1)
        print(name, len(data[name]), "rows,", st.write(f"ext_{name}", "ext", None, data[name])["added"], "added", flush=True)
    json.dump(rep, open(os.path.join(spot_dir, "build.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
