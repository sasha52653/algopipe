"""Compare a store's snapshot with data downloaded now from the exchanges. Imports nothing from bt.

  python3 scripts/crosscheck_data.py binance --store S --snapshot ID --out DIR [--limit N]
  python3 scripts/crosscheck_data.py hyperliquid --store S --snapshot ID --out DIR [--funding-sample 25]
  python3 scripts/crosscheck_data.py stores --store A --snapshot IDA --other B --other-snapshot IDB --out DIR   (Hyperliquid, two fetches)

Per instrument: bars compared, closes / highs / lows that differ, bars only in the store or only at the exchange,
funding settlements compared / differing / missing, first bar against the exchange's listing date. Progress is saved
per instrument in DIR, so an interrupted run continues."""
import argparse, glob, json, os, sys, time, urllib.request, urllib.error
import numpy as np, pandas as pd

BAR = 4 * 3600 * 10**9; MIN = 60 * 10**9


def http(url, body=None, pause=0.0):
    err = None
    for k in range(6):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (data cross-check)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read())
            if pause:
                time.sleep(pause)
            return out
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return {"error": 400, "body": e.read().decode()[:200]}
            err = e; time.sleep(20 + 20 * k if e.code in (418, 429) else 2 + 3 * k)
        except Exception as e:                                                   # noqa: BLE001
            err = e; time.sleep(2 + 3 * k)
    raise RuntimeError(f"{url}: {err}")


def read(store, snapshot, source, table, sub, cols):
    files = sorted(glob.glob(os.path.join(store, "snapshots", snapshot, "raw", source, table, sub, "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return d.drop_duplicates(["time", "instrument"], keep="last")


def read_binance(store, snapshot, table, sub, cols):
    """The rows a panel sees: binance_repair, then binance_archive, then binance_api (an earlier source wins), with
    the snapshot's relisted symbols split into <symbol>@<date> for their earlier listings."""
    parts = [read(store, snapshot, src, table, sub, cols) for src in ("binance_repair", "binance_archive", "binance_api")
             if glob.glob(os.path.join(store, "snapshots", snapshot, "raw", src, table, sub, "*.parquet"))]
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "instrument"], keep="first")
    rp = os.path.join(store, "snapshots", snapshot, "meta", "relistings.csv")
    if os.path.exists(rp):
        orig = d["instrument"].copy()
        for r in pd.read_csv(rp).sort_values("until", ascending=False).itertuples():
            d.loc[(orig == r.instrument) & (d["time"] < pd.Timestamp(r.until, tz="UTC").value), "instrument"] = r.old_id
    return d


def compare_bars(mine, fresh):
    """mine, fresh: DataFrames indexed by time with close/high/low."""
    both = mine.index.intersection(fresh.index); r = {"bars_store": len(mine), "bars_exchange": len(fresh), "bars_compared": len(both),
                                                        "only_in_store": int(len(mine.index.difference(fresh.index))), "only_at_exchange": int(len(fresh.index.difference(mine.index)))}
    for c in ("close", "high", "low"):
        a, b = mine.loc[both, c].to_numpy(), fresh.loc[both, c].to_numpy()
        rel = np.abs(a / b - 1); r[f"{c}_differing"] = int((rel > 1e-9).sum()); r[f"{c}_max_rel_diff"] = float(np.nanmax(rel)) if len(rel) else 0.0
    return r


def compare_funding(mine, fresh):
    """Series of rates indexed by settlement time rounded to the minute."""
    both = mine.index.intersection(fresh.index); d = (mine[both] - fresh[both]).abs()
    miss = fresh.index.difference(mine.index)
    return {"funding_store": len(mine), "funding_exchange": len(fresh), "funding_compared": len(both), "funding_differing": int((d > 1e-12).sum()),
            "funding_missing_in_store": int(len(miss)), "funding_only_in_store": int(len(mine.index.difference(fresh.index))),
            "funding_missing_months": sorted(set(pd.to_datetime(miss).strftime("%Y-%m"))) if len(miss) else []}


def done_set(path):
    return {json.loads(l)["instrument"] for l in open(path)} if os.path.exists(path) else set()


def binance(a):
    out = os.path.join(a.out, "binance.jsonl"); done = done_set(out)
    bars = read_binance(a.store, a.snapshot, "bars", "4h", ["time", "instrument", "high", "low", "close"])
    fund = read_binance(a.store, a.snapshot, "funding", "-", ["time", "instrument", "rate"])
    info = {s["symbol"]: s for s in http("https://fapi.binance.com/fapi/v1/exchangeInfo")["symbols"]}
    t_end = int(bars["time"].max()); ins_all = sorted(bars["instrument"].unique())
    listed_now = {"binance:perp:" + k for k, v in info.items() if v["contractType"] == "PERPETUAL" and v["quoteAsset"] == "USDT" and v["onboardDate"] * 10**6 <= t_end}
    json.dump({"instruments_in_store": len(ins_all), "listed_at_exchange_before_snapshot_end": len(listed_now), "listed_but_not_in_store": sorted(listed_now - set(ins_all)),
               "in_store_not_listed_now": len(set(ins_all) - listed_now)}, open(os.path.join(a.out, "binance_universe.json"), "w"))
    gb = dict(tuple(bars.groupby("instrument"))); gf = dict(tuple(fund.groupby("instrument")))
    only = set(a.instruments.split(",")) if a.instruments else None
    todo = [i for i in ins_all if i not in done and (only is None or i in only or i.split("@")[0] in only)][: a.limit or None]
    for n, ins in enumerate(todo):
        sym = ins.split(":")[-1]; mine = gb[ins].set_index("time").sort_index(); t0 = int(mine.index.min())
        if "@" in sym:                                               # an earlier listing: the exchange serves only the current one
            open(out, "a").write(json.dumps({"instrument": ins, "status": "earlier listing", "bars_store": len(mine), "only_in_store": len(mine),
                                             "first_bar": str(pd.Timestamp(t0))[:16], "last_bar": str(pd.Timestamp(int(mine.index.max())))[:16]}) + "\n")
            continue
        row = {"instrument": ins, "status": info.get(sym, {}).get("status", "not listed")}
        rows, s = [], (t0 - BAR) // 10**6
        while s <= t_end // 10**6:
            k = http(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=4h&limit=1500&startTime={s}", pause=0.28)
            if isinstance(k, dict) or not k:
                row["note"] = "exchange returns no bars for this symbol" if isinstance(k, dict) else row.get("note"); break
            rows += [(int(x[0]) * 10**6 + BAR, float(x[2]), float(x[3]), float(x[4])) for x in k]; s = int(k[-1][0]) + 1
            if len(k) < 1500:
                break
        if rows:
            fresh = pd.DataFrame(rows, columns=["time", "high", "low", "close"]).drop_duplicates("time").set_index("time"); fresh = fresh[fresh.index <= t_end]
            row.update(compare_bars(mine, fresh))
            if sym in info:
                row["first_bar"] = str(pd.Timestamp(t0))[:16]; row["listed_at_exchange"] = str(pd.Timestamp(info[sym]["onboardDate"] * 10**6))[:16]
                row["first_bar_after_listing_days"] = round((t0 - info[sym]["onboardDate"] * 10**6) / 86400e9, 2)
            rows, s = [], (t0 - BAR) // 10**6
            while True:
                k = http(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&limit=1000&startTime={s}", pause=0.62)
                if isinstance(k, dict) or not k:
                    break
                rows += [(int(x["fundingTime"]) * 10**6, float(x["fundingRate"])) for x in k]
                if len(k) < 1000:
                    break
                s = int(k[-1]["fundingTime"]) + 1
            rnd = lambda t: (t + MIN // 2) // MIN * MIN
            fr = pd.DataFrame(rows, columns=["time", "rate"]); fr = fr[(fr["time"] > t0 - BAR) & (fr["time"] <= t_end + MIN)]
            fm = gf.get(ins, pd.DataFrame({"time": [], "rate": []})); fm = fm[(fm["time"] > t0 - BAR) & (fm["time"] <= t_end + MIN)]
            row.update(compare_funding(pd.Series(fm["rate"].to_numpy(), index=rnd(fm["time"].to_numpy().astype("int64"))), pd.Series(fr["rate"].to_numpy(), index=rnd(fr["time"].to_numpy().astype("int64")))))
        open(out, "a").write(json.dumps(row) + "\n")
        if n % 25 == 0:
            print(time.strftime("%H:%M:%S"), f"{n + 1}/{len(todo)} {ins}", flush=True)


def hl_fetch_bars(coin, t0, t1):
    k = http("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h", "startTime": (t0 - BAR) // 10**6, "endTime": t1 // 10**6}}, pause=0.35)
    return pd.DataFrame([(int(x["t"]) * 10**6 + BAR, float(x["h"]), float(x["l"]), float(x["c"])) for x in k], columns=["time", "high", "low", "close"]).drop_duplicates("time").set_index("time")


def hyperliquid(a):
    out = os.path.join(a.out, "hyperliquid.jsonl"); done = done_set(out)
    bars = read(a.store, a.snapshot, "hyperliquid_api", "bars", "4h", ["time", "instrument", "high", "low", "close"]); bars = bars[bars["instrument"].str.startswith("hl:perp:")]
    fund = read(a.store, a.snapshot, "hyperliquid_api", "funding", "-", ["time", "instrument", "rate"])
    meta = http("https://api.hyperliquid.xyz/info", {"type": "meta"})["universe"]; listed = {"hl:perp:" + m["name"]: m for m in meta}
    t_end = int(bars["time"].max()); ins_all = sorted(bars["instrument"].unique())
    live = {k for k, m in listed.items() if not m.get("isDelisted")}
    json.dump({"instruments_in_store": len(ins_all), "at_exchange": len(listed), "delisted_at_exchange": len(listed) - len(live), "delisted_in_store": len([i for i in ins_all if i in listed and listed[i].get("isDelisted")]),
               "at_exchange_not_in_store": sorted(set(listed) - set(ins_all))}, open(os.path.join(a.out, "hyperliquid_universe.json"), "w"))
    gb = dict(tuple(bars.groupby("instrument"))); gf = dict(tuple(fund.groupby("instrument")))
    vol = bars.groupby("instrument").size().sort_values(ascending=False); sample = set(vol.index[: a.funding_sample])
    oldest = time.time() * 1e9 - 4990 * BAR                                          # the API serves about the last 5,000 bars
    for n, ins in enumerate([i for i in ins_all if i not in done]):
        coin = ins.split(":")[-1]; mine = gb[ins].set_index("time").sort_index(); t0 = int(mine.index.min())
        row = {"instrument": ins, "status": "delisted" if listed.get(ins, {}).get("isDelisted") else ("listed" if ins in listed else "not at exchange")}
        try:
            fresh = hl_fetch_bars(coin, t0, t_end); fresh = fresh[fresh.index <= t_end]
            row.update(compare_bars(mine[mine.index >= oldest], fresh[fresh.index >= oldest]) if len(fresh) else {"note": "exchange returns no bars"})
        except Exception as e:                                                       # noqa: BLE001
            row["note"] = f"bars: {e}"[:150]
        if ins in sample:
            rows, s = [], (t0 - BAR) // 10**6
            while s <= t_end // 10**6:
                f = http("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": coin, "startTime": s, "endTime": t_end // 10**6 + 60000}, pause=0.6)
                if not f:
                    break
                rows += [(int(x["time"]) * 10**6, float(x["fundingRate"])) for x in f]
                if len(f) < 500:
                    break
                s = int(f[-1]["time"]) + 1
            rnd = lambda t: (t + MIN // 2) // MIN * MIN
            fr = pd.DataFrame(rows, columns=["time", "rate"]).drop_duplicates("time"); fm = gf.get(ins, pd.DataFrame({"time": [], "rate": []})); fm = fm[(fm["time"] > t0 - BAR) & (fm["time"] <= t_end + MIN)]
            row.update(compare_funding(pd.Series(fm["rate"].to_numpy(), index=rnd(fm["time"].to_numpy().astype("int64"))), pd.Series(fr["rate"].to_numpy(), index=rnd(fr["time"].to_numpy().astype("int64")))))
        open(out, "a").write(json.dumps(row) + "\n")
        if n % 25 == 0:
            print(time.strftime("%H:%M:%S"), f"{n + 1} {ins}", flush=True)


def stores(a):
    """Hyperliquid in two stores filled by separate downloads at different times: every overlapping bar and settlement."""
    res = {}
    for table, sub, cols in (("bars", "4h", ["time", "instrument", "high", "low", "close"]), ("funding", "-", ["time", "instrument", "rate"])):
        x = read(a.store, a.snapshot, "hyperliquid_api", table, sub, cols); y = read(a.other, a.other_snapshot, "hyperliquid_api", table, sub, cols)
        x = x[x["instrument"].str.startswith("hl:perp:")]; y = y[y["instrument"].str.startswith("hl:perp:")]
        if table == "funding":
            for d in (x, y):
                d["time"] = (d["time"] + MIN // 2) // MIN * MIN
        m = x.merge(y, on=["time", "instrument"], suffixes=("_a", "_b"))
        r = {"rows_a": len(x), "rows_b": len(y), "rows_compared": len(m), "instruments_a": int(x["instrument"].nunique()), "instruments_b": int(y["instrument"].nunique()),
             "instruments_only_in_a": sorted(set(x["instrument"]) - set(y["instrument"]))[:40], "instruments_only_in_b_count": len(set(y["instrument"]) - set(x["instrument"]))}
        for c in cols[2:]:
            d = (m[c + "_a"] - m[c + "_b"]).abs() / m[c + "_b"].abs().clip(lower=1e-12) if table == "bars" else (m[c + "_a"] - m[c + "_b"]).abs()
            bad = d > (1e-9 if table == "bars" else 1e-12)
            r[f"{c}_differing"] = int(bad.sum()); r[f"{c}_differing_instruments"] = sorted(m.loc[bad, "instrument"].unique())[:20]
            r[f"{c}_differing_latest"] = str(pd.Timestamp(int(m.loc[bad, "time"].max())))[:16] if bad.any() else None
        lo, hi = max(x["time"].min(), y["time"].min()), min(x["time"].max(), y["time"].max())
        xa = x[(x["time"] >= lo) & (x["time"] <= hi)]; ya = y[(y["time"] >= lo) & (y["time"] <= hi)]; common = set(xa["instrument"]) & set(ya["instrument"])
        ka = set(map(tuple, xa[xa["instrument"].isin(common)][["time", "instrument"]].to_numpy())); kb = set(map(tuple, ya[ya["instrument"].isin(common)][["time", "instrument"]].to_numpy()))
        r["in_overlap_only_in_a"] = len(ka - kb); r["in_overlap_only_in_b"] = len(kb - ka); res[table] = r
    json.dump(res, open(os.path.join(a.out, "stores.json"), "w"), indent=1); print(json.dumps(res))


ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["binance", "hyperliquid", "stores"]); ap.add_argument("--store", required=True); ap.add_argument("--snapshot", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--funding-sample", type=int, default=25)
ap.add_argument("--other"); ap.add_argument("--other-snapshot"); ap.add_argument("--instruments", help="comma-separated: check only these (binance)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
{"binance": binance, "hyperliquid": hyperliquid, "stores": stores}[a.what](a)
