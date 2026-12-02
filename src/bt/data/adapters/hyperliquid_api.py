"""Hyperliquid public API: instruments, bars, funding, asset contexts, order-book snapshots.

Covers the main perps, the builder-deployed perp exchanges (HIP-3: stock, index and commodity perps) and spot pairs.
The API serves only its latest 5,000 bars per interval, so this adapter is meant to run on a schedule and accumulate.
One instrument failing never stops a run: failures are counted and reported, and rows are written every CHUNK instruments.
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from ...util import BAR_NS
from ..store import Store
from .http import post_json, STATS

SOURCE = "hyperliquid_api"
URL = "https://api.hyperliquid.xyz/info"
MAX_BARS = 5000
CHUNK = 100
EMPTY = {"added": 0, "conflicts": 0, "files": 0}


def _id(coin: str) -> str:
    return f"hl:hip3:{coin}" if ":" in coin else f"hl:perp:{coin}"


def _f(x) -> float:
    return float(x) if x is not None else np.nan


def universe(now_ns: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(instruments, asset contexts). instruments carries two extra columns the store drops: coin (API name) and active."""
    rows, ctx = [], []
    dexs = [""] + [d["name"] for d in post_json(URL, {"type": "perpDexs"}) if d]
    for dex in dexs:
        meta, cs = post_json(URL, {"type": "metaAndAssetCtxs", "dex": dex})
        for u, c in zip(meta["universe"], cs):
            dead = bool(u.get("isDelisted", False))
            rows.append({"time": now_ns, "instrument": _id(u["name"]), "venue": "hyperliquid", "kind": "hip3" if dex else "perp", "asset": u["name"].split(":")[-1],
                         "symbol": u["name"], "multiplier": 1.0, "max_leverage": _f(u.get("maxLeverage")), "size_decimals": _f(u.get("szDecimals")),
                         "delisted": dead, "coin": u["name"], "active": not dead})
            imp = c.get("impactPxs") or [None, None]
            ctx.append({"time": now_ns, "instrument": _id(u["name"]), "mark": _f(c.get("markPx")), "oracle": _f(c.get("oraclePx")), "mid": _f(c.get("midPx")),
                        "premium": _f(c.get("premium")), "funding": _f(c.get("funding")), "open_interest": _f(c.get("openInterest")),
                        "day_volume_usd": _f(c.get("dayNtlVlm")), "impact_bid": _f(imp[0]), "impact_ask": _f(imp[1])})
    meta, cs = post_json(URL, {"type": "spotMetaAndAssetCtxs"})
    tok = {t["index"]: t["name"] for t in meta["tokens"]}; by = {c.get("coin"): c for c in cs}
    for u in meta["universe"]:
        c = by.get(u["name"], {}); iid = f"hl:spot:@{u['index']}"          # the pair index is stable; token names are not unique
        base, quote = tok.get(u["tokens"][0], "?"), tok.get(u["tokens"][1], "?")
        vol = _f(c.get("dayNtlVlm"))
        rows.append({"time": now_ns, "instrument": iid, "venue": "hyperliquid", "kind": "spot", "asset": base, "symbol": f"{base}/{quote}", "multiplier": 1.0,
                     "max_leverage": np.nan, "size_decimals": np.nan, "delisted": False, "coin": u["name"], "active": bool(vol > 0)})
        if c:
            ctx.append({"time": now_ns, "instrument": iid, "mark": _f(c.get("markPx")), "mid": _f(c.get("midPx")), "day_volume_usd": vol})
    return pd.DataFrame(rows), pd.DataFrame(ctx)


def bars(coin: str, bar: str, start_ns: int, now_ns: int, instrument: str | None = None) -> pd.DataFrame:
    step = BAR_NS[bar]
    start_ms = max(start_ns, now_ns - MAX_BARS * step) // 10**6
    c = post_json(URL, {"type": "candleSnapshot", "req": {"coin": coin, "interval": bar, "startTime": int(start_ms), "endTime": int(now_ns // 10**6)}}) or []
    if not c:
        return pd.DataFrame()
    df = pd.DataFrame(c)
    out = pd.DataFrame({"time": df["t"].astype("int64").to_numpy() * 10**6 + step, "instrument": instrument or _id(coin),
                        "open": df["o"].astype(float), "high": df["h"].astype(float), "low": df["l"].astype(float), "close": df["c"].astype(float),
                        "volume": df["v"].astype(float), "trades": df["n"].astype(float)})
    return out[out["time"] <= now_ns]                               # drop the bar that has not closed yet


def funding(coin: str, start_ns: int, now_ns: int, pause: float = 0.25) -> pd.DataFrame:
    rows, t = {}, int(-(-start_ns // 10**6))                       # ceil: start_ns = last stored + 1 ns must not refetch it
    while t < now_ns // 10**6:
        r = post_json(URL, {"type": "fundingHistory", "coin": coin, "startTime": t}) or []
        if not r:
            break
        for x in r:
            rows[((int(x["time"]) + 1800000) // 3600000 * 3600000) * 10**6] = float(x["fundingRate"])     # settles on the hour (nearest: a stamp just before it is that hour's)
        nt = int(r[-1]["time"]) + 1
        if nt <= t or len(r) < 2:
            break
        t = nt; time.sleep(pause)
    return pd.DataFrame({"time": list(rows), "instrument": _id(coin), "rate": list(rows.values())}) if rows else pd.DataFrame()


def book(coin: str, now_ns: int, levels: int = 20, instrument: str | None = None) -> pd.DataFrame:
    b = post_json(URL, {"type": "l2Book", "coin": coin})
    t = int((b or {}).get("time", 0)) * 10**6 or now_ns             # the venue's own snapshot time when it gives one
    rows = []
    for side, lv in zip(("bid", "ask"), (b or {}).get("levels", [[], []])):
        for i, x in enumerate(lv[:levels]):
            rows.append({"time": t, "instrument": instrument or _id(coin), "side": side, "level": i, "price": float(x["px"]), "size": float(x["sz"])})
    return pd.DataFrame(rows)


def _collect(items, fetch, write, label: str, pause: float, log) -> dict:
    """fetch(item) -> DataFrame for each item; rows are written every CHUNK items; a failing item is counted, not fatal."""
    tot = dict(EMPTY, failed=0); parts, errs, bad = [], [], []
    def flush():
        if parts:
            r = write(pd.concat(parts, ignore_index=True)); parts.clear()
            for k in EMPTY: tot[k] += r[k]
    for k, it in enumerate(items):
        try:
            d = fetch(it)
            if d is not None and len(d): parts.append(d)
        except Exception as e:                                      # noqa: BLE001
            tot["failed"] += 1; errs.append(f"{it['coin']}: {e}"); bad.append(it["instrument"])
        if (k + 1) % CHUNK == 0:
            flush(); log(f"hl {label} {k + 1}/{len(items)} failed {tot['failed']}")
        time.sleep(pause)
    flush()
    if errs:
        log(f"hl {label} failures ({len(errs)}): " + " | ".join(errs[:5]))
    if items and tot["failed"] == len(items):
        raise RuntimeError(f"hl {label}: every request failed; first: {errs[0]}")
    tot["_failed_instruments"] = bad
    return tot


def sync(store: Store, tables: list[str], bar: str | None, now_ns: int, coins: list[str] | None = None, kinds=("perp", "hip3", "spot"),
         since_ns: int | None = None, pause: float = 0.25, log=print) -> dict:
    """tables: any of instruments, asset_ctx, bars, funding, book_snapshots. Spot bars go to the spot table.
    since_ns: start funding from this time for every instrument (first backfill); default is from the last stored payment."""
    res = {}
    inst, ctx = universe(now_ns)
    if "instruments" in tables:
        res["instruments"] = store.write(SOURCE, "instruments", None, inst)
    if "asset_ctx" in tables:
        res["asset_ctx"] = store.write(SOURCE, "asset_ctx", None, ctx)
    sel = inst[inst["kind"].isin(list(kinds))]
    if coins:
        sel = sel[sel["coin"].isin(coins) | sel["instrument"].isin(coins)]
    items = sel[sel["active"]][["coin", "instrument", "kind"]].to_dict("records")
    # delisted instruments: fetched once (whatever history the API still serves), so later backtests are not
    # limited to the survivors; after that they are skipped, as no new rows can arrive
    gone = sel[~sel["active"]][["coin", "instrument", "kind"]].to_dict("records")

    import json as _json, os as _os

    def _seen_path(table, bar_):
        return _os.path.join(store.root, "state", f"delisted_seen_{table}_{bar_ or '-'}.json")

    def with_gone(table, bar_):
        """Active instruments plus delisted ones not yet fetched. A delisted instrument is marked done only after a
        fetch that did not fail (mark_gone), so a failed request is tried again at the next sync."""
        if not gone:
            return items
        p = _seen_path(table, bar_)
        seen = set(_json.load(open(p))) if _os.path.exists(p) else set()
        return items + [g for g in gone if g["instrument"] not in seen and (table != "funding" or g["kind"] != "spot")]

    def mark_gone(table, bar_, tried, failed):
        done = {g["instrument"] for g in tried if g["instrument"] in gone_ids} - set(failed or ())
        if not done:
            return
        p = _seen_path(table, bar_)
        seen = set(_json.load(open(p))) if _os.path.exists(p) else set()
        _os.makedirs(_os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as f:
            _json.dump(sorted(seen | done), f)
        _os.replace(p + ".tmp", p)
    gone_ids = {g["instrument"] for g in gone}
    if "bars" in tables:
        for table, its in (("bars", [i for i in with_gone("bars", bar) if i["kind"] != "spot"]), ("spot", [i for i in items if i["kind"] == "spot"])):
            if not its:
                continue
            last = store.last_times(SOURCE, table, bar)
            def fetch(i, last=last):
                d = bars(i["coin"], bar, last.get(i["instrument"], 0) + 1, now_ns, i["instrument"])
                return d[d["time"] > last.get(i["instrument"], 0)] if len(d) else d
            res[table] = _collect(its, fetch, lambda d, table=table: store.write(SOURCE, table, bar, d), f"{table} {bar}", pause, log)
            if table == "bars":
                mark_gone("bars", bar, its, res[table].get("_failed_instruments"))
    if "funding" in tables:
        its = [i for i in with_gone("funding", None) if i["kind"] != "spot"]       # delisted too: their last payments, once
        last = store.last_times(SOURCE, "funding", None, lookback=6)
        if since_ns is None:
            start = lambda i: last.get(i["instrument"], now_ns - 30 * 86400 * 10**9) + 1
            res["funding"] = _collect(its, lambda i: funding(i["coin"], start(i), now_ns, pause), lambda d: store.write(SOURCE, "funding", None, d), "funding", pause, log)
            # a delisted coin is marked done only once it has funding rows: the 30-day default window finds none for a coin
            # delisted long ago, which must wait for a --since backfill rather than be marked complete
            import glob as _glob, json as _json, os as _os
            have = set(store.last_times(SOURCE, "funding", None, lookback=6))
            for sp in _glob.glob(_os.path.join(store.root, "state", "funding_backfill_*.json")):   # or a backfill already fetched its history
                have |= set(_json.load(open(sp)).get("done", []))
            mark_gone("funding", None, [i for i in its if i["instrument"] in have], res["funding"].get("_failed_instruments"))
        else:                                                   # backfill: progress kept in a state file, so a restart resumes
            import json as _json, os as _os
            sp = _os.path.join(store.root, "state", f"funding_backfill_{since_ns}.json")
            done = set(_json.load(open(sp))["done"]) if _os.path.exists(sp) else set()
            todo = [i for i in its if i["instrument"] not in done]
            tot = dict(EMPTY, failed=0, skipped=len(its) - len(todo))
            for k in range(0, len(todo), CHUNK):
                part = todo[k:k + CHUNK]
                r = _collect(part, lambda i: funding(i["coin"], since_ns, now_ns, pause), lambda d: store.write(SOURCE, "funding", None, d),
                             f"funding backfill (instruments {k + 1}-{k + len(part)} of {len(todo)})", pause, log)
                for kk in tot:
                    if kk in r:
                        tot[kk] += r[kk]
                done |= {i["instrument"] for i in part} - set(r["_failed_instruments"])
                _os.makedirs(_os.path.dirname(sp), exist_ok=True)
                with open(sp + ".tmp", "w") as f:
                    _json.dump({"since_ns": since_ns, "done": sorted(done)}, f)
                _os.replace(sp + ".tmp", sp)
            mark_gone("funding", None, [i for i in its if i["instrument"] in done], [])
            res["funding"] = tot
    if "book_snapshots" in tables:
        res["book_snapshots"] = _collect(items, lambda i: book(i["coin"], now_ns, instrument=i["instrument"]),
                                         lambda d: store.write(SOURCE, "book_snapshots", None, d), "books", pause, log)
    for v in res.values():
        if isinstance(v, dict):
            v.pop("_failed_instruments", None)
    res["http"] = dict(STATS)
    return res
