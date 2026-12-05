"""Live data for paper trading, into the paper store: Hyperliquid perps (4h bars, funding) through bt's adapter, and
Binance USD-M perps (4h bars with taker flow, funding) and Binance spot (4h bars) through the public REST API, stored
under source binance_api. Each sync fetches only what is newer than the store holds (from `since` for a new store)."""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from bt.data.store import Store
from bt.data.adapters import binance_api as BA, hyperliquid_api as HL
from bt.data.adapters.http import get_bytes
from bt.util import BAR_NS, to_ns
import json

SPOT = "https://api.binance.com/api/v3"


def perp_symbols(store: Store) -> list[str]:
    """Binance perp symbols of the assets that also trade as Hyperliquid perps (the symbol map)."""
    import os
    p = os.path.join(store.root, "meta", "symbols.csv")
    s = pd.read_csv(p)
    hl = set(s.loc[s["instrument"].str.startswith("hl:perp:"), "asset"])
    bn = s[s["instrument"].str.startswith("binance:perp:") & s["asset"].isin(hl)]
    return sorted(i.split(":")[2] for i in bn["instrument"])


def spot_klines(symbol: str, bar: str, start_ms: int, now_ms: int) -> pd.DataFrame:
    rows, s = [], int(start_ms)
    while True:
        b = get_bytes(f"{SPOT}/klines?symbol={symbol}&interval={bar}&limit=1000&startTime={s}", none_on=(400, 404))
        k = json.loads(b) if b else []
        if not k:
            break
        rows += k; s = int(k[-1][0]) + 1
        if len(k) < 1000:
            break
    rows = [x for x in rows if int(x[6]) < now_ms]                  # closed bars only
    if not rows:
        return pd.DataFrame()
    d = np.array([[float(v) for v in x[:11]] for x in rows])
    return pd.DataFrame({"time": d[:, 0].astype(np.int64) * 10**6 + BAR_NS[bar], "instrument": f"binance:spot:{symbol}", "open": d[:, 1],
                         "high": d[:, 2], "low": d[:, 3], "close": d[:, 4], "volume": d[:, 5], "quote_volume": d[:, 7], "trades": d[:, 8],
                         "taker_buy_volume": d[:, 9]}).drop_duplicates("time")


def binance(store: Store, bar: str, since: str, spot: list[str], now_ns: int, log=print, pause: float = 0.12, extra=(), funding: bool = True,
            mapped: bool = True) -> dict:
    """Perp bars at `bar` (and funding, when asked) for `extra` and, with mapped, every symbol mapped to a Hyperliquid
    perp; spot bars for `spot`."""
    out = {"bars": 0, "funding": 0, "spot": 0, "failed": []}
    s0 = to_ns(since); now_ms = now_ns // 10**6
    lb, lf, ls = store.last_times(BA.SOURCE, "bars", bar), store.last_times(BA.SOURCE, "funding", None), store.last_times(BA.SOURCE, "spot", bar)
    for sym in sorted((set(perp_symbols(store)) if mapped else set()) | set(extra)):
        ins = f"binance:perp:{sym}"
        try:
            st = (lb[ins] if ins in lb else s0 - BAR_NS[bar]) // 10**6         # open time of the next bar (the last close)
            d = BA.klines(sym, bar, st)
            out["bars"] += store.write(BA.SOURCE, "bars", bar, d[d["time"] > lb.get(ins, 0)] if len(d) else d)["added"]
            if funding:
                f = BA.funding(sym, max(lf.get(ins, s0) + 1, s0) // 10**6, now_ms)
                out["funding"] += store.write(BA.SOURCE, "funding", None, f[f["time"] > lf.get(ins, 0)] if len(f) else f)["added"]
        except Exception as e:                                        # noqa: BLE001 - one symbol does not stop the sync
            out["failed"].append(f"{sym}: {str(e)[:120]}")
        time.sleep(pause)
    for sym in spot:
        ins = f"binance:spot:{sym}"
        try:
            st = (ls[ins] if ins in ls else s0 - BAR_NS[bar]) // 10**6
            d = spot_klines(sym, bar, st, now_ms)
            out["spot"] += store.write(BA.SOURCE, "spot", bar, d[d["time"] > ls.get(ins, 0)] if len(d) else d)["added"]
        except Exception as e:                                        # noqa: BLE001
            out["failed"].append(f"spot {sym}: {str(e)[:120]}")
    log(f"  binance {bar}: +{out['bars']} bars, +{out['funding']} funding, +{out['spot']} spot" + (f", {len(out['failed'])} failed" if out["failed"] else ""))
    return out


def asset_ctx_hourly(store: Store, now_ns: int, minute: int = 10, log=print) -> int:
    """One snapshot of every Hyperliquid perp's asset context per hour, taken once `minute` minutes have passed (the
    same hour's snapshot the S3 archive import keeps), so open interest and spread inputs read alike live and in
    research. Returns the rows added (0 when this hour's snapshot is already stored or it is too early)."""
    H = 3600 * 10**9; hour = now_ns // H * H
    if now_ns - hour < minute * 60 * 10**9:
        return 0
    last = store.last_times(HL.SOURCE, "asset_ctx", None, lookback=1)
    if last and max(last.values()) >= hour + minute * 60 * 10**9:
        return 0
    r = HL.sync(store, ["asset_ctx"], None, now_ns, kinds=("perp",), log=lambda m: None)
    n = int((r.get("asset_ctx") or {}).get("added", 0)); log(f"  hyperliquid asset contexts: {n} added")
    return n


def hyperliquid(store: Store, bar: str, since: str, now_ns: int, log=print) -> dict:
    have = store.last_times(HL.SOURCE, "funding", None, lookback=6)
    r = HL.sync(store, ["instruments", "bars"], bar, now_ns, kinds=("perp",), log=lambda m: None)
    f = HL.sync(store, ["funding"], None, now_ns, kinds=("perp",), since_ns=None if have else to_ns(since), log=lambda m: None)
    log(f"  hyperliquid: bars {r.get('bars', {}).get('added', 0)} added, funding {f.get('funding', {}).get('added', 0)} added")
    return {"bars": r.get("bars"), "funding": f.get("funding")}
