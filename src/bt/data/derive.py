"""Bars of a longer timeframe built from 1-minute bars (source binance_from_1m, read after the native sources).

A bar closing at T is the minutes closing in (T - bar, T]: open of the first, high max, low min, close of the last,
volume, quote volume, taker buy volume and trades summed. Minutes the archive does not have are missing in the bar too
(as in an exchange's own klines, which are built from the trades there were); a bar with no minute is not written.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from .store import Store
from ..util import BAR_NS

SOURCE, FROM = "binance_from_1m", "binance_archive"
SUMS = ("volume", "quote_volume", "taker_buy_volume", "trades")


def aggregate(m: pd.DataFrame, bar: str) -> pd.DataFrame:
    """1-minute rows (time = minute close) -> rows of `bar`, keyed by bar close."""
    if not len(m):
        return pd.DataFrame(columns=["time", "instrument", "open", "high", "low", "close", *SUMS])
    b = BAR_NS[bar]
    m = m.sort_values(["instrument", "time"], kind="stable")
    k = -(-m["time"].to_numpy() // b) * b
    g = m.assign(_t=k).groupby(["instrument", "_t"], sort=True, observed=True)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
                        **{c: g[c].sum(min_count=1) for c in SUMS}}).reset_index().rename(columns={"_t": "time"})
    return out[["time", "instrument", "open", "high", "low", "close", *SUMS]]


DERIVED_FROM_BARS = {"binance": "binance_from_4h", "hyperliquid": "hyperliquid_from_4h"}


def derive_from_bars(store: Store, venue: str, sources: list, src_bar: str = "4h", bar: str = "1d", min_parts: int | None = None,
                     log=lambda m: None) -> dict:
    """Bars of `bar` built from stored `src_bar` bars of `sources` (first source wins on a bar both have), written under
    DERIVED_FROM_BARS[venue]. A bar closing at T is the src bars closing in (T - bar, T]: open of the first, high max,
    low min, close of the last, sums of volume/flow; it needs min_parts of them (default: all but one), so a day with a
    gap is left out rather than written short. Idempotent (stored rows are kept)."""
    b, s = BAR_NS[bar], BAR_NS[src_bar]; per = b // s; need = per - 1 if min_parts is None else min_parts
    out_src = DERIVED_FROM_BARS[venue]; tot = {"added": 0, "conflicts": 0}
    months = sorted({f.split("/")[-1][:7] for src in sources for f in store.files(src, "bars", src_bar)})
    for mo in months:
        t0 = pd.Timestamp(mo + "-01", tz="UTC"); t1 = t0 + pd.offsets.MonthBegin(1)
        near = {f"{t0 - pd.Timedelta(days=1):%Y-%m}", mo, f"{t1:%Y-%m}"}
        parts = []
        for k, src in enumerate(sources):
            fs = [f for f in store.files(src, "bars", src_bar) if f.split("/")[-1][:7] in near]
            if fs:
                parts.append(store.read(fs).assign(_p=k))
        if not parts:
            continue
        m = pd.concat(parts, ignore_index=True).sort_values(["instrument", "time", "_p"], kind="stable")
        m = m.drop_duplicates(["instrument", "time"], keep="first")
        k = -(-m["time"].to_numpy() // b) * b
        m = m.assign(_t=k, _n=1)
        a = aggregate(m.drop(columns=["_p", "_t", "_n"]), bar)
        g = m.groupby(["instrument", "_t"], observed=True)
        n = pd.concat([g["_n"].sum().rename("n"), g["time"].max().rename("last")], axis=1).reset_index().rename(columns={"_t": "time"})
        a = a.merge(n, on=["instrument", "time"])
        # enough parts, and the part that closes the bar is there: a day still in progress is never written short
        a = a[(a["n"] >= need) & (a["last"] == a["time"]) & (a["time"] > t0.value) & (a["time"] <= t1.value)].drop(columns=["n", "last"])
        if len(a):
            r = store.write(out_src, "bars", bar, a.assign(avail_time=lambda d: d["time"]))
            tot["added"] += r["added"]; tot["conflicts"] += r["conflicts"]; log(f"{venue} {bar} from {src_bar} {mo}: {r}")
    return tot


def derive(store: Store, bars=("5m", "15m", "1h"), months=None, log=lambda m: None) -> dict:
    """Builds `bars` from the stored 1-minute archive, month by month (all of it, or `months` 'YYYY-MM'). Idempotent:
    rows already stored are kept (a differing value is counted as a conflict, not overwritten)."""
    files = store.files(FROM, "bars", "1m"); day = {f.split("/")[-1][:10]: f for f in files}; by = {}
    for d in day:
        if months is None or d[:7] in months:
            by.setdefault(d[:7], []).append(d)
    out = {b: {"added": 0, "conflicts": 0} for b in bars}
    for mo in sorted(by):
        t0 = pd.Timestamp(mo + "-01", tz="UTC"); t1 = t0 + pd.offsets.MonthBegin(1)
        near = [f"{t0 - pd.Timedelta(days=1):%Y-%m-%d}", f"{t1:%Y-%m-%d}"]      # a bar crossing midnight takes minutes from both days
        m = store.read([day[d] for d in sorted(set(by[mo]) | {d for d in near if d in day})])
        # bars closing in the month. The bar closing at the month's end takes its last minute from the next day's file:
        # without that file it would be written short a minute (and the store keeps the first value), so it is left to
        # the next month's run, which writes it (a bar at its own start, when this month's last day is there)
        lo = t0.value if near[0] in day else t0.value + 1
        hi = t1.value if near[1] in day else t1.value - 1
        for b in bars:
            a = aggregate(m, b); a = a[(a["time"] >= lo) & (a["time"] <= hi)]
            r = store.write(SOURCE, "bars", b, a.assign(avail_time=lambda d: d["time"]))
            out[b]["added"] += r["added"]; out[b]["conflicts"] += r["conflicts"]
        log(f"{mo}: {len(m)} minutes -> " + ", ".join(f"{b} +{out[b]['added']}" for b in bars))
    return out
