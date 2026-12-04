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
