"""Binance USD-M futures REST API: klines, funding and listing information, for rows the public archive has not
published yet and for checking archive data. Rows go to the store under source binance_api (lowest priority)."""
from __future__ import annotations
import json, time
import numpy as np, pandas as pd
from ...util import BAR_NS
from .http import get_bytes

SOURCE = "binance_api"
BASE = "https://fapi.binance.com/fapi/v1"
PAUSE = 0.12                                                    # well inside the request-weight limit


def _get(path: str):
    b = get_bytes(f"{BASE}/{path}", none_on=(400, 404))           # 400: a symbol the exchange no longer knows
    time.sleep(PAUSE)
    if b is None:
        return None
    x = json.loads(b)
    if isinstance(x, dict) and "code" in x:                     # e.g. {"code": -1121, "msg": "Invalid symbol."}
        return None
    return x


def exchange_info() -> dict:
    return {s["symbol"]: s for s in (_get("exchangeInfo") or {}).get("symbols", [])}


def klines(symbol: str, interval: str, start_ms: int, end_ms: int | None = None, limit: int = 1500) -> pd.DataFrame:
    """Bars with open time in [start_ms, end_ms], as store rows (time = bar close). Pages until end_ms or no more data."""
    rows, s = [], int(start_ms)
    step = BAR_NS[interval]
    while True:
        k = _get(f"klines?symbol={symbol}&interval={interval}&limit={limit}&startTime={s}" + (f"&endTime={int(end_ms)}" if end_ms is not None else ""))
        if not k:
            break
        rows += k; s = int(k[-1][0]) + 1
        if len(k) < limit or (end_ms is not None and s > end_ms):
            break
    if not rows:
        return pd.DataFrame(columns=["time", "instrument", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"])
    now_ms = int(time.time() * 1000)
    rows = [x for x in rows if int(x[6]) < now_ms]                    # a bar still open (close time in the future) is not a bar yet
    if not rows:
        return pd.DataFrame(columns=["time", "instrument", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"])
    d = np.array([[float(v) for v in x[:11]] for x in rows])
    return pd.DataFrame({"time": d[:, 0].astype(np.int64) * 10**6 + step, "instrument": f"binance:perp:{symbol}", "open": d[:, 1], "high": d[:, 2],
                         "low": d[:, 3], "close": d[:, 4], "volume": d[:, 5], "quote_volume": d[:, 7], "trades": d[:, 8], "taker_buy_volume": d[:, 9]}).drop_duplicates("time")


def first_bar(symbol: str, interval: str = "4h") -> int | None:
    """Close time (ns) of the first bar the exchange serves for the symbol's current listing, or None."""
    k = _get(f"klines?symbol={symbol}&interval={interval}&limit=1&startTime=0")
    return int(k[0][0]) * 10**6 + BAR_NS[interval] if k else None


def funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows, s = [], int(start_ms)
    while s <= end_ms:
        k = _get(f"fundingRate?symbol={symbol}&limit=1000&startTime={s}&endTime={int(end_ms)}")
        if not k:
            break
        rows += [(int(x["fundingTime"]) * 10**6, float(x["fundingRate"])) for x in k]
        if len(k) < 1000:
            break
        s = int(k[-1]["fundingTime"]) + 1
    return pd.DataFrame({"time": [r[0] for r in rows], "instrument": f"binance:perp:{symbol}", "rate": [r[1] for r in rows]})
