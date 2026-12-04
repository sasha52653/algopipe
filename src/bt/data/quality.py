"""Quality checks on stored series. Each finding: {check, source, table, instrument, detail}."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..util import BAR_NS

T_MIN, T_MAX = pd.Timestamp("2015-01-01").value, pd.Timestamp("2100-01-01").value


def check_bars(df: pd.DataFrame, bar: str, source: str = "", table: str = "bars", stale_bars: int = 42) -> list[dict]:
    out = []; step = BAR_NS[bar]; df = df if "instrument" in df else pd.DataFrame({"instrument": pd.Series(dtype=object), "time": pd.Series(dtype="int64")})   # no files: nothing to check
    f = lambda check, inst, detail: out.append({"check": check, "source": source, "table": table, "instrument": inst, "detail": detail})
    for inst, g in df.groupby("instrument", sort=True):
        t = g["time"].to_numpy()
        bad = (t < T_MIN) | (t > T_MAX)
        if bad.any():
            f("timestamp_range", inst, f"{int(bad.sum())} rows outside 2015..2100 (wrong unit?)"); t = t[~bad]; g = g[~bad]
        if len(t) == 0:
            continue
        if (t % step != 0).any():
            f("off_grid", inst, f"{int((t % step != 0).sum())} rows not on the {bar} grid")
        d = np.diff(np.sort(t))
        if (d == 0).any():
            f("duplicates", inst, f"{int((d == 0).sum())} duplicate times")
        gaps = d[d > step]
        if len(gaps):
            f("gaps", inst, f"{len(gaps)} gaps, {int((gaps // step - 1).sum())} missing bars, longest {int(gaps.max() // step - 1)}")
        g = g.sort_values("time", kind="stable")                      # every column below in time order
        c = g["close"].to_numpy(); v = g["volume"].to_numpy()
        if not np.isfinite(c).all() or (c[np.isfinite(c)] <= 0).any():
            f("bad_price", inst, "non-finite or non-positive close")
        tail_zero = len(v) - 1 - np.max(np.nonzero(np.nan_to_num(v) > 0)[0]) if (np.nan_to_num(v) > 0).any() else len(v)
        if tail_zero >= stale_bars:
            f("stale_tail", inst, f"last {int(tail_zero)} bars have zero volume (delisted or stale price)")
        h, l = g["high"].to_numpy(), g["low"].to_numpy()
        if (np.nan_to_num(h, nan=np.inf) < np.nan_to_num(c, nan=-np.inf)).any() or (np.nan_to_num(l, nan=-np.inf) > np.nan_to_num(c, nan=np.inf)).any():
            f("ohlc_order", inst, "close outside [low, high]")
    return out


def check_funding(df: pd.DataFrame, source: str = "") -> list[dict]:
    out = []; df = df if "instrument" in df else pd.DataFrame({"instrument": pd.Series(dtype=object), "time": pd.Series(dtype="int64")})
    for inst, g in df.groupby("instrument", sort=True):
        t = np.sort(g["time"].to_numpy())
        if len(t) < 3:
            continue
        d = np.diff(t); med = np.median(d)
        big = d[d > 3 * med]
        if len(big):
            out.append({"check": "funding_gaps", "source": source, "table": "funding", "instrument": inst,
                        "detail": f"{len(big)} gaps longer than 3x the usual interval; longest {big.max() / 3.6e12:.0f}h"})
        r = g["rate"].to_numpy()
        if not np.isfinite(r).all() or (np.abs(r) > 0.05).any():
            out.append({"check": "funding_value", "source": source, "table": "funding", "instrument": inst, "detail": "non-finite or |rate| > 5% per payment"})
    return out


def check_coverage(bars: pd.DataFrame, funding: pd.DataFrame, source: str = "", min_share: float = 0.9) -> list[dict]:
    """Funding should span most of each instrument's bar history (HL BTC funding was once half-downloaded)."""
    out = []
    bars = bars if "instrument" in bars else pd.DataFrame({"instrument": pd.Series(dtype=object), "time": pd.Series(dtype="int64")}); funding = funding if "instrument" in funding else pd.DataFrame({"instrument": pd.Series(dtype=object), "time": pd.Series(dtype="int64")})
    b = bars.groupby("instrument")["time"].agg(["min", "max"]); fu = funding.groupby("instrument")["time"].agg(["min", "max"])
    for inst, r in b.iterrows():
        span = r["max"] - r["min"]
        if span <= 0:
            continue
        if inst not in fu.index:
            out.append({"check": "funding_missing", "source": source, "table": "funding", "instrument": inst, "detail": "no funding rows"}); continue
        cov = (min(fu.loc[inst, "max"], r["max"]) - max(fu.loc[inst, "min"], r["min"])) / span
        if cov < min_share:
            out.append({"check": "funding_coverage", "source": source, "table": "funding", "instrument": inst, "detail": f"funding covers {cov:.0%} of the bar history"})
    return out
