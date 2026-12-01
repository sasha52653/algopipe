"""Small shared helpers: canonical JSON, hashing, bar sizes, time conversion."""
from __future__ import annotations
import hashlib, json
import numpy as np, pandas as pd

BAR_NS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
BAR_NS = {k: v * 10**9 for k, v in BAR_NS.items()}


def canonical_json(obj) -> str:
    """Keys sorted, no insignificant whitespace; two files differing only in formatting hash the same."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_obj(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode())


def to_ns(x) -> int:
    """ISO date/time string, pandas Timestamp or int ns -> int64 ns since epoch, UTC."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    t = pd.Timestamp(x)
    if pd.isna(t):
        raise ValueError(f"not a date/time: {x!r}")
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.value)


def month_of(ns: np.ndarray) -> np.ndarray:
    """'YYYY-MM' of each timestamp (int64 ns)."""
    return pd.to_datetime(ns, unit="ns", utc=True).strftime("%Y-%m").to_numpy()


def day_of(ns: np.ndarray) -> np.ndarray:
    """'YYYY-MM-DD' of each timestamp (int64 ns)."""
    return pd.to_datetime(ns, unit="ns", utc=True).strftime("%Y-%m-%d").to_numpy()


def norm_epoch_ns(t: np.ndarray) -> np.ndarray:
    """Epoch timestamps in s, ms, us or ns -> ns. Exchanges change units without notice (Binance spot went to
    microseconds in 2025), so the unit is inferred per value from its magnitude. Integer arithmetic: a float64 cannot
    hold nanosecond timestamps exactly."""
    a = np.asarray(t)
    f = a.astype(np.float64)
    i = a.astype(np.int64) if np.issubdtype(a.dtype, np.integer) else np.rint(f).astype(np.int64)     # integers stay exact
    mult = np.where(f < 1e11, 10**9, np.where(f < 1e14, 10**6, np.where(f < 1e17, 10**3, 1))).astype(np.int64)
    return i * mult
