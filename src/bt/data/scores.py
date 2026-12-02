"""External scores: predictions made outside the module, stored by content hash.

A scores table has columns time, instrument, score, avail_time (default: avail_time = time, i.e. the score for the bar
closing at time uses data up to that close). Stored at <store>/scores/<hash>.parquet; strategies refer to it by hash.
"""
from __future__ import annotations
import os, threading
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from ..util import sha256_bytes


def put(store, df: pd.DataFrame) -> str:
    df = df[["time", "instrument", "score"] + (["avail_time"] if "avail_time" in df else [])].copy()
    if "avail_time" not in df:
        df["avail_time"] = df["time"]
    df = df.astype({"time": "int64", "avail_time": "int64", "instrument": str, "score": "float64"})
    if (df["avail_time"] < df["time"]).any():
        raise ValueError("scores: avail_time before time")
    df = df.sort_values(["time", "instrument"], kind="stable").drop_duplicates(["time", "instrument"]).reset_index(drop=True)
    h = sha256_bytes(b"".join(df[c].to_numpy().tobytes() if df[c].dtype.kind != "O" else "\x00".join(df[c]).encode() for c in df.columns))[:16]
    d = os.path.join(store.root, "scores"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{h}.parquet")
    if not os.path.exists(p):
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"            # parallel writers of the same scores never share a temporary file
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None), tmp, compression="zstd", write_statistics=False)
        os.replace(tmp, p)
    return h


def get(store, scores_id: str) -> pd.DataFrame:
    from ..registry import safe_id
    p = os.path.join(store.root, "scores", f"{safe_id(scores_id, 'scores id')}.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(f"scores {scores_id!r} not found in {store.root}")
    return pq.read_table(p).to_pandas()


def wide(df: pd.DataFrame, times: np.ndarray, instruments) -> np.ndarray:
    """(n_times, n_instruments) array; a score is placed at the first bar whose close is >= its avail_time. Scores
    available before the bar ending at times[0] began are dropped (they belong to bars before the panel), and where
    several scores land on one bar the latest available wins."""
    out = np.full((len(times), len(instruments)), np.nan)
    if not len(times) or not len(df):
        return out
    df = df.sort_values("avail_time", kind="stable")
    av = df["avail_time"].to_numpy()
    ti = np.searchsorted(times, av, side="left")
    ii = pd.Categorical(df["instrument"], categories=list(instruments)).codes
    bar = int(times[1] - times[0]) if len(times) > 1 else None
    ok = (ti < len(times)) & (ii >= 0) & ((av > times[0] - bar) if bar is not None else (av <= times[0]))
    out[ti[ok], ii[ok]] = df["score"].to_numpy()[ok]
    return out
