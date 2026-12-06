"""Local Parquet store.

Layout:  <root>/raw/<source>/<table>/<bar>/<YYYY-MM>.parquet      (bar is '-' for tables without bars; all instruments in one file)
         1m and 5m bars and order-book snapshots use one file per day (<YYYY-MM-DD>.parquet) so a merge stays small.
Rows are append-only by key (time, instrument): a later download adds new times and never rewrites stored ones.
A row that arrives with different values for a stored time is counted as a conflict and left as stored.
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from ..util import month_of, day_of

TABLES = {
    "bars": ["time", "instrument", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades", "avail_time"],
    "spot": ["time", "instrument", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades", "avail_time"],
    "premium": ["time", "instrument", "open", "high", "low", "close", "avail_time"],
    "funding": ["time", "instrument", "rate", "avail_time"],
    "book_snapshots": ["time", "instrument", "side", "level", "price", "size"],
    "asset_ctx": ["time", "instrument", "mark", "oracle", "mid", "premium", "funding", "open_interest", "day_volume_usd", "impact_bid", "impact_ask"],
    "instruments": ["time", "instrument", "venue", "kind", "asset", "symbol", "multiplier", "max_leverage", "size_decimals", "delisted"],
    # scheduled token unlocks (cliffs) by asset: instrument holds the asset's symbol (e.g. "ARB"), kind insider | other,
    # size = tokens / supply unlocked before the day
    "unlocks": ["time", "instrument", "kind", "tokens", "supply_before", "size"],
    # Binance futures positioning (data.binance.vision metrics), one 5-minute snapshot per hour (minute 55): open interest,
    # top traders' long/short ratios by accounts and by positions, all accounts' long/short ratio, taker buy/sell volume ratio
    "positioning": ["time", "instrument", "oi", "oi_usd", "top_ls_accounts", "top_ls_positions", "ls_accounts", "taker_ls_ratio"],
    # Hyperliquid fills aggregated per coin and hour (time = the hour's end): taker notional (USD) by direction, and
    # liquidated notional by the side that was liquidated
    # approved external tables (pilot.data_drafts), long form: one row per time, instrument (or asset symbol) and field;
    # source ext_<name>; meta/ext_<name>.json says whether a row is a snapshot or an interval and what instrument holds
    "ext": ["time", "instrument", "field", "value", "avail_time"],
    "hl_flow": ["time", "instrument", "tk_open_long", "tk_open_short", "tk_close_long", "tk_close_short", "liq_long", "liq_short", "n_liq", "fills"],
}
T_MIN, T_MAX = 1420070400 * 10**9, 4102444800 * 10**9          # 2015-01-01 .. 2100-01-01, ns
KEYS = {"book_snapshots": ["time", "instrument", "side", "level"], "unlocks": ["time", "instrument", "kind"], "ext": ["time", "instrument", "field"]}


def by_day(table: str, bar: str | None) -> bool:
    return table == "book_snapshots" or bar in ("1m", "5m")


class Store:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)

    # ------------------------------------------------------------------ paths
    def path(self, source: str, table: str, bar: str | None, month: str) -> str:
        return os.path.join(self.root, "raw", source, table, bar or "-", month + ".parquet")

    def files(self, source: str | None = None, table: str | None = None, bar: str | None = None) -> list[str]:
        """Relative paths of all raw files, sorted (deterministic order)."""
        base = os.path.join(self.root, "raw")
        out = []
        for d, _, fs in os.walk(base):
            for f in fs:
                if f.endswith(".parquet"):
                    rel = os.path.relpath(os.path.join(d, f), self.root).replace(os.sep, "/")
                    p = rel.split("/")                       # raw / source / table / bar / month.parquet
                    if (source is None or p[1] == source) and (table is None or p[2] == table) and (bar is None or p[3] == bar):
                        out.append(rel)
        return sorted(out)

    # ------------------------------------------------------------------ write
    @staticmethod
    def _normalize(table: str, df: pd.DataFrame) -> pd.DataFrame:
        cols = TABLES[table]
        df = df.copy()
        for c in cols:
            if c not in df.columns:
                df[c] = df["time"] if c == "avail_time" else (np.nan if c not in ("instrument", "side", "venue", "kind", "asset", "symbol", "field") else "")
        df = df[cols]
        for c in cols:
            if c in ("time", "avail_time"):
                df[c] = df[c].astype("int64")
            elif c in ("instrument", "side", "venue", "kind", "asset", "symbol", "field"):
                df[c] = df[c].astype(str)
            elif c in ("level",):
                df[c] = df[c].astype("int64")
            elif c == "delisted":
                df[c] = df[c].astype(bool)
            else:
                df[c] = df[c].astype("float64")
        key = KEYS.get(table, ["time", "instrument"])
        return df.drop_duplicates(key, keep="first").sort_values(key, kind="stable").reset_index(drop=True)

    def write(self, source: str, table: str, bar: str | None, df: pd.DataFrame) -> dict:
        """Append rows (any number of instruments); one file per month. Returns counts {added, conflicts, files}."""
        if df is None or len(df) == 0:
            return {"added": 0, "conflicts": 0, "files": 0}
        df = self._normalize(table, df)
        t = df["time"].to_numpy()
        if (t < T_MIN).any() or (t > T_MAX).any():
            raise ValueError(f"{source}/{table}: timestamps outside 2015..2100 (wrong unit?)")
        key = KEYS.get(table, ["time", "instrument"])
        months = day_of(t) if by_day(table, bar) else month_of(t)
        added = conflicts = files = 0
        for m in np.unique(months):
            part = df[months == m]
            p = self.path(source, table, bar, m)
            if os.path.exists(p):
                old = pq.read_table(p).to_pandas()
                merged = pd.concat([old, part]).drop_duplicates(key, keep="first").sort_values(key, kind="stable").reset_index(drop=True)
                vals = [c for c in TABLES[table] if c not in key and c != "avail_time" and old[c].dtype.kind == "f"]
                if vals:
                    both = part.merge(old, on=key, suffixes=("", "_old"))
                    if len(both):
                        a, b = both[vals].to_numpy(), both[[c + "_old" for c in vals]].to_numpy()
                        conflicts += int((~np.isclose(a, b, rtol=1e-9, atol=0, equal_nan=True)).any(axis=1).sum())
                n_new = len(merged) - len(old)
                if n_new == 0:
                    continue
                part_out = merged
            else:
                part_out, n_new = part, len(part)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + ".tmp"
            pq.write_table(pa.Table.from_pandas(part_out, preserve_index=False).replace_schema_metadata(None), tmp,
                           compression="zstd", compression_level=3, use_dictionary=True, write_statistics=False)
            os.replace(tmp, p)
            added += n_new; files += 1
        return {"added": added, "conflicts": conflicts, "files": files}

    # ------------------------------------------------------------------ read
    def read(self, rels: list[str], columns: list[str] | None = None, absolute: bool = False, instruments=None, lean: bool = False) -> pd.DataFrame:
        """Concatenate files given relative to the store root (or as absolute paths), in the order given if absolute.
        instruments: read only these rows (filtered while reading, so large joins stay small in memory).
        lean: float columns as float32 and text columns as categories (for float32 panels of 1-minute data)."""
        if not rels:
            return pd.DataFrame(columns=columns or [])
        paths = list(rels) if absolute else [os.path.join(self.root, r) for r in sorted(rels)]
        flt = [("instrument", "in", sorted(instruments))] if instruments is not None else None
        tabs = [pq.read_table(p, columns=columns, filters=flt) for p in paths]
        if not lean:
            return pa.concat_tables(tabs).to_pandas()
        f32 = lambda t: t.cast(pa.schema([pa.field(f.name, pa.float32()) if pa.types.is_floating(f.type) else f for f in t.schema]), safe=False)
        tab = pa.concat_tables([f32(t) for t in tabs]); del tabs
        return tab.to_pandas(strings_to_categorical=True, self_destruct=True)

    def first_times(self, source: str, table: str, bar: str | None) -> dict:
        """Earliest stored time per instrument over all files of a series."""
        base = os.path.join(self.root, "raw", source, table, bar or "-"); out: dict = {}
        if not os.path.isdir(base):
            return out
        for f in sorted(x for x in os.listdir(base) if x.endswith(".parquet")):
            t = pq.read_table(os.path.join(base, f), columns=["time", "instrument"]).to_pandas()
            for k, v in t.groupby("instrument")["time"].min().items():
                out[k] = min(out.get(k, 2**62), int(v))
        return out

    def last_times(self, source: str, table: str, bar: str | None, lookback: int | None = None) -> dict:
        """Latest stored time per instrument, from the newest `lookback` files (default: 3 months, or 5 days for daily files)."""
        lookback = lookback or (5 if by_day(table, bar) else 3)
        base = os.path.join(self.root, "raw", source, table, bar or "-")
        out: dict = {}
        if not os.path.isdir(base):
            return out
        for f in sorted(x for x in os.listdir(base) if x.endswith('.parquet'))[::-1][:lookback]:
            t = pq.read_table(os.path.join(base, f), columns=["time", "instrument"]).to_pandas()
            for k, v in t.groupby("instrument")["time"].max().items():
                out[k] = max(out.get(k, 0), int(v))
        return out
