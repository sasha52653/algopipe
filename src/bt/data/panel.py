"""Panels: wide (time x instrument) arrays built from one snapshot and one data spec.

Fill policy: from an instrument's first bar, the close is carried forward over missing bars for at most a day after the
last bar reported so far (high/low default to the close, volumes to 0); after that, and before the first bar, everything
is NaN until the venue reports again. The fill uses past bars only: a panel cut at any bar equals the longer panel there.
Funding per bar = sum of rates settled in (T - bar, T]; NaN before an instrument's first and after its last payment.
Settlement times are rounded first (funding_time_round, default 1m): venues stamp a payment due at 08:00 a few
milliseconds later, which would otherwise push it into the next bar. 'none' reproduces the research convention.
Several sources for one venue: a (time, instrument) row comes from the first source in spec['sources'] that has it.
Binance reads binance_repair (bars rebuilt from 1-minute data where the archive's bar was missing or wrong), then
binance_archive, then binance_api (rows fetched from the REST API before the archive publishes them), then binance_from_1m
(5m, 15m and 1h bars built from the 1-minute archive, bt.data.derive).
Relisted symbols: a snapshot may carry meta/relistings.csv (instrument, until, old_id). Rows of the instrument before
`until` (bars, funding, any table) belong to an earlier listing and are read as old_id, so a delisting gap is the end of
one instrument and the start of another, never a gap the close is carried across.
"""
from __future__ import annotations
import re
import os
import json
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from ..util import BAR_NS, to_ns, month_of, hash_obj
from . import snapshot as snap
from .store import Store

DAY_NS = 86400 * 10**9

SOURCE_OF = {"hyperliquid": ("hyperliquid_api", "hyperliquid_from_4h"),                     # first wins; *_from_4h hold only
             "binance": ("binance_repair", "binance_archive", "binance_api", "binance_from_1m", "binance_from_4h")}   # daily bars built from 4h
VENUE_CODE = {"hyperliquid": "hl", "binance": "binance"}
CTX_SOURCES = ("hyperliquid_api", "hyperliquid_s3")           # asset contexts: live hourly snapshots, then the S3 archive (first wins)
CTX_LAG_NS = 30 * 60 * 10**9                                  # a bar at T reads the newest snapshot taken at or before T - 30 min ...
CTX_MAX_AGE_NS = 3 * 3600 * 10**9                             # ... and no older than 3 hours before that (else missing)
CTX_FIELDS = ("oi", "oi_usd", "premium", "funding", "spread_bps", "day_volume_usd", "mark")
PRICE = ("open", "high", "low", "close")
FLOW = ("volume", "quote_volume", "taker_buy_volume", "trades")


@dataclass(frozen=True)
class Panel:
    times: np.ndarray                 # bar close times, int64 ns UTC
    instruments: tuple                # canonical ids, sorted
    bar: str
    fields: dict = field(repr=False)  # name -> (n_times, n_instruments) float64
    snapshot_id: str = ""
    spec_hash: str = ""
    meta: dict = field(default_factory=dict, repr=False)   # main (bool per column), first_time (int64 ns, -1 unknown), joins

    def __getitem__(self, name: str) -> np.ndarray:
        return self.fields[name]

    def frame(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(self.fields[name], index=pd.to_datetime(self.times, unit="ns", utc=True), columns=list(self.instruments))

    def truncated(self, t: int) -> "Panel":
        """The panel as it stood at times[t]: rows after t removed. Used by lookahead tests and paper trading."""
        meta = {k: v for k, v in self.meta.items() if k != "_main_view"}
        return Panel(self.times[:t + 1], self.instruments, self.bar, {k: v[:t + 1] for k, v in self.fields.items()}, self.snapshot_id, self.spec_hash, meta)

    def main_view(self) -> "Panel":
        """The panel restricted to its main-venue columns (joined partner columns removed); itself if there are none."""
        m = self.meta.get("main")
        if m is None or m.all():
            return self
        if "_main_view" in self.meta:                          # built once per panel, so contexts can be reused
            return self.meta["_main_view"]
        ix = np.flatnonzero(m)
        meta = dict(self.meta, main=np.ones(len(ix), bool), first_time=self.meta["first_time"][ix], full_index=ix)
        meta.pop("_main_view", None)
        mv = Panel(self.times, tuple(np.array(self.instruments, dtype=object)[ix]), self.bar,
                   {k: v[:, ix] for k, v in self.fields.items()}, self.snapshot_id, self.spec_hash, meta)
        self.meta["_main_view"] = mv
        return mv

    @property
    def shape(self):
        return (len(self.times), len(self.instruments))


def _months(t0: int, t1: int) -> set:
    return set(pd.period_range(pd.Timestamp(t0, unit="ns"), pd.Timestamp(t1, unit="ns"), freq="M").strftime("%Y-%m"))


def _index(df: pd.DataFrame, times: np.ndarray, insts: list):
    """(row, column, keep) positions of each long-table row in the wide grid; computed once per table."""
    t = df["time"].to_numpy()
    ti = np.searchsorted(times, t)
    ok = ti < len(times)
    ok[ok] &= times[ti[ok]] == t[ok]
    col = df["instrument"]
    ii = (col.cat.set_categories(insts).cat.codes.to_numpy() if isinstance(col.dtype, pd.CategoricalDtype)
          else pd.Categorical(np.asarray(col, dtype=object), categories=insts).codes)
    ok &= ii >= 0
    return ti[ok], ii[ok], ok


def _wide(df: pd.DataFrame, col: str, times: np.ndarray, insts: list, idx=None) -> np.ndarray:
    ti, ii, ok = idx if idx is not None else _index(df, times, insts)
    out = np.full((len(times), len(insts)), np.nan)
    out[ti, ii] = df[col].to_numpy()[ok]
    return out


def _fill_bars(raw: dict, max_stale: int = 1) -> dict:
    """Fill decided from the past only: a close is carried forward for at most max_stale bars after the last bar the
    venue reported SO FAR, then the instrument is not live until it reports again. Whether a gap ends is not known at
    the gap, so the fill never looks at later bars: the panel of a longer history equals this one on the shared bars.
    seen = 1 where the venue reported the bar (a new position needs it; a held one is valued at the carried close)."""
    close = raw["close"]; has = np.isfinite(close)
    T = close.shape[0]; idx = np.arange(T)[:, None]
    lastseen = np.maximum.accumulate(np.where(has, idx, -1), 0)
    live = (lastseen >= 0) & (idx - lastseen <= int(max_stale))
    c = pd.DataFrame(close).ffill().to_numpy(copy=True); c[~live] = np.nan
    out = {"close": c, "live": live.astype(np.float64), "seen": has.astype(np.float64)}
    for k in ("open", "high", "low"):
        v = np.where(np.isfinite(raw[k]), raw[k], c); v[~live] = np.nan; out[k] = v
    for k in FLOW:
        v = np.where(np.isfinite(raw[k]), raw[k], 0.0); v[~live] = np.nan; out[k] = v
        out[k + "_raw"] = raw[k]                      # no fill: NaN where the venue reported nothing (flow features need this)
    return out


ROUND_NS = {"none": 0, "1s": 10**9, "1m": 60 * 10**9}


def _funding(df: pd.DataFrame, times: np.ndarray, insts: list, bar_ns: int, round_to: str = "1m") -> np.ndarray:
    out = np.full((len(times), len(insts)), np.nan)
    if not len(df):
        return out
    codes = pd.Categorical(np.asarray(df["instrument"], dtype=object), categories=insts).codes
    t = df["time"].to_numpy(); r = df["rate"].to_numpy()
    q = ROUND_NS[round_to]
    if q:
        t = (t + q // 2) // q * q
    order = np.argsort(codes, kind="stable"); cs = codes[order]
    starts = np.searchsorted(cs, np.arange(len(insts))); ends = np.searchsorted(cs, np.arange(len(insts)), side="right")
    for j in range(len(insts)):
        if ends[j] == starts[j]:
            continue
        sel = order[starts[j]:ends[j]]                              # rows of instrument j, in their original order
        tj, rj = t[sel], r[sel]
        b = np.searchsorted(times, tj, side="left")                 # bar whose close is at or after the settlement
        ok = (b < len(times)) & (tj > times[0] - bar_ns) & np.isfinite(rj)
        if ok.any():
            agg = np.bincount(b[ok], weights=rj[ok], minlength=len(times))
            lo, hi = b[ok].min(), b[ok].max()
            # bars after a settlement pay nothing until the next one, for up to a day: after that, without a settlement,
            # the data is missing (funding coverage sees it). Decided from earlier settlements only, so a bar reads the
            # same whether or not later data is loaded (the last bars of live data are not 'missing' between payments)
            end = int(np.searchsorted(times, times[hi] + DAY_NS, side="right"))
            out[lo:end, j] = 0.0
            out[lo:hi + 1, j] = agg[lo:hi + 1]
            bs = np.unique(b[ok])
            for k in np.flatnonzero(np.diff(times[bs]) > DAY_NS):
                first = int(np.searchsorted(times, times[bs[k]] + DAY_NS, side="right"))
                out[first:bs[k + 1], j] = np.nan
    return out


UNLOCK_SOURCES = ("defillama",)
POS_SOURCES, POS_LAG_NS, POS_MAX_AGE_NS = ("binance_vision",), 5 * 60 * 10**9, 3 * 3600 * 10**9
POS_FIELDS = ("oi", "oi_usd", "top_ls_accounts", "top_ls_positions", "ls_accounts", "taker_ls_ratio")
FLOW_SOURCES = ("hyperliquid_node",)
FLOW_FIELDS = ("tk_open_long", "tk_open_short", "tk_close_long", "tk_close_short", "liq_long", "liq_short", "n_liq", "fills")


def latest_on_grid(df: pd.DataFrame, times: np.ndarray, insts: list, fields, prefix: str, lag: int, max_age: int) -> dict:
    """Snapshot tables on the bar grid: at bar T, the newest row with time <= T - lag and newer than T - lag - max_age."""
    out = {f"{prefix}.{k}": np.full((len(times), len(insts)), np.nan) for k in fields}
    if not len(df):
        return out
    df = df[df["instrument"].isin(insts)].sort_values(["instrument", "time"], kind="stable")
    col = {c: j for j, c in enumerate(insts)}; t_all = df["time"].to_numpy(np.int64); ins = df["instrument"].astype(str).to_numpy()
    vals = {k: df[k].to_numpy(np.float64) for k in fields}; cut = times - lag
    starts = np.flatnonzero(np.r_[True, ins[1:] != ins[:-1]]) if len(ins) else np.array([], int); ends = np.r_[starts[1:], len(ins)]
    for a, z in zip(starts, ends):
        j = col[ins[a]]; ts = t_all[a:z]
        pos = np.searchsorted(ts, cut, side="right") - 1
        ok = (pos >= 0) & (ts[np.maximum(pos, 0)] > cut - max_age)
        for k in fields:
            out[f"{prefix}.{k}"][ok, j] = vals[k][a:z][pos[ok]]
    return out


def sum_on_grid(df: pd.DataFrame, times: np.ndarray, insts: list, fields, prefix: str, bar_ns: int) -> dict:
    """Interval tables (rows stamped at the end of their interval) on the bar grid: bar T sums the rows with time in
    (T - bar, T]. A row whose avail_time is later than its interval's end counts in the bar where it became known, not
    in the bar it describes; a row from before the grid's first interval is left out (not piled into the first bar).
    Missing (not zero) before the table's first row and after its last, so coverage gaps stay visible."""
    out = {f"{prefix}.{k}": np.full((len(times), len(insts)), np.nan) for k in fields}
    if not len(df):
        return out
    df = df[df["instrument"].isin(insts)]
    if not len(df):
        return out
    tt = df["time"].to_numpy(np.int64)
    if "avail_time" in df.columns:
        av = pd.to_numeric(df["avail_time"], errors="coerce").to_numpy(np.float64)
        tt = np.where(np.isfinite(av), np.maximum(tt, np.nan_to_num(av, nan=0.0).astype(np.int64)), tt)
    lo, hi = int(tt.min()), int(tt.max())
    covered = (times - bar_ns >= lo - 3600 * 10**9) & (times <= hi)
    b = np.searchsorted(times, tt, side="left")                               # the bar whose interval holds the row
    keep = (b < len(times)) & (tt > times[0] - bar_ns)
    col = {c: j for j, c in enumerate(insts)}; j = df["instrument"].astype(str).map(col).to_numpy()
    for k in fields:
        a = np.zeros((len(times), len(insts)))
        np.add.at(a, (b[keep], j[keep]), np.nan_to_num(df[k].to_numpy(np.float64)[keep]))
        a[~covered] = np.nan
        out[f"{prefix}.{k}"] = a
    return out


def asset_of(inst: str, symbols: dict) -> str:
    """The asset an instrument trades: from the symbols table, else from its id (hl:perp:kPEPE, binance:perp:1000PEPEUSDT -> PEPE)."""
    if inst in symbols:
        return str(symbols[inst])
    s = inst.split(":", 2)[-1]
    if inst.startswith("binance:"):
        s = re.sub(r"(USDT|USDC|BUSD)$", "", s)
    return re.sub(r"^(1000000|1000|k)(?=[A-Z0-9])", "", s)


def _unlocks(store: Store, man: dict, insts: list, verify: bool) -> dict:
    """Scheduled unlocks of each instrument's asset, all dates (a schedule is known ahead): {instrument: {"time", "size",
    "insider"}} for the instruments whose asset has a documented schedule; others are absent (unknown, not none)."""
    df, _ = _read(store, man, list(UNLOCK_SOURCES), "unlocks", None, None, verify, key=("time", "instrument", "kind"))
    if not len(df):
        raise ValueError(f"the unlocks table is empty in snapshot {man['id']}: import it (bt.data.importers.import_unlocks) and re-snapshot")
    sym = _symbols(store, man); sym = dict(zip(sym["instrument"], sym["asset"]))
    g = {a: d.sort_values("time") for a, d in df.groupby("instrument")}
    out = {}
    for i in insts:
        d = g.get(asset_of(i, sym))
        if d is not None:
            out[i] = {"time": d["time"].to_numpy(np.int64), "size": d["size"].to_numpy(float), "insider": (d["kind"] == "insider").to_numpy()}
    return out


def _ext(store: Store, man: dict, name: str, times, insts, bar_ns: int, t0: int, t1: int, verify: bool) -> dict:
    """An approved external table on the bar grid as fields "ext.<name>.<field>": snapshots read the newest value whose
    avail_time is at or before the bar (and at most max_age_hours old); intervals sum the rows ending in the bar.
    Rows keyed by asset symbol map to every instrument of that asset."""
    p = snap.meta_path(store, man, f"ext_{name}.json")
    if not p or not os.path.exists(p):
        raise ValueError(f"external table {name!r} is not in snapshot {man['id']} (approve and import it first)")
    m = json.load(open(p))
    look = bar_ns if m.get("kind") == "interval" else int(float(m.get("max_age_hours", 48)) * 3600 * 10**9)   # only the months the grid can read
    df, _ = _read(store, man, [f"ext_{name}"], "ext", None, _months(t0 - look - 86400 * 10**9, t1), verify, key=("time", "instrument", "field"))
    if m.get("key") == "asset" and len(df):
        sym = _symbols(store, man); sym = dict(zip(sym["instrument"], sym["asset"]))
        a2i = {}
        for i in insts:
            a2i.setdefault(asset_of(i, sym), []).append(i)
        df = df.assign(instrument=df["instrument"].map(a2i)).explode("instrument").dropna(subset=["instrument"])
    wide = df.pivot_table(index=["time", "avail_time", "instrument"], columns="field", values="value", aggfunc="last").reset_index() if len(df) else df
    fl = list(m["fields"]); out = {}
    if m.get("kind") == "interval":
        part = sum_on_grid(wide, times, insts, [f for f in fl if f in wide.columns], f"ext.{name}", bar_ns) if len(wide) else {}
    else:                                                                       # snapshots: the bar reads values known by its time
        if len(wide):
            wide = wide.assign(time=wide["avail_time"])
        part = latest_on_grid(wide, times, insts, [f for f in fl if f in wide.columns], f"ext.{name}", 0,
                              int(float(m.get("max_age_hours", 48)) * 3600 * 10**9)) if len(wide) else {}
    for f in fl:
        out[f"ext.{name}.{f}"] = part.get(f"ext.{name}.{f}", np.full((len(times), len(insts)), np.nan))
    return out


def _asset_ctx(df: pd.DataFrame, times: np.ndarray, insts: list) -> dict:
    """Hyperliquid asset contexts on the bar grid: at bar time T, the newest snapshot with time <= T - CTX_LAG_NS and
    newer than T - CTX_LAG_NS - CTX_MAX_AGE_NS (live snapshots are taken shortly after the hour, the archive's are picked
    at minute 10, so both read the same hour's snapshot). Fields "ctx.<name>": oi (open interest in coins), oi_usd,
    premium, funding (the current hourly rate), spread_bps ((impact ask - impact bid) / mid x 1e4), day_volume_usd, mark."""
    out = {f"ctx.{k}": np.full((len(times), len(insts)), np.nan) for k in CTX_FIELDS}
    if not len(df):
        return out
    df = df[df["instrument"].isin(insts)].sort_values(["instrument", "time"], kind="stable")
    col = {c: j for j, c in enumerate(insts)}
    mid = df["mid"].where(df["mid"] > 0)
    vals = {"oi": df["open_interest"], "oi_usd": df["open_interest"] * df["mark"], "premium": df["premium"], "funding": df["funding"],
            "spread_bps": (df["impact_ask"] - df["impact_bid"]) / mid * 1e4, "day_volume_usd": df["day_volume_usd"], "mark": df["mark"]}
    vals = {k: v.to_numpy(np.float64) for k, v in vals.items()}
    t_all = df["time"].to_numpy(np.int64); ins = df["instrument"].astype(str).to_numpy()
    cut = times - CTX_LAG_NS
    starts = np.flatnonzero(np.r_[True, ins[1:] != ins[:-1]]); ends = np.r_[starts[1:], len(ins)]
    for a, z in zip(starts, ends):
        j = col[ins[a]]; ts = t_all[a:z]
        pos = np.searchsorted(ts, cut, side="right") - 1
        ok = (pos >= 0) & (ts[np.maximum(pos, 0)] > cut - CTX_MAX_AGE_NS)
        for k in CTX_FIELDS:
            v = vals[k][a:z]
            out[f"ctx.{k}"][ok, j] = v[pos[ok]]
    return out


def relistings(store: Store, man: dict) -> pd.DataFrame:
    """The snapshot's relisting table: instrument, until (ns, exclusive), old_id; empty when it has none."""
    p = snap.meta_path(store, man, "relistings.csv")
    if not p:
        return pd.DataFrame({"instrument": [], "until": np.array([], "int64"), "old_id": []})
    r = pd.read_csv(p)
    r["until"] = [to_ns(x) for x in r["until"]]
    return r.sort_values(["instrument", "until"]).reset_index(drop=True)


def apply_relistings(df: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    """Rows of a relisted instrument dated before a listing boundary take that earlier listing's id (the earliest
    boundary after the row wins, so a symbol listed three times becomes three instruments)."""
    if not len(rel) or not len(df) or "instrument" not in df.columns:
        return df
    hit = df["instrument"].isin(set(rel["instrument"]))
    if not hit.any():
        return df
    if isinstance(df["instrument"].dtype, pd.CategoricalDtype):           # lean reads: move codes, keep the column small
        return _relist_codes(df, rel)
    df = df.copy(); ins = df["instrument"].to_numpy(dtype=object).copy(); t = df["time"].to_numpy()
    for name, g in rel.groupby("instrument"):
        m = np.flatnonzero(ins == name)
        if not len(m):
            continue
        ub = g["until"].to_numpy(); ids = g["old_id"].to_numpy(dtype=object)
        k = np.searchsorted(ub, t[m], side="right")                 # number of boundaries at or before each row
        old = k < len(ub)
        ins[m[old]] = ids[k[old]]
    df["instrument"] = ins.astype(str)
    return df


def _relist_codes(df: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    """apply_relistings for a categorical instrument column (same result, as categories)."""
    c = df["instrument"].cat
    c = c.add_categories([x for x in dict.fromkeys(rel["old_id"]) if x not in set(c.categories)]).cat
    cats = list(c.categories); pos = {v: i for i, v in enumerate(cats)}
    codes = c.codes.to_numpy().copy(); t = df["time"].to_numpy()
    for name, g in rel.groupby("instrument"):
        if name not in pos:
            continue
        m = np.flatnonzero(codes == pos[name])
        if not len(m):
            continue
        ub = g["until"].to_numpy(); ids = np.array([pos[x] for x in g["old_id"]], codes.dtype)
        k = np.searchsorted(ub, t[m], side="right"); old = k < len(ub)
        codes[m[old]] = ids[k[old]]
    df = df.copy(); df["instrument"] = pd.Categorical.from_codes(codes, cats)
    return df


def _read(store: Store, man: dict, sources: list, table: str, bar: str | None, months: set, verify: bool, key=("time", "instrument"), instruments=None,
          lean: bool = False, span: tuple | None = None) -> tuple:
    """Rows of one table from several sources; a key present in an earlier source wins; relisted symbols split into
    their listings (relistings.csv). Returns (df, rows per source)."""
    rel = relistings(store, man)
    want = None
    if instruments is not None and len(rel):                         # an earlier listing is stored under the current symbol
        want = set(instruments); back = dict(zip(rel["old_id"], rel["instrument"]))
        instruments = sorted(want | {back[i] for i in want if i in back})
    parts, counts = [], {}
    for src in sources:
        days = None if span is None else tuple(pd.Timestamp(t, unit="ns").strftime("%Y-%m-%d") for t in span)   # daily files: only the days read
        rels = snap.select(man, src, table, bar, months, days)
        if verify:
            snap.verify(store, man, rels)
        if rels:
            d = store.read([snap.frozen(store, man, r) for r in rels], absolute=True, instruments=instruments, lean=lean)
            parts.append(d); counts[src] = len(d)
    if not parts:
        return pd.DataFrame(), counts
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 or not lean else parts[0]
    if lean and len(parts) > 1 and not isinstance(df["instrument"].dtype, pd.CategoricalDtype):
        df["instrument"] = df["instrument"].astype("category")       # sources with different coin sets
    if len(parts) > 1:
        if table == "funding":                                       # the REST API and the archive stamp a settlement ms apart
            df = df.assign(_m=(df["time"] + 30_000_000_000) // 60_000_000_000).drop_duplicates(["_m", "instrument"], keep="first").drop(columns="_m")
        else:
            df = df.drop_duplicates(list(key), keep="first")
    df = apply_relistings(df, rel)
    if want is not None:
        df = df[df["instrument"].isin(want)]
    return df, counts


def read_effective(store: Store, man: dict, venue: str, table: str, bar: str | None) -> pd.DataFrame:
    """Every row of a table as panels see it: the venue's sources in priority order, relistings applied."""
    df, _ = _read(store, man, list(SOURCE_OF[venue]), table, bar, None, True)
    return df


TABLE_OF_KIND = {"perp": "bars", "hip3": "bars", "spot": "spot"}


def _symbols(store: Store, man: dict) -> pd.DataFrame:
    p = snap.meta_path(store, man, "symbols.csv")
    return pd.read_csv(p) if p and os.path.exists(p) else pd.DataFrame(columns=["asset", "instrument", "multiplier"])


def partner_map(symbols: pd.DataFrame, insts, venue: str, kind: str) -> dict:
    """main instrument -> the same asset's instrument on (venue, kind), through the symbols table.
    The symbols table lists perps; a spot partner takes the perp's symbol (Binance spot files are keyed by it)."""
    code = VENUE_CODE[venue]; asset_of = dict(zip(symbols["instrument"], symbols["asset"]))
    by_asset = {}
    for a, ins in zip(symbols["asset"], symbols["instrument"]):
        if ins.startswith(f"{code}:perp:"):
            by_asset.setdefault(a, ins)
    out = {}
    for m in insts:
        a = asset_of.get(m)
        if a is None and m.startswith(f"{code}:"):
            continue
        p = by_asset.get(a) if a is not None else None
        if p:
            out[m] = p if kind == "perp" else p.replace(f"{code}:perp:", f"{code}:{kind}:", 1)
    return out


def _first_times(store: Store, man: dict, sources: list, table: str, bar: str, insts, verify: bool = True) -> tuple[np.ndarray, int]:
    """First bar time of each instrument over the whole snapshot (-1 if it was present from the source's first bar:
    its listing date is unknown), and the source's first bar. The files are checked against the snapshot like any
    other read (once per process each)."""
    sel = [r for src in sources for r in snap.select(man, src, table, bar)]
    if verify:
        snap.verify(store, man, sel)
    rels = [snap.frozen(store, man, r) for r in sel]
    if not rels:
        return np.full(len(insts), -1, np.int64), -1
    rel = relistings(store, man); pre = ":".join(insts[0].split(":")[:2]) + ":" if insts else ""
    mins = []                                                        # file by file: a 1m snapshot has hundreds of millions of rows
    for r in rels:
        t = apply_relistings(store.read([r], columns=["time", "instrument"], absolute=True), rel)
        t = t[t["instrument"].str.startswith(pre)]
        if len(t):
            mins.append(t.groupby("instrument")["time"].min())
    if not mins:
        return np.full(len(insts), -1, np.int64), -1
    first = pd.concat(mins).groupby(level=0).min(); start = int(first.min())
    ft = np.array([int(first.get(i, -1)) for i in insts], np.int64)
    ft[ft == start] = -1
    return ft, start


def build(store: Store, spec: dict, verify: bool = True) -> Panel:
    """spec: {"schema":"data/1","snapshot":id,"venue":..,"bar":..,"tables":[..],"from":..,"to":..,"instruments":[..]?, "extra":[..]?}

    extra joins another venue's data by asset. Each join with alias A adds fields "A.<field>" aligned to the main
    instruments: raw, unfilled bar fields (close, volume, quote_volume, taker_buy_volume, trades) and "A.funding".
    With "trade": true the partner instruments are also added as columns of their own (filled like main bars, no
    funding) so a pair strategy can hold them; meta["main"] marks the main columns, meta["joins"][A] the mapping.
    A Binance join with "positioning" in its tables puts the partner's positioning on the main instruments as the
    "pos.<field>" fields (Binance's crowd on the same asset; meta["pos_from"] = A), so positioning features work on
    another exchange's panel."""
    if "asset_ctx" in spec.get("tables", []) and spec["venue"] != "hyperliquid":
        raise ValueError("the asset_ctx table (open interest, premium, impact spread) exists for Hyperliquid only")
    if "positioning" in spec.get("tables", []) and spec["venue"] != "binance":
        raise ValueError("the positioning table (long/short ratios) exists for Binance only")
    if "hl_flow" in spec.get("tables", []) and spec["venue"] != "hyperliquid":
        raise ValueError("the hl_flow table (liquidations and taker flow by direction) exists for Hyperliquid only")
    man = snap.load(store, spec["snapshot"])
    bar = spec["bar"]; bar_ns = BAR_NS[bar]; sources = spec.get("sources") or list(SOURCE_OF[spec["venue"]])
    kind = spec.get("kind", "perp"); table = TABLE_OF_KIND[kind]
    t0, t1 = to_ns(spec["from"]), to_ns(spec["to"])
    t0 = -(-t0 // bar_ns) * bar_ns; t1 = t1 // bar_ns * bar_ns          # align to the bar grid
    times = t0 + bar_ns * np.arange((t1 - t0) // bar_ns + 1, dtype=np.int64)     # not np.arange(t0, t1, step): it sizes via float64 and drops a bar
    months = _months(t0 - bar_ns, t1)
    f32 = spec.get("precision", "float64") == "float32"
    df, _ = _read(store, man, sources, table, bar, months, verify, instruments=spec.get("instruments"), lean=f32, span=(t0 - bar_ns, t1))   # listed instruments: filtered while reading
    if not len(df):
        raise ValueError(f"no bars for {spec['venue']} {bar} in snapshot {man['id']} between {spec['from']} and {spec['to']}")
    df = df[(df["time"] >= t0) & (df["time"] <= t1)]
    df = df[df["instrument"].str.startswith(f"{VENUE_CODE[spec['venue']]}:{kind}:")]
    if spec.get("instruments"):
        missing = sorted(set(spec["instruments"]) - set(df["instrument"].unique()))
        df = df[df["instrument"].isin(spec["instruments"])]
        if missing and not len(df):
            raise ValueError(f"none of the listed instruments has {bar} bars in snapshot {man['id']} between {spec['from']} and {spec['to']}: {missing[:5]}")
    if not len(df):
        raise ValueError(f"no {spec['venue']} {kind} bars in snapshot {man['id']} between {spec['from']} and {spec['to']}")
    insts = sorted(str(x) for x in df["instrument"].unique().tolist())
    ix = _index(df, times, insts)
    raw = {k: _wide(df, k, times, insts, ix) for k in PRICE + FLOW}
    del df, ix
    if f32:
        raw = {k: v.astype(np.float32).astype(np.float64) for k, v in raw.items()}
    fields = _fill_bars(raw, max(1, DAY_NS // bar_ns))
    rnd = spec.get("funding_time_round", "1m")
    if "premium" in spec.get("tables", []):
        raise ValueError("the premium table is not read into panels in this version; remove it from tables")
    if "funding" in spec.get("tables", []):
        fd, _ = _read(store, man, sources, "funding", None, _months(t0 - bar_ns, t1), verify)
        if not len(fd):
            fd = pd.DataFrame({"time": np.array([], "int64"), "instrument": [], "rate": []})
        fields["funding"] = _funding(fd[fd["instrument"].isin(insts)], times, insts, bar_ns, rnd)
    if "positioning" in spec.get("tables", []):
        pd_, _ = _read(store, man, list(POS_SOURCES), "positioning", None, _months(t0 - POS_LAG_NS - POS_MAX_AGE_NS, t1), verify, instruments=insts)
        fields.update(latest_on_grid(pd_, times, insts, POS_FIELDS, "pos", POS_LAG_NS, POS_MAX_AGE_NS))
    if "hl_flow" in spec.get("tables", []):
        fd_, _ = _read(store, man, list(FLOW_SOURCES), "hl_flow", None, _months(t0 - bar_ns, t1), verify, instruments=insts)
        fields.update(sum_on_grid(fd_, times, insts, FLOW_FIELDS, "flow", bar_ns))
    for tb in [t for t in spec.get("tables", []) if t.startswith("ext:")]:
        fields.update(_ext(store, man, tb[4:], times, insts, bar_ns, t0, t1, verify))
    if "asset_ctx" in spec.get("tables", []):
        cd, _ = _read(store, man, list(CTX_SOURCES), "asset_ctx", None, _months(t0 - CTX_LAG_NS - CTX_MAX_AGE_NS, t1), verify, instruments=insts)
        fields.update(_asset_ctx(cd, times, insts))
    first, start = _first_times(store, man, sources, table, bar, insts, verify)
    meta = {"main": np.ones(len(insts), bool), "first_time": first, "data_start": start, "joins": {}, "flow": spec.get("flow_from", "own")}
    if "unlocks" in spec.get("tables", []):
        meta["unlocks"] = _unlocks(store, man, insts, verify)
    extra_cols = {}
    for ex in spec.get("extra", []):
        alias = ex.get("as") or f"{VENUE_CODE[ex['venue']]}_{ex.get('kind', 'perp')}"
        ekind = ex.get("kind", "perp"); esrc = list(SOURCE_OF[ex["venue"]])
        pm = partner_map(_symbols(store, man), insts, ex["venue"], ekind)
        meta["joins"][alias] = pm
        partners = sorted(set(pm.values()))
        etables = ex.get("tables", ["bars"])
        bt_ = TABLE_OF_KIND[ekind]
        if bt_ in etables or "bars" in etables:
            ed, _ = _read(store, man, esrc, bt_, bar, months, verify, instruments=partners or ["-"], span=(t0 - bar_ns, t1))
            ed = ed[ed["instrument"].isin(partners) & (ed["time"] >= t0) & (ed["time"] <= t1)] if len(ed) else ed
            eix = _index(ed, times, partners) if len(ed) else None
            eraw = {k: _wide(ed, k, times, partners, eix) if len(ed) else np.full((len(times), len(partners)), np.nan) for k in PRICE + FLOW}
            if f32:
                eraw = {k: v.astype(np.float32).astype(np.float64) for k, v in eraw.items()}
            col = {p: j for j, p in enumerate(partners)}
            for k in ("close", "volume", "quote_volume", "taker_buy_volume", "trades"):
                a = np.full((len(times), len(insts)), np.nan)
                for i, m in enumerate(insts):
                    if m in pm:
                        a[:, i] = eraw[k][:, col[pm[m]]]
                fields[f"{alias}.{k}"] = a
            if ex.get("trade"):
                filled = _fill_bars(eraw, max(1, DAY_NS // bar_ns))                            # once for all partners
                extra_cols.update({p: {k: v[:, col[p]].copy() for k, v in filled.items()} for p in partners})
                del filled
        if "positioning" in etables:
            if ex["venue"] != "binance":
                raise ValueError("the positioning table (long/short ratios) exists for Binance only")
            if "positioning" in spec.get("tables", []):
                raise ValueError("positioning is read from the main venue or from one join, not both")
            ep, _ = _read(store, man, list(POS_SOURCES), "positioning", None, _months(t0 - POS_LAG_NS - POS_MAX_AGE_NS, t1), verify, instruments=partners or ["-"])
            g = latest_on_grid(ep if len(ep) else pd.DataFrame({"time": np.array([], "int64"), "instrument": []}), times, partners, POS_FIELDS, "pos", POS_LAG_NS, POS_MAX_AGE_NS)
            col = {p: j for j, p in enumerate(partners)}
            for k, v in g.items():
                a = np.full((len(times), len(insts)), np.nan)
                for i, m in enumerate(insts):
                    if m in pm:
                        a[:, i] = v[:, col[pm[m]]]
                fields[k] = a
            meta["pos_from"] = alias
        if "funding" in etables:
            ef, _ = _read(store, man, esrc, "funding", None, _months(t0 - bar_ns, t1), verify, instruments=partners or ["-"])
            ef = ef[ef["instrument"].isin(partners)] if len(ef) else pd.DataFrame({"time": np.array([], "int64"), "instrument": [], "rate": []})
            efw = _funding(ef, times, partners, bar_ns, rnd); col = {p: j for j, p in enumerate(partners)}
            a = np.full((len(times), len(insts)), np.nan)
            for i, m in enumerate(insts):
                if m in pm:
                    a[:, i] = efw[:, col[pm[m]]]
            fields[f"{alias}.funding"] = a
            if ex.get("trade"):                                      # a traded partner pays its own venue's funding
                for p in extra_cols:
                    if p in col:
                        extra_cols[p]["funding"] = efw[:, col[p]].copy()
    if extra_cols:                                                   # partner instruments as tradable columns
        add = sorted(p for p in extra_cols if p not in insts)
        allc = sorted(insts + add); pos = {c: j for j, c in enumerate(allc)}
        idx_main = [pos[c] for c in insts]; idx_add = [pos[c] for c in add]
        newf = {}
        for k, v in fields.items():
            out = np.full((len(times), len(allc)), np.nan); out[:, idx_main] = v
            if add and k in extra_cols[add[0]]:
                for c, j in zip(add, idx_add):
                    out[:, j] = extra_cols[c][k]
            newf[k] = out
        fields = newf
        main = np.zeros(len(allc), bool); main[idx_main] = True
        ft = np.full(len(allc), -1, np.int64); ft[idx_main] = first
        meta.update(main=main, first_time=ft); insts = allc
    return Panel(times, tuple(insts), bar, fields, man["id"], hash_obj(spec), meta)
