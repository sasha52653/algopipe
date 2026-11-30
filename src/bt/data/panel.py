"""Panels: wide (time x instrument) arrays built from one snapshot and one data spec.

Fill policy (same as the research code): within an instrument's live range [first bar, last bar] the close is carried
forward over missing bars, high/low default to the close, volumes default to 0; outside the live range everything is NaN.
Funding per bar = sum of rates settled in (T - bar, T]; NaN before an instrument's first and after its last payment.
Settlement times are rounded first (funding_time_round, default 1m): venues stamp a payment due at 08:00 a few
milliseconds later, which would otherwise push it into the next bar. 'none' reproduces the research convention.
Several sources for one venue: a (time, instrument) row comes from the first source in spec['sources'] that has it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from ..util import BAR_NS, to_ns, month_of, hash_obj
from . import snapshot as snap
from .store import Store

SOURCE_OF = {"hyperliquid": "hyperliquid_api", "binance": "binance_archive"}
VENUE_CODE = {"hyperliquid": "hl", "binance": "binance"}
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

    def __getitem__(self, name: str) -> np.ndarray:
        return self.fields[name]

    def frame(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(self.fields[name], index=pd.to_datetime(self.times, unit="ns", utc=True), columns=list(self.instruments))

    def truncated(self, t: int) -> "Panel":
        """The panel as it stood at times[t]: rows after t removed. Used by lookahead tests and paper trading."""
        return Panel(self.times[:t + 1], self.instruments, self.bar, {k: v[:t + 1] for k, v in self.fields.items()}, self.snapshot_id, self.spec_hash)

    @property
    def shape(self):
        return (len(self.times), len(self.instruments))


def _months(t0: int, t1: int) -> set:
    return set(pd.period_range(pd.Timestamp(t0, unit="ns"), pd.Timestamp(t1, unit="ns"), freq="M").strftime("%Y-%m"))


def _wide(df: pd.DataFrame, col: str, times: np.ndarray, insts: list) -> np.ndarray:
    out = np.full((len(times), len(insts)), np.nan)
    ti = np.searchsorted(times, df["time"].to_numpy())
    ok = (ti < len(times))
    ok[ok] &= times[ti[ok]] == df["time"].to_numpy()[ok]
    ii = pd.Categorical(df["instrument"], categories=insts).codes
    ok &= ii >= 0
    out[ti[ok], ii[ok]] = df[col].to_numpy()[ok]
    return out


def _fill_bars(raw: dict) -> dict:
    close = raw["close"]; has = np.isfinite(close)
    T = close.shape[0]; idx = np.arange(T)[:, None]
    first = np.where(has.any(0), has.argmax(0), T); last = np.where(has.any(0), T - 1 - has[::-1].argmax(0), -1)
    live = (idx >= first[None, :]) & (idx <= last[None, :])
    c = pd.DataFrame(close).ffill().to_numpy(copy=True); c[~live] = np.nan
    out = {"close": c, "live": live.astype(np.float64)}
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
    codes = pd.Categorical(df["instrument"], categories=insts).codes
    t = df["time"].to_numpy(); r = df["rate"].to_numpy()
    q = ROUND_NS[round_to]
    if q:
        t = (t + q // 2) // q * q
    for j in np.unique(codes[codes >= 0]):
        m = codes == j
        b = np.searchsorted(times, t[m], side="left")              # bar whose close is at or after the settlement
        ok = (b < len(times)) & (t[m] > times[0] - bar_ns) & np.isfinite(r[m])
        if ok.any():
            agg = np.bincount(b[ok], weights=r[m][ok], minlength=len(times))
            lo, hi = b[ok].min(), b[ok].max()
            out[lo:hi + 1, j] = agg[lo:hi + 1]
    return out


def _read(store: Store, man: dict, sources: list, table: str, bar: str | None, months: set, verify: bool, key=("time", "instrument")) -> tuple:
    """Rows of one table from several sources; a key present in an earlier source wins. Returns (df, rows per source)."""
    parts, counts = [], {}
    for src in sources:
        rels = snap.select(man, src, table, bar, months)
        if verify:
            snap.verify(store, man, rels)
        if rels:
            d = store.read([snap.frozen(store, man, r) for r in rels], absolute=True)
            parts.append(d); counts[src] = len(d)
    if not parts:
        return pd.DataFrame(), counts
    df = pd.concat(parts, ignore_index=True)
    if len(parts) > 1:
        df = df.drop_duplicates(list(key), keep="first")
    return df, counts


def build(store: Store, spec: dict, verify: bool = True) -> Panel:
    """spec: {"schema":"data/1","snapshot":id,"venue":..,"bar":..,"tables":[..],"from":..,"to":..,"instruments":[..]?}"""
    man = snap.load(store, spec["snapshot"])
    bar = spec["bar"]; bar_ns = BAR_NS[bar]; sources = spec.get("sources") or [SOURCE_OF[spec["venue"]]]
    t0, t1 = to_ns(spec["from"]), to_ns(spec["to"])
    t0 = -(-t0 // bar_ns) * bar_ns; t1 = t1 // bar_ns * bar_ns          # align to the bar grid
    times = t0 + bar_ns * np.arange((t1 - t0) // bar_ns + 1, dtype=np.int64)     # not np.arange(t0, t1, step): it sizes via float64 and drops a bar
    months = _months(t0 - bar_ns, t1)
    df, _ = _read(store, man, sources, "bars", bar, months, verify)
    if not len(df):
        raise ValueError(f"no bars for {spec['venue']} {bar} in snapshot {man['id']} between {spec['from']} and {spec['to']}")
    df = df[(df["time"] >= t0) & (df["time"] <= t1)]
    df = df[df["instrument"].str.startswith(f"{VENUE_CODE[spec['venue']]}:{spec.get('kind', 'perp')}:")]
    if spec.get("instruments"):
        df = df[df["instrument"].isin(spec["instruments"])]
    insts = sorted(df["instrument"].unique().tolist())
    raw = {k: _wide(df, k, times, insts) for k in PRICE + FLOW}
    if spec.get("precision", "float64") == "float32":
        raw = {k: v.astype(np.float32).astype(np.float64) for k, v in raw.items()}
    fields = _fill_bars(raw)
    if "funding" in spec.get("tables", []):
        fd, _ = _read(store, man, sources, "funding", None, _months(t0 - bar_ns, t1), verify)
        if not len(fd):
            fd = pd.DataFrame({"time": np.array([], "int64"), "instrument": [], "rate": []})
        fields["funding"] = _funding(fd[fd["instrument"].isin(insts)], times, insts, bar_ns, spec.get("funding_time_round", "1m"))
    return Panel(times, tuple(insts), bar, fields, man["id"], hash_obj(spec))
