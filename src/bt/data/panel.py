"""Panels: wide (time x instrument) arrays built from one snapshot and one data spec.

Fill policy (same as the research code): within an instrument's live range [first bar, last bar] the close is carried
forward over missing bars, high/low default to the close, volumes default to 0; outside the live range everything is NaN.
Funding per bar = sum of rates settled in (T - bar, T]; NaN before an instrument's first and after its last payment.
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


def _funding(df: pd.DataFrame, times: np.ndarray, insts: list, bar_ns: int) -> np.ndarray:
    out = np.full((len(times), len(insts)), np.nan)
    if not len(df):
        return out
    codes = pd.Categorical(df["instrument"], categories=insts).codes
    t = df["time"].to_numpy(); r = df["rate"].to_numpy()
    for j in np.unique(codes[codes >= 0]):
        m = codes == j
        b = np.searchsorted(times, t[m], side="left")              # bar whose close is at or after the settlement
        ok = (b < len(times)) & (t[m] > times[0] - bar_ns) & np.isfinite(r[m])
        if ok.any():
            agg = np.bincount(b[ok], weights=r[m][ok], minlength=len(times))
            lo, hi = b[ok].min(), b[ok].max()
            out[lo:hi + 1, j] = agg[lo:hi + 1]
    return out


def build(store: Store, spec: dict, verify: bool = True) -> Panel:
    """spec: {"schema":"data/1","snapshot":id,"venue":..,"bar":..,"tables":[..],"from":..,"to":..,"instruments":[..]?}"""
    man = snap.load(store, spec["snapshot"])
    bar = spec["bar"]; bar_ns = BAR_NS[bar]; src = SOURCE_OF[spec["venue"]]
    t0, t1 = to_ns(spec["from"]), to_ns(spec["to"])
    t0 = -(-t0 // bar_ns) * bar_ns; t1 = t1 // bar_ns * bar_ns          # align to the bar grid
    times = t0 + bar_ns * np.arange((t1 - t0) // bar_ns + 1, dtype=np.int64)     # not np.arange(t0, t1, step): it sizes via float64 and drops a bar
    months = _months(t0 - bar_ns, t1)
    rels = snap.select(man, src, "bars", bar, months)
    if verify:
        snap.verify(store, man, rels)
    df = store.read(rels)
    df = df[(df["time"] >= t0) & (df["time"] <= t1)]
    df = df[df["instrument"].str.startswith(f"{VENUE_CODE[spec['venue']]}:{spec.get('kind', 'perp')}:")]
    if spec.get("instruments"):
        df = df[df["instrument"].isin(spec["instruments"])]
    insts = sorted(df["instrument"].unique().tolist())
    fields = _fill_bars({k: _wide(df, k, times, insts) for k in PRICE + FLOW})
    if "funding" in spec.get("tables", []):
        fr = snap.select(man, src, "funding", None, _months(t0 - bar_ns, t1))
        if verify:
            snap.verify(store, man, fr)
        fd = store.read(fr) if fr else pd.DataFrame({"time": [], "instrument": [], "rate": []})
        fields["funding"] = _funding(fd[fd["instrument"].isin(insts)], times, insts, bar_ns)
    return Panel(times, tuple(insts), bar, fields, man["id"], hash_obj(spec))
