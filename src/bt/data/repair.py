"""Repairs of stored Binance data. Nothing stored is edited: every repair is either a declared table carried by the
snapshot (meta/relistings.csv) or rows in a source that panels read first (binance_repair), and every one is logged
in meta/repairs.jsonl with its evidence, which later snapshots carry too.

- Relistings: Binance sometimes delists a symbol and lists it again months or years later, often for a different
  token. The archive keeps both listings under one symbol, so a panel would carry the last old price across the gap
  and book a false return when trading resumes. A listing boundary is found from a gap of at least min_gap_days in
  the stored bars, or from the exchange serving bars only from a later date than the store holds. Rows before the
  boundary are read as <instrument>@<first day of that listing>.
- Bars from 1-minute data: a bar the archive lacks, or one whose high, low or close disagrees with a check source, is
  rebuilt from that period's 1-minute bars (the archive's daily 1-minute file first, else the REST API), and only
  when every minute is there. If the minute bars agree with the stored bar, the stored bar stays.
- Rows the archive has not published yet come from the REST API under source binance_api (lowest priority).
"""
from __future__ import annotations
import json, os, time
import numpy as np, pandas as pd
from ..util import BAR_NS
from .store import Store

ARCHIVE, REPAIR, API = "binance_archive", "binance_repair", "binance_api"
SOURCES = (REPAIR, ARCHIVE, API)                                # panel priority: first wins
DAY, MIN = 86400 * 10**9, 60 * 10**9


def log(store: Store, entry: dict) -> None:
    p = os.path.join(store.root, "meta", "repairs.jsonl"); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(dict(entry, logged=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), default=str, sort_keys=True) + "\n")


def iso(t: int) -> str:
    return str(pd.Timestamp(int(t), tz="UTC"))[:16]


# ---------------------------------------------------------------- relistings
def relisting_path(store: Store) -> str:
    return os.path.join(store.root, "meta", "relistings.csv")


def load_relistings(store: Store) -> pd.DataFrame:
    p = relisting_path(store)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["instrument", "until", "old_id", "evidence"])
    return pd.read_csv(p)


def find_relistings(store: Store, exchange_first: dict | None = None, min_gap_days: float = 7.0, bar: str = "4h", traded=None) -> list[dict]:
    """Listing boundaries of Binance perps in the live store. exchange_first: instrument -> close time (ns) of the
    first bar the exchange serves for its current listing (the REST API serves only that listing). traded(symbol,
    day) -> True when there was trading that day (e.g. the archive has a 1-minute file for it): a stored gap with
    trading in its middle is a hole in the archive (filled from minute data), not a delisting."""
    bar_ns = BAR_NS[bar]
    t = store.read(store.files(ARCHIVE, "bars", bar), columns=["time", "instrument"])
    t = t[t["instrument"].str.startswith("binance:perp:")]
    out = []
    for ins, g in t.groupby("instrument"):
        ts = np.sort(g["time"].to_numpy()); bounds = {}
        gaps = np.flatnonzero(np.diff(ts) >= min_gap_days * DAY)
        for i in gaps:
            mid = f"{pd.Timestamp(int((ts[i] + ts[i + 1]) // 2), tz='UTC'):%Y-%m-%d}"
            if traded is not None and traded(ins.split(":")[-1], mid):
                continue                                          # trading went on: the archive has a hole there
            bounds[int(ts[i + 1] - bar_ns)] = {"gap_days": round(float(ts[i + 1] - ts[i]) / DAY, 1), "last_old_bar": iso(ts[i]), "first_new_bar": iso(ts[i + 1]),
                                               "no_trading_on": mid if traded is not None else None}
        xf = (exchange_first or {}).get(ins)
        if xf is not None and xf - ts[0] >= min_gap_days * DAY:
            b = int(xf - bar_ns)
            near = [k for k in bounds if abs(k - b) <= 2 * DAY]
            if near:
                bounds[near[0]]["exchange_first_bar"] = iso(xf)
            else:
                bounds[b] = {"exchange_first_bar": iso(xf), "store_bars_before": int((ts < b).sum()), "store_bars_after": int((ts >= b).sum())}
        prev = None
        for b in sorted(bounds):
            seg = ts[(ts < b) & ((ts >= prev) if prev is not None else True)]
            if not len(seg):
                continue
            out.append({"instrument": ins, "until": iso(b), "old_id": f"{ins}@{pd.Timestamp(int(seg[0]), tz='UTC'):%Y%m%d}", "evidence": json.dumps(bounds[b], sort_keys=True)})
            prev = b
    return out


def write_relistings(store: Store, rows: list[dict]) -> pd.DataFrame:
    """Add boundaries not already declared; returns the full table."""
    have = load_relistings(store)
    new = [r for r in rows if not ((have["instrument"] == r["instrument"]) & (have["until"] == r["until"])).any()]
    tab = pd.concat([have, pd.DataFrame(new)], ignore_index=True) if new else have
    tab = tab.sort_values(["instrument", "until"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(relisting_path(store)), exist_ok=True)
    tab.to_csv(relisting_path(store) + ".tmp", index=False); os.replace(relisting_path(store) + ".tmp", relisting_path(store))
    for r in new:
        log(store, {"op": "relisting", **r})
    return tab


def effective(store: Store, table: str, bar: str | None, instruments=None, relist: bool = True, columns=None) -> pd.DataFrame:
    """Live store rows as panels will read them: sources in priority order, declared relistings applied (relist=False:
    rows under the symbol they are stored with)."""
    from .panel import apply_relistings
    rel = load_relistings(store) if relist else pd.DataFrame(columns=["instrument", "until", "old_id"])
    if len(rel):
        rel = rel.assign(until=[pd.Timestamp(x, tz="UTC").value for x in rel["until"]]).sort_values(["instrument", "until"])
    want = None
    if instruments is not None:
        want = set(instruments); back = dict(zip(rel["old_id"], rel["instrument"])) if len(rel) else {}
        instruments = sorted(want | {back[i] for i in want if i in back})
    parts = [store.read(store.files(src, table, bar), columns=columns, instruments=instruments) for src in SOURCES if store.files(src, table, bar)]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "instrument"], keep="first")
    df = apply_relistings(df, rel)
    return df[df["instrument"].isin(want)] if want is not None else df


# ---------------------------------------------------------------- bars from 1-minute data
def minute_bar(m: pd.DataFrame, t_close: int, bar_ns: int) -> dict | None:
    """The bar closing at t_close from 1-minute rows (time = minute close), or None unless every minute is there."""
    w = m[(m["time"] > t_close - bar_ns) & (m["time"] <= t_close)].sort_values("time")
    if len(w) != bar_ns // MIN or w["time"].nunique() != bar_ns // MIN:
        return None
    return {"open": float(w["open"].iloc[0]), "high": float(w["high"].max()), "low": float(w["low"].min()), "close": float(w["close"].iloc[-1]),
            "volume": float(w["volume"].sum()), "quote_volume": float(w["quote_volume"].sum()), "trades": float(w["trades"].sum()),
            "taker_buy_volume": float(w["taker_buy_volume"].sum())}


def _same(a: dict, b, keys=("high", "low", "close"), rtol=1e-9) -> bool:
    return all(np.isclose(a[k], float(b[k]), rtol=rtol, atol=0) for k in keys)


def repair_bars(store: Store, cases: list[tuple[str, int]], minutes, bar: str = "4h", reason: str = "", log_each: bool = True) -> dict:
    """cases: (instrument, bar close ns). minutes(symbol, date 'YYYY-MM-DD') -> (1-minute rows of that UTC day, name
    of the source). Missing bars are filled and disagreeing bars corrected from complete minute data (written to
    binance_repair); bars the minutes agree with are left as stored. Counts by outcome."""
    bar_ns = BAR_NS[bar]; out = {"confirmed": 0, "filled": 0, "corrected": 0, "unresolved": 0}
    # repairs are stored, like the archive, under the symbol (an earlier listing's rows too: relistings.csv maps them)
    cases = sorted(set((i.split("@")[0], int(t)) for i, t in cases))
    stored = effective(store, "bars", bar, sorted({i for i, _ in cases}), relist=False)
    stored = stored.set_index(["instrument", "time"]) if len(stored) else stored
    cache, rows = {}, []
    for ins, t in cases:
        sym = ins.split(":")[-1]; day = f"{pd.Timestamp(t - bar_ns, tz='UTC'):%Y-%m-%d}"
        if (sym, day) not in cache:
            cache[(sym, day)] = minutes(sym, day)
        m, src = cache[(sym, day)]
        mb = minute_bar(m, t, bar_ns) if m is not None and len(m) else None
        old = stored.loc[(ins, t)] if len(stored) and (ins, t) in stored.index else None
        if mb is None:
            action = "unresolved"
        elif old is None:
            action = "filled"
        elif _same(mb, old):
            action = "confirmed"
        else:
            action = "corrected"
        out[action] += 1
        if action in ("filled", "corrected"):
            rows.append(dict(mb, time=t, instrument=ins))
        if log_each and action != "confirmed":
            log(store, {"op": "bar", "instrument": ins, "time": iso(t), "action": action, "minutes": src, "reason": reason,
                        "stored_hlc": None if old is None else [float(old["high"]), float(old["low"]), float(old["close"])],
                        "minute_hlc": None if mb is None else [mb["high"], mb["low"], mb["close"]]})
    if rows:
        r = store.write(REPAIR, "bars", bar, pd.DataFrame(rows))
        out["written"] = r["added"]; out["conflicts_with_earlier_repairs"] = r["conflicts"]
    log(store, {"op": "bars_summary", "reason": reason, "cases": len(cases), **out})
    return out


def find_gaps(store: Store, bar: str = "4h", instruments=None) -> list[tuple[str, int]]:
    """Bars missing inside each listing's stored range (a relisted symbol's delisting gap is not one), returned under
    the symbol the rows are stored with."""
    bar_ns = BAR_NS[bar]
    d = effective(store, "bars", bar, instruments, columns=["time", "instrument"])
    d = d[d["instrument"].str.startswith("binance:perp:")]
    out = []
    for ins, g in d.groupby("instrument"):
        ts = np.sort(g["time"].to_numpy())
        full = np.arange(ts[0], ts[-1] + 1, bar_ns, dtype=np.int64)
        out += [(ins.split("@")[0], int(x)) for x in np.setdiff1d(full, ts)]
    return out


def minutes_source(archive_minutes, rest_minutes):
    """minutes(symbol, day) trying the archive's daily 1-minute file first, then the REST API."""
    def f(sym, day):
        m = archive_minutes(sym, day)
        if m is not None and len(m) >= 1440:
            return m, "archive_1m"
        r = rest_minutes(sym, day)
        if r is not None and len(r) and (m is None or len(r) > len(m)):
            return r, "rest_1m"
        return (m, "archive_1m") if m is not None and len(m) else (None, "none")
    return f
