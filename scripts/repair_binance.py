"""Repair the research store's Binance data and cut a new snapshot (see src/bt/data/repair.py for the rules).

  python3 scripts/repair_binance.py --store ~/algopipe-research/btstore --crosscheck research/data_crosscheck_2026-12-01.json \
      --month 2026-11 --snapshot research-2026-12-01

1. relisted symbols: listing boundaries from gaps of 7+ days without trading and from the first bar the exchange
   serves now, declared in meta/relistings.csv
2. the month: the archive's monthly funding file, and its daily bar files for the days the store lacks (bars, spot,
   premium), into binance_archive
3. bars the cross-check found disagreeing with the exchange, and every bar at 2023-11-10 16:00, checked against their
   1-minute bars; disagreeing ones corrected (binance_repair)
4. bars missing inside a listing's range, filled from complete 1-minute data (binance_repair)
5. a snapshot of the result
Every step is logged in meta/repairs.jsonl; nothing already stored is edited."""
import argparse, concurrent.futures as cf, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from bt.data.store import Store
from bt.data import repair as RP, snapshot as snap
from bt.data.adapters import binance_archive as BA, binance_api as API
from bt.util import BAR_NS

ap = argparse.ArgumentParser(); ap.add_argument("--store", required=True); ap.add_argument("--crosscheck", required=True)
ap.add_argument("--month", required=True); ap.add_argument("--snapshot", required=True); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--steps", default="1,2,3,4,5", help="steps to run (each can be rerun: stored rows are never added twice)")
a = ap.parse_args(); st = Store(os.path.expanduser(a.store)); H4 = BAR_NS["4h"]; out = {}; steps = set(a.steps.split(","))
say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

# 1 relistings -------------------------------------------------------------------------------------------------------
info = API.exchange_info() if "1" in steps or "2" in steps else {}
perps = sorted({i for i in st.read(st.files(RP.ARCHIVE, "bars", "4h"), columns=["instrument"])["instrument"].unique() if i.startswith("binance:perp:")})
syms = [i.split(":")[-1] for i in perps if i.split(":")[-1] in info]
if "1" in steps:
  with cf.ThreadPoolExecutor(4) as ex:
    first = dict(zip(syms, ex.map(API.first_bar, syms)))
  exchange_first = {f"binance:perp:{s}": t for s, t in first.items() if t}
  say(f"first bars at the exchange: {len(exchange_first)} of {len(perps)} instruments")
_day = {}
def traded(sym, day):                                            # minutes with volume: a file of zero-volume minutes is no trading
    if (sym, day) not in _day:
        m = BA.minutes(sym, day); _day[(sym, day)] = bool(len(m) and (m["volume"] > 0).any())
    return _day[(sym, day)]
if "1" in steps:
  rows = RP.find_relistings(st, exchange_first, min_gap_days=7, traded=traded)
  tab = RP.write_relistings(st, rows)
  out["relistings"] = rows; say(f"relistings: {len(rows)} boundaries, {tab['instrument'].nunique()} symbols")
rows = RP.load_relistings(st).to_dict("records")

# 2 the month ------------------------------------------------------------------------------------------------------------
m0 = pd.Timestamp(a.month + "-01", tz="UTC"); m1 = m0 + pd.offsets.MonthBegin(1)
fund_syms = sorted({i.split(":")[-1] for i in perps if "@" not in i})
if "2" in steps:
  r = BA.sync(st, ["funding"], "4h", fund_syms, [a.month], workers=a.workers, log=lambda *x: None)
  out["funding_month"] = r["funding"]; RP.log(st, {"op": "archive_sync", "table": "funding", "month": a.month, **r["funding"]}); say("funding", r)
for table, kind in ((("bars", "perp"), ("spot", "spot"), ("premium", "premium")) if "2" in steps else ()):
    last = st.last_times(RP.ARCHIVE, table, "4h", lookback=2)
    names = sorted({i.split(":")[-1] for i in last})
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(m0, m1 - pd.Timedelta(days=1), freq="D")]
    jobs = [(s, d) for s in names for d in days if last.get(f"binance:{'spot' if kind == 'spot' else 'perp'}:{s}", 0) < pd.Timestamp(d, tz="UTC").value + 86400 * 10**9]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        parts = [x for x in ex.map(lambda j: BA.klines_daily(kind, j[0], "4h", j[1]), jobs) if len(x)]
    res = st.write(RP.ARCHIVE, table, "4h", pd.concat(parts, ignore_index=True)) if parts else {"added": 0, "conflicts": 0, "files": 0}
    res = dict(res, day_files=len(parts), requested=len(jobs)); out[f"{table}_daily"] = res
    RP.log(st, {"op": "archive_sync", "table": table, "month": a.month, "daily": True, **res}); say(table, res)

# 3 and 4: bars from 1-minute data -------------------------------------------------------------------------------------
def rest_minutes(sym, day):
    t0 = pd.Timestamp(day, tz="UTC").value // 10**6
    return API.klines(sym, "1m", t0, t0 + 86400 * 1000 - 1)
minutes = RP.minutes_source(BA.minutes, rest_minutes)
cx = json.load(open(a.crosscheck))
T = pd.Timestamp("2023-11-10 16:00", tz="UTC").value
at_T = st.read([f for f in st.files(RP.ARCHIVE, "bars", "4h") if f.endswith("2023-11.parquet")], columns=["time", "instrument"])
at_T = sorted(at_T.loc[(at_T["time"] == T) & at_T["instrument"].str.startswith("binance:perp:"), "instrument"])
cases = [(i, T) for i in at_T] + [(r["instrument"], pd.Timestamp(r["bar"], tz="UTC").value) for r in cx["other_differing_bars"] if "bar" in r]
if "3" in steps:
  out["checked_bars"] = RP.repair_bars(st, cases, minutes, reason="store bar differs from the exchange's 4h bar (cross-check 2026-12-01)")
  say("checked bars", out["checked_bars"])
if "4" in steps:
  gaps = RP.find_gaps(st)
  say(f"gaps inside listings: {len(gaps)} bars in {len({i for i, _ in gaps})} instruments")
  out["gaps"] = RP.repair_bars(st, gaps, minutes, reason="bar missing inside the listing's range")
  say("gaps", out["gaps"])

# 5 snapshot -------------------------------------------------------------------------------------------------------------
if "5" in steps:
  log = [json.loads(x) for x in open(os.path.join(st.root, "meta", "repairs.jsonl"))]
  n_c = sum(x.get("action") == "corrected" for x in log); n_f = sum(x.get("action") == "filled" for x in log)
  man = snap.create(st, a.snapshot, f"research store with Binance repairs: {len(rows)} relisting boundaries, {n_c} bars corrected and {n_f} filled "
                                    f"from 1-minute data, {a.month} funding and daily bars")
  out["snapshot"] = {"id": man["id"], "content_hash": man["content_hash"], "n_files": man["n_files"], "n_rows": man["n_rows"]}
print(json.dumps(out, default=str))
