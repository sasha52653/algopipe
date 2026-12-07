"""Paper steps on the golden dataset (no network): decisions at each close equal the positions a backtest with later
data books for the next bar, missed runs are backfilled and marked, the replay check catches a changed decision, and
the ledger is the backtest's measured rows since the start."""
import copy, json, os, shutil, sys
import numpy as np, pandas as pd
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt import api
from bt.data.store import Store
from paper.step import Paper, extended, ts
from bt.data import panel as P

UNI = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 10}
TOP = {"schema": "strategy/1", "name": "rev", "bar": "4h", "universe": UNI, "signal": {"type": "expression", "expr": "-mom(bars=6)"},
       "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "weight": "equal", "hold_bars": 3, "min_names": 6}}
STOP = dict(copy.deepcopy(TOP), name="rev stop", risk=[{"rule": "stop", "side": "both", "pct": 0.02, "check": "close"}])
NS = lambda x: pd.Timestamp(x, tz="UTC").value


@pytest.fixture()
def paper(tmp_path, monkeypatch):
    monkeypatch.delenv("BT_GOVERNANCE", raising=False)
    root = tmp_path / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("models", "cache", "snapshots"))
    data = {k: v for k, v in MG.DATA.items() if k != "snapshot"}
    cfg = {"name": "t", "store": str(root), "state": str(tmp_path / "state"), "start": "2026-04-20 00:00", "warmup_days": 40, "keep_snapshots": 3,
           "data": data, "books": [{"name": "top", "strategy": TOP, "execution": MG.EXEC["research"]},
                                   {"name": "stop", "strategy": STOP, "execution": MG.EXEC["research"]}]}
    return Paper(cfg, log=lambda m: None)


def test_steps_log_decisions_backfill_missed_runs_and_replay(paper):
    r0 = paper.step(NS("2026-04-19 23:00"), sync=False)
    assert r0["decided"] == 0                                                 # before the start
    paper.step(NS("2026-04-20 00:05"), sync=False)
    paper.step(NS("2026-04-20 04:05"), sync=False)
    r = paper.step(NS("2026-04-20 16:10"), sync=False)                        # 08:00 and 12:00 were missed
    assert r["mismatches"] == 0 and not r["notes"]
    d = paper.decisions()
    top = [x for x in d if x["book"] == "top"]
    assert [x["t"] for x in top] == ["2026-04-20 00:00", "2026-04-20 04:00", "2026-04-20 08:00", "2026-04-20 12:00", "2026-04-20 16:00"]
    assert [x["mode"] for x in top] == ["live", "live", "backfilled", "backfilled", "live"]
    led = pd.read_csv(os.path.join(paper.dir, "ledger", "top.csv"))
    assert led["time"].tolist() == ["2026-04-20 04:00", "2026-04-20 08:00", "2026-04-20 12:00", "2026-04-20 16:00"]
    assert len([f for f in os.listdir(os.path.join(paper.store.root, "snapshots")) if f.endswith(".json")]) == 3   # pruned
    s = json.load(open(os.path.join(paper.dir, "summary.json")))
    assert s["books"]["top"]["bars"] == 4 and "| top | 4 |" in open(os.path.join(paper.dir, "README.md")).read()


def test_a_decision_is_the_position_held_over_the_next_bar(paper):
    paper.step(NS("2026-04-20 00:05"), sync=False); paper.step(NS("2026-04-21 00:05"), sync=False)
    d = {(x["book"], x["t"]): x["weights"] for x in paper.decisions()}
    ds = dict(paper.cfg["data"], snapshot=paper.decisions()[-1]["snapshot"], **{"from": "2026-03-10 00:00", "to": "2026-05-01 00:00"})
    for name, s in (("top", TOP), ("stop", STOP)):                              # a backtest that sees later data books the same positions
        out = api.backtest(s, ds, MG.EXEC["research"], paper.store, "2026-04-20 04:00", "2026-04-25 00:00")
        pos = out["ledger"].positions; pos = pos[pos["weight"].abs() > 1e-9]
        for t in ("2026-04-20 00:00", "2026-04-20 12:00", "2026-04-20 20:00"):
            g = pos[pos["time"] == NS(t) + 4 * 3600 * 10**9]
            want = dict(zip(g["instrument"], g["weight"]))
            got = d[(name, t)]
            assert want.keys() == got.keys() and all(abs(want[k] - got[k]) < 1e-9 for k in want), (name, t)
    assert any(d[("top", t)] for t in ("2026-04-20 00:00", "2026-04-20 12:00"))


def test_the_replay_check_catches_a_changed_decision(paper):
    paper.step(NS("2026-04-20 00:05"), sync=False)
    rows = paper.decisions(); rows[0]["weights"] = {"hl:perp:ETH": 0.5}
    with open(paper.p_dec, "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in rows))
    r = paper.step(NS("2026-04-20 04:05"), sync=False)
    assert r["mismatches"] == 1 and "replay" in r["notes"][0]
    assert json.load(open(os.path.join(paper.dir, "ALERT.json")))["notes"]
    rows = paper.decisions(); rows[0]["code"] = "older"
    with open(paper.p_dec, "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in rows))
    r = paper.step(NS("2026-04-20 08:05"), sync=False)                        # made by earlier code: listed, not an alert
    assert r["mismatches"] == 0 and r["by_earlier_code"] == 1 and not os.path.exists(os.path.join(paper.dir, "ALERT.json"))


def test_the_added_bar_is_a_flat_copy(paper):
    paper.step(NS("2026-04-20 00:05"), sync=False)
    pn = P.build(Store(paper.store.root), dict(paper.cfg["data"], snapshot=paper.decisions()[-1]["snapshot"]))
    e = extended(pn)
    assert len(e.times) == len(pn.times) + 1 and e.times[-1] - e.times[-2] == 4 * 3600 * 10**9
    assert np.array_equal(e["close"][-1], pn["close"][-1], equal_nan=True)


def test_a_panel_row_reads_the_same_with_later_data_loaded(paper):
    """Prefix invariance: every field at or before bar T is the same whether the panel ends at T or later (a fill that
    looks forward, like funding between settlements decided from the next settlement, would differ at the live edge)."""
    paper.step(NS("2026-04-20 00:05"), sync=False)
    sid = paper.decisions()[-1]["snapshot"]; st = Store(paper.store.root)
    full = P.build(st, dict(paper.cfg["data"], snapshot=sid, **{"from": "2026-03-01 00:00", "to": "2026-05-20 00:00"}))
    for T in ("2026-04-10 04:00", "2026-04-20 00:00", "2026-04-20 12:00"):
        cut = P.build(st, dict(paper.cfg["data"], snapshot=sid, **{"from": "2026-03-01 00:00", "to": T}))
        n = len(cut.times); assert full.times[n - 1] == NS(T)
        for k, v in cut.fields.items():
            a, b = v, full.fields[k][:n]
            if a.dtype.kind == "f":
                assert np.array_equal(a, b[:, [full.instruments.index(i) for i in cut.instruments]], equal_nan=True), (k, T)


def test_funding_between_settlements_is_zero_at_the_live_edge():
    times = np.arange(10, dtype=np.int64) * 4 * 3600 * 10**9
    df = pd.DataFrame({"instrument": ["a", "a"], "time": [times[2], times[4]], "rate": [0.001, 0.002]})   # 8h settlements
    f = P._funding(df, times, ["a"], 4 * 3600 * 10**9)[:, 0]
    assert np.isnan(f[:2]).all() and f[2] == 0.001 and f[3] == 0.0 and f[4] == 0.002
    assert (f[5:] == 0.0).all()                                               # within a day of the last payment: nothing due
    long = np.arange(20, dtype=np.int64) * 4 * 3600 * 10**9
    g = P._funding(df, long, ["a"], 4 * 3600 * 10**9)[:, 0]
    assert (g[5:11] == 0.0).all() and np.isnan(g[11:]).all()                  # more than a day without one: missing


def test_an_enrolled_strategy_is_paper_traded_from_its_enrollment(paper, tmp_path):
    d = tmp_path / "enroll"; d.mkdir(); paper.cfg["enroll"] = str(d)
    e = {"name": "c#7", "campaign": "c", "n": 7, "enrolled_at": "2026-04-20 09:30", "strategy": dict(TOP, name="enrolled"),
         "execution": MG.EXEC["research"], "data": {k: v for k, v in MG.DATA.items() if k not in ("snapshot", "from", "to")}}
    (d / "c-7.json").write_text(json.dumps(e))
    m = dict(e, name="c#8", strategy=dict(TOP, signal={"type": "model", "model_id": "x"})); (d / "c-8.json").write_text(json.dumps(m))
    m9 = dict(e, name="c#9", strategy=dict(TOP, signal={"type": "model", "model_spec": {}}), freeze_error="ValueError: ridge")
    (d / "c-9.json").write_text(json.dumps(m9))
    r = paper.step(NS("2026-04-20 16:05"), sync=False)
    got = [x for x in paper.decisions() if x["book"] == "c#7"]
    assert [x["t"] for x in got] == ["2026-04-20 12:00", "2026-04-20 16:00"]    # from the first close after enrollment
    assert any("c#8" in n and "is not in" in n for n in r["skipped"]) and "Enrolled but not paper traded" in open(os.path.join(paper.dir, "README.md")).read()
    assert any("c#9" in n and "frozen bundle" in n and "ridge" in n for n in r["skipped"])
    r2 = paper.step(NS("2026-04-20 17:05"), sync=False)                          # nothing due between 4h closes
    assert r2["decided"] == 0


def test_max_drawdown_counts_from_the_starting_equity(paper):
    paper.step(NS("2026-04-20 00:05"), sync=False); paper.step(NS("2026-04-20 16:10"), sync=False)
    s = json.load(open(os.path.join(paper.dir, "summary.json")))["books"]["top"]
    led = pd.read_csv(os.path.join(paper.dir, "ledger", "top.csv"))
    eq = np.r_[0.0, led["net"].cumsum().to_numpy()]
    assert abs(s["maxdd_pct"] - round(100 * float((np.maximum.accumulate(eq) - eq).max()), 2)) < 1e-9
    assert s["maxdd_pct"] >= -min(0.0, s["net_pct"]) - 1e-9


def enroll(d, name, n, **kw):
    e = {"name": name, "campaign": "c", "n": n, "enrolled_at": "2026-04-20 00:00", "strategy": dict(TOP, name=name),
         "execution": MG.EXEC["research"], "data": {k: v for k, v in MG.DATA.items() if k not in ("snapshot", "from", "to")}, **kw}
    (d / f"c-{n}.json").write_text(json.dumps(e))


def test_groups_and_probation(paper, tmp_path):
    d = tmp_path / "enroll"; d.mkdir(); paper.cfg["enroll"] = str(d)
    paper.cfg["probation"] = {"min_days": 3, "drop_t": 100.0, "promote_days": 1000}       # everything on probation is dropped after 3 days
    g = {"name": "c-book"}
    enroll(d, "c#1", 1, group=dict(g, weight=0.6), probation=True, own_validation=False)
    enroll(d, "c#2", 2, group=dict(g, weight=0.4), probation=True, own_validation=True)
    b2 = dict(TOP, name="other", signal={"type": "expression", "expr": "mom(bars=6)"})
    enroll(d, "c#3", 3, probation=True, own_validation=True); json.dump(dict(json.load(open(d / "c-3.json")), strategy=b2), open(d / "c-3.json", "w"))
    paper.step(NS("2026-04-21 00:05"), sync=False)
    s = json.load(open(os.path.join(paper.dir, "summary.json")))
    assert s["groups"]["c-book"]["members"] == {"c#1": 0.6, "c#2": 0.4} and s["groups"]["c-book"]["status"] == "on probation"
    l1 = pd.read_csv(os.path.join(paper.dir, "ledger", "c#1.csv")); l2 = pd.read_csv(os.path.join(paper.dir, "ledger", "c#2.csv"))
    assert abs(s["groups"]["c-book"]["net_pct"] - 100 * (0.6 * l1["net"].sum() + 0.4 * l2["net"].sum())) < 0.011
    assert set(s["probation"]) == {"c#2", "c#3"} and "Probation" in open(os.path.join(paper.dir, "README.md")).read()
    paper.step(NS("2026-04-24 00:05"), sync=False)                               # four days: past min_days, t below the (absurd) bar
    st = json.load(open(os.path.join(paper.dir, "probation.json")))
    assert st["c-book"]["status"] == "dropped" and st["c#1"]["with"] == "c-book" and st["c#3"]["status"] == "dropped"
    n = len(paper.decisions())
    r = paper.step(NS("2026-04-24 04:05"), sync=False)                            # dropped books are no longer traded; the config's books go on
    new = paper.decisions()[n:]
    assert {x["book"] for x in new} == {"top", "stop"}
    s = json.load(open(os.path.join(paper.dir, "summary.json")))
    assert s["groups"]["c-book"]["status"] == "dropped" and s["books"]["c#1"]["positions_now"] == 0


def test_daily_books_trade_on_days_built_from_4h_bars(paper, tmp_path):
    d = tmp_path / "enroll"; d.mkdir(); paper.cfg["enroll"] = str(d); paper.cfg["bars"] = ["4h", "1d"]
    day = dict(TOP, name="daily", bar="1d"); day["portfolio"] = dict(day["portfolio"], hold_bars=1)
    data = {k: v for k, v in MG.DATA.items() if k not in ("snapshot", "from", "to")}
    e = {"name": "c#5", "campaign": "c", "n": 5, "enrolled_at": "2026-04-20 00:00", "strategy": day, "execution": MG.EXEC["research"], "data": dict(data, bar="1d")}
    (d / "c-5.json").write_text(json.dumps(e))
    paper.step(NS("2026-04-22 20:05"), sync=False)                              # mid-day: the day in progress is not written short
    got = [x for x in paper.decisions() if x["book"] == "c#5"]
    assert [x["t"] for x in got] == ["2026-04-20 00:00", "2026-04-21 00:00", "2026-04-22 00:00"] and got[-1]["weights"]
    days = paper.store.read(paper.store.files("hyperliquid_from_4h", "bars", "1d"))
    assert days["time"].max() == NS("2026-04-23 00:00") or days["time"].max() <= NS("2026-05-31 00:00")   # the golden store holds later 4h bars too
    led = pd.read_csv(os.path.join(paper.dir, "ledger", "c#5.csv"))
    assert led["time"].tolist() == ["2026-04-21 00:00", "2026-04-22 00:00"]
