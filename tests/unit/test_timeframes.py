"""One campaign, several timeframes: each strategy picks its bar and is judged on that bar's periods."""
import copy, json, os, shutil, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "golden"))
import make_golden as MG
from bt.data.store import Store
from bt.data import snapshot as snap
from pilot import loop as LP, proposers as PR
from test_pilot import cfg, strat, A  # noqa: F401

H = 3600 * 10**9
NS = lambda x: pd.Timestamp(x, tz="UTC").value


def hourly(root: str) -> dict:
    """1h bars made from the golden 4h bars (each 4h bar split into four flat hours), in a snapshot of their own."""
    st = Store(root); man = snap.load(st, MG.DATA["snapshot"])
    b = st.read([snap.frozen(st, man, r) for r in snap.select(man, "hyperliquid_api", "bars", "4h")], absolute=True)
    parts = []
    for k in range(4):
        x = b.copy(); x["time"] = b["time"] - k * H; x["avail_time"] = x["time"]
        for c in ("volume", "quote_volume", "taker_buy_volume", "trades"):
            x[c] = b[c] / 4
        x["open"] = x["close"] if k else b["open"]; x["high"] = np.maximum(x["open"], x["close"]); x["low"] = np.minimum(x["open"], x["close"])
        parts.append(x)
    st.write("hyperliquid_api", "bars", "1h", pd.concat(parts, ignore_index=True))
    snap.create(st, "golden-1h", "test: 1h bars")
    return dict(MG.DATA, bar="1h", snapshot="golden-1h")


def two_timeframes(c: dict) -> dict:
    d1 = hourly(c["store"])
    c = copy.deepcopy(c)
    c["data"].update(g1=dict(d1, to="2026-05-05 00:00"), gh1=d1)
    one = {k: c.pop(k) for k in ("dev", "validation", "holdout")}
    c["timeframes"] = {"4h": one,
                       "1h": {"dev": {"data": "g1", "from": "2026-03-12 00:00", "to": "2026-04-15 00:00"},
                              "validation": {"gate": "all(validation, net > -1000)", "windows": [{"name": "v1h", "data": "g1", "from": "2026-04-15 00:00", "to": "2026-05-05 00:00"}]},
                              "holdout": {"windows": [{"name": "h1h", "data": "gh1", "from": "2026-05-10 00:00", "to": "2026-05-30 00:00"}]}}}
    return c


def test_each_strategy_is_judged_on_its_own_timeframe(cfg):
    c = dict(two_timeframes(cfg), budget={"proposals": 3, "usd": 1.0})
    a1 = dict(copy.deepcopy(A), name="A hourly", bar="1h"); a1["portfolio"]["hold_bars"] = 12
    pl = LP.Pilot(c, PR.ScriptedProposer([A, a1, dict(A, name="A 15m", bar="15m")]), log=lambda m: None)
    pl.run()
    r4, r1, bad = pl.rows
    assert set(r4["holdout"]["windows"]) - {"dev"} == {"h1"} and set(r1["holdout"]["windows"]) - {"dev"} == {"h1h"}
    assert r1["validation_metrics"].keys() == {"v1h"} and r4["validation_metrics"].keys() == {"v1"}
    assert "nearest" not in r1 and not r1["same_idea"]                    # daily returns are compared within a timeframe
    assert bad["status"] == "invalid" and "bar must be 4h or 1h" in bad["error"]
    assert pl.T["1h"]["scheme"]["split"]["confirm"][0]["name"] == "h1h"
    from pilot import report as RP
    a = RP.summarize(c["out"])
    assert a["by_timeframe"]["1h"]["proposals"] == 1 and "| 1h | 1 |" in RP.markdown([a])


def test_timeframe_windows_must_read_their_bar_and_the_prompt_lists_them(cfg):
    c = two_timeframes(cfg)
    lines = LP.timeframe_lines(c)
    assert list(lines) == ["4h", "1h"] and "2026-03-12 to 2026-04-15" in lines["1h"]
    s = LP.system_for(c)
    assert "TIMEFRAMES" in s and '"bar": "4h|1h"' in s and "24 bars at 1h" in s
    bad = copy.deepcopy(c); bad["timeframes"]["1h"]["dev"]["data"] = "g"
    try:
        LP.tf_configs(bad); assert False
    except ValueError as e:
        assert "whose bar is 4h" in str(e)
    assert "TIMEFRAMES" not in LP.system_for(cfg)                       # one timeframe: the prompt as before


def test_search_map_counts_directions(cfg):
    from pilot import searchmap as SM
    c = dict(two_timeframes(cfg), budget={"proposals": 2, "usd": 1.0})
    a1 = dict(copy.deepcopy(A), name="A hourly", bar="1h")
    pl = LP.Pilot(c, PR.ScriptedProposer([A, a1]), log=lambda m: None)
    pl.run()
    t = SM.text(pl.rows, pl.bars, {"4h": ("cross-sectional", "timing basket"), "1h": ("cross-sectional",)}, {"4h": 570, "1h": 0})
    assert "- 4h [570 earlier]: 1 tried, 1 passed development" in t and "- 1h [0 earlier]: 1 tried" in t
    assert "- 4h timing basket: not tried yet" in t and "price trend / reversal: 2 tried" in t and "funding: not tried yet" in t
    assert SM.kind({"signal": {"type": "model"}}) == "learned model" and SM.groups({"signal": {"type": "expression", "expr": "funding_ann(bars=6)"}}) == ["funding"]


def test_a_development_window_may_not_overlap_any_timeframes_judging_windows(cfg):
    c = two_timeframes(cfg)
    LP.check_periods(c)
    bad = copy.deepcopy(c); bad["timeframes"]["1h"]["dev"]["to"] = "2026-04-20 00:00"     # into the 4h validation window v1
    try:
        LP.check_periods(bad); assert False
    except ValueError as e:
        assert "1h development window" in str(e) and "4h validation window v1" in str(e)
    import glob
    for f in sorted(glob.glob(os.path.join(HERE, "..", "..", "pilots", "council_tf_*.json"))):   # every shipped multi-timeframe config
        LP.check_periods(LP.load_config(f))


def test_judging_windows_need_the_longest_lookback_of_data_before_them(cfg):
    c = two_timeframes(cfg)
    c["data"]["g1"] = dict(c["data"]["g1"], **{"from": "2026-04-01 00:00"}); c["min_lead_days"] = 30   # 14 days before the 1h validation window
    try:
        LP.check_periods(c); assert False
    except ValueError as e:
        assert "v1h starts 14 days after its data" in str(e)


def test_a_timeframe_without_a_holdout_is_judged_once_on_its_validation_windows(cfg, monkeypatch, tmp_path):
    from bt import registry as R
    real = R.code_state
    monkeypatch.setattr(R, "code_state", lambda *a, **k: dict(real(*a, **k), dev=False))
    c = two_timeframes(cfg)
    c["timeframes"]["1h"]["holdout"] = {"windows": []}                       # validation is the final judgement on 1h
    c = dict(c, budget={"proposals": 1, "usd": 1.0}, paper_enroll=str(tmp_path / "enroll"))
    a1 = dict(copy.deepcopy(A), name="A hourly", bar="1h"); a1["portfolio"]["hold_bars"] = 12
    LP.check_periods(c)
    sub = LP.tf_configs(c)["1h"]
    assert LP.final_validation(sub) and LP.check_holdout(sub) == [] and LP.scheme(sub)["split"]["confirm"][0]["name"] == "v1h"
    pl = LP.Pilot(c, PR.ScriptedProposer([a1]), log=lambda m: None); pl.run()
    r = pl.rows[0]
    assert "validation_metrics" not in r and set(r["holdout"]["windows"]) - {"dev"} == {"v1h"}   # no separate validation runs
    assert r["validation"] == ("passed" if r["success"] else "not passed") and "final judgement" in r["stage"]
    if r["success"]:
        e = json.load(open(os.path.join(tmp_path, "enroll", "t-1.json")))
        assert e["strategy"]["bar"] == "1h" and e["data"]["bar"] == "1h" and "snapshot" not in e["data"]
    assert "no holdout (validation is the final judgement)" in LP.timeframe_lines(c)["1h"]


def test_a_reservation_can_hold_out_some_timeframes_only_and_be_ended(tmp_path):
    from bt.validation import governance as GV
    from bt.registry import GovernanceError
    runs = str(tmp_path / "runs"); os.makedirs(runs); V = GV.Vault(runs)
    r = V.reserve("binance", "2026-03-01", None, "1m holdout", bars=["1m"])
    w = lambda bar: [{"venue": "binance", "t0": NS("2026-01-01"), "t1": NS("2026-12-01"), "bar": bar}]
    assert V.touches(w("1m")) and not V.touches(w("4h")) and V.touches(w(None))       # a window without a bar always counts
    try:
        V.check(w("1m"), None); assert False
    except GovernanceError:
        pass
    V.check(w("4h"), None)
    old = V.reserve("binance", "2026-06-01", None, "an earlier holdout")
    V.end(old["id"], "2026-06-01", "retired: the period is now 4h/1h validation")
    assert not V.touches(w("4h")) and V.list()["reserved"][-1]["ended"]["note"].startswith("retired")
    try:
        V.end(old["id"], "2026-07-01", "again"); assert False
    except ValueError:
        pass


def test_a_strategy_is_judged_on_the_venue_it_names(cfg):
    c = dict(two_timeframes(cfg), judge_on_strategy_venue=True)
    c["timeframes"]["1h"]["holdout"] = {"windows": []}
    pl = LP.Pilot(c, None, log=lambda m: None)
    a1 = dict(copy.deepcopy(A), bar="1h"); a1["portfolio"]["hold_bars"] = 12
    assert pl.check(a1) is None and [w["name"] for w in pl.judged_on(a1)] == ["v1h"]
    bad = copy.deepcopy(a1); bad["universe"]["venue"] = "binance"
    assert "universe venue must be the exchange the strategy trades" in pl.check(bad)


def test_a_successful_model_is_frozen_enrolled_and_paper_traded(cfg, monkeypatch, tmp_path):
    from bt import registry as R
    from test_pilot import ml_strat, ML
    real = R.code_state
    monkeypatch.setattr(R, "code_state", lambda *a, **k: dict(real(*a, **k), dev=False))
    c = dict(cfg, ml=ML, budget={"proposals": 1, "usd": 1.0}, paper_enroll=str(tmp_path / "enroll"))
    c["holdout"] = {"windows": []}                                              # validation is the final judgement
    s = ml_strat(model="lightgbm", params={"n_estimators": 20, "num_leaves": 4, "min_child_samples": 100})
    pl = LP.Pilot(c, PR.ScriptedProposer([s]), log=lambda m: None); pl.run()
    r = pl.rows[0]
    assert r.get("success"), (r.get("stage"), r.get("holdout"), r.get("error"))
    e = json.load(open(os.path.join(tmp_path, "enroll", "t-1.json")))
    mid = e["strategy"]["signal"]["model_id"]
    assert os.path.isdir(os.path.join(cfg["store"], "models", mid)) and "freeze_error" not in e
    from bt import models
    from bt.data.store import Store
    b = models.load(Store(cfg["store"]), mid)
    assert b["trained_through"] == c["dev"]["to"] and len(b["boosters"]) == len(ML["seeds"])
    from paper.step import Paper                                                # and the paper step trades it
    e["enrolled_at"] = "2026-04-20 09:30"; json.dump(e, open(os.path.join(tmp_path, "enroll", "t-1.json"), "w"))
    ps = tmp_path / "pstore"; shutil.copytree(os.path.join(HERE, "..", "golden", "store"), ps, ignore=shutil.ignore_patterns("models", "cache", "snapshots"))
    pp = Paper({"name": "t", "store": str(ps), "state": str(tmp_path / "pstate"), "start": "2026-04-20 00:00", "warmup_days": 40,
                "data": {k: v for k, v in MG.DATA.items() if k != "snapshot"}, "books": [], "enroll": str(tmp_path / "enroll")}, log=lambda m: None)
    rr = pp.step(pd.Timestamp("2026-04-20 16:05", tz="UTC").value, sync=False)
    got = [x for x in pp.decisions() if x["book"] == "t#1"]
    assert not rr["skipped"] and [x["t"] for x in got] == ["2026-04-20 12:00", "2026-04-20 16:00"] and any(x["weights"] for x in got)


def test_an_added_column_named_like_one_of_the_sets_is_renamed(cfg):
    from test_pilot import ml_strat, ML
    pl = LP.Pilot(dict(cfg, ml=ML), None, log=lambda m: None)
    s = ml_strat(set="portable64", cols=[["mkt_volr", "mkt_volr", {}], ["mine", "mom", {"bars": 9}]])
    assert pl.check(s) is None
    names = [c[0] for c in pl.ml_fill(s)["signal"]["model_spec"]["features"]["columns"]]
    assert names.count("mkt_volr") == 1 and "mkt_volr_2" in names and len(names) == 66


def test_rows_carry_a_horizon_profile_and_the_map_shows_horizons(cfg):
    from pilot import searchmap as SM, proposers as PRP
    c = dict(cfg, budget={"proposals": 1, "usd": 1.0})
    pl = LP.Pilot(c, PR.ScriptedProposer([A]), log=lambda m: None); pl.run()
    r = pl.rows[0]
    assert r["horizon"]["hold"] == A["portfolio"]["hold_bars"] and set(r["horizon"]["ic"]) <= set(LP.IC_HORIZONS) and r["horizon"]["ic"]
    assert "horizon profile (a top/bottom-fifth book" in PRP.history_table(pl.rows) and r["horizon"]["best"] in r["horizon"]["ic"]
    t = SM.text(pl.rows, pl.bars, {"4h": ("cross-sectional", "learned model")}, {"4h": 0})
    assert "holding horizon" in t and "Under-tried directions" in t and "4h learned model 7-24 bars (0)" in t


def test_rows_are_compared_with_the_reference_and_checked_on_the_other_development_data(cfg):
    """A reference strategy is run once without a record; every row carries the paired comparison with it; a row that
    passes the gate is also run on dev.also and stays in development when that check fails. The proposers see all three
    (and the horizon profile) in the history."""
    from test_pilot import C
    B = strat("vsurge()", name="ref")
    c = copy.deepcopy(cfg); c["budget"] = {"proposals": 2, "usd": 1.0}
    c["reference"] = {"4h": dict(copy.deepcopy(B), name="the reference")}
    c["dev"]["also"] = [{"name": "same data again", "data": "g", "from": "2026-03-20 00:00", "to": "2026-04-15 00:00", "gate": "net > 1000"}]
    pl = LP.Pilot(c, PR.ScriptedProposer([A, C]), log=lambda m: None); pl.run()
    ref = pl.reference("4h")
    assert ref["name"] == "the reference" and os.path.exists(os.path.join(c["out"], "reference_4h.json")) and len(ref["daily"]) > 20
    from bt import registry as R
    assert R.family_id(LP.ST.load(copy.deepcopy(B))) not in {r["family"] for r in pl.rows}          # the reference is not a trial
    a = pl.rows[0]
    assert a["gate"] and not a["eligible"] and "holdout" not in a and "not the check on same data again" in a["stage"]
    assert a["also"]["same data again"]["ok"] is False and abs(a["vs_ref"]["corr"]) <= 1 and a["vs_ref"]["days"] > 20
    d = (pd.read_parquet(pl.p_daily)["1"].dropna() - ref["daily"]).dropna()
    assert abs(a["vs_ref"]["d_net"] - round(float(d.mean() * 365 * 100), 1)) < 1e-9
    t = PR.history_table([LP.visible(r) for r in pl.rows])
    assert "against the reference on the same days" in t and "same strategy on the other development data: same data again" in t
    assert "horizon profile (a top/bottom-fifth book" in t and ", t " in t
    rt = PR.reference_text(ref, "4h")
    assert "REFERENCE STRATEGY (4h): the reference" in rt and '"expr": "vsurge()"' in rt
    c2 = copy.deepcopy(c); c2["dev"]["also"][0]["gate"] = "net > -1000"; c2["out"] = c["out"] + "2"; c2["campaign"] = "t2"
    p2 = LP.Pilot(c2, PR.ScriptedProposer([dict(C, name="C other")]), log=lambda m: None); p2.step()
    assert p2.rows[0]["also"]["same data again"]["ok"] and "holdout" in p2.rows[0]


def test_an_also_window_may_not_overlap_a_judging_window(cfg):
    c = copy.deepcopy(cfg); c["dev"]["also"] = [{"name": "x", "data": "g", "from": "2026-04-01 00:00", "to": "2026-04-20 00:00"}]
    try:
        LP.check_periods(c); assert False
    except ValueError as e:
        assert "overlaps" in str(e)


def test_an_exact_copy_of_the_reference_is_refused(cfg):
    c = copy.deepcopy(cfg); c["budget"] = {"proposals": 1, "usd": 1.0}
    ref = strat("vsurge()", name="ref"); c["reference"] = {"4h": ref}
    pl = LP.Pilot(c, PR.ScriptedProposer([dict(copy.deepcopy(ref), name="a renamed copy")]), log=lambda m: None)
    assert "identical to the reference strategy" in pl.check(dict(copy.deepcopy(ref), name="a renamed copy"))
    assert pl.check(strat("-vsurge()", name="different")) is None


def test_a_pair_is_checked_against_the_data(cfg):
    c = copy.deepcopy(cfg)
    pl = LP.Pilot(c, PR.ScriptedProposer([]), log=lambda m: None)
    p = strat("vsurge()", name="pair"); p["portfolio"] = {"type": "pair", "join": "bn", "by_sign": True, "size": 1.0, "hold_bars": 3}
    assert "needs a tradable joined exchange" in pl.check(p)
    q = strat("vsurge()", name="x"); q["portfolio"] = {"type": "fixed_weights", "weights": {}}
    assert "or pair" in (pl.check(q) or "")


def test_the_other_data_check_resizes_the_book_needs_it_invested_and_skips_missing_inputs(cfg, monkeypatch):
    """The check on dev.also holds the same share of the other universe on each side, counts only when the book is
    invested there, and is skipped (said so) when the other data lack the signal's inputs."""
    c = copy.deepcopy(cfg); c["dev"]["also"] = [{"name": "other", "data": "g", "from": "2026-03-20 00:00", "to": "2026-04-15 00:00", "gate": "net > -1000"}]
    pl = LP.Pilot(c, PR.ScriptedProposer([]), log=lambda m: None); pl.use("4h")
    s = LP.ST.load(dict(copy.deepcopy(A), portfolio=dict(A["portfolio"], n_long=4, n_short=4, min_names=10)))
    s["universe"]["top_n_by_adv"] = 40
    names = {"main": 40.0, "g": 10.0}                                       # (both datasets are "g" here: told apart by window)
    monkeypatch.setattr(pl, "names", lambda s_, key, frm, to: names["g" if frm.startswith("2026-03-20") else "main"])
    s2, rs = pl.sized_for(s, "g", "2026-03-20 00:00", "2026-04-15 00:00")
    assert rs["ratio"] == 0.25 and s2["portfolio"]["n_long"] == 2 and s2["portfolio"]["n_short"] == 2 and s2["portfolio"]["min_names"] == 4
    assert s2["universe"]["top_n_by_adv"] == 10 and s["portfolio"]["n_long"] == 4                  # the original is untouched
    names["g"] = 38.0
    assert pl.sized_for(s, "g", "2026-03-20 00:00", "2026-04-15 00:00") == (s, None)               # a similar universe: as is
    names["g"] = 10.0
    r = pl.dev_also(s, main_exposure=1.0)["other"]
    assert r["resized"]["n_long"] == 2 and 0 < r["invested"] <= 1 and r["ok"] == (r["invested"] >= LP.ALSO_MIN_INVESTED)
    monkeypatch.setattr(LP, "ALSO_MIN_INVESTED", 1.01)                                           # never invested that much
    r = pl.dev_also(s, main_exposure=1.0)["other"]
    assert not r["ok"] and "could not form" in r["why"]
    assert pl.dev_also(s)["other"]["ok"]                                                          # without main_exposure: no such rule
    monkeypatch.setattr(pl, "inputs_missing", lambda s_, key: "its inputs are missing there")
    assert pl.dev_also(s)["other"] == {"ok": True, "skipped": "its inputs are missing there"}
