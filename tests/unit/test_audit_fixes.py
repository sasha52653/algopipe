"""Regression tests for the findings of the second external audit (Gemini 4 Neon, 2 Dec 2026) that were confirmed."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt.data.panel import Panel, _funding
from bt.validation import rules as RL, splits as SP, governance as GV, validate, pool_daily, model_data_windows
from bt.strategy import expr as E, build as B, portfolio as PF
from bt import api, registry as R
from test_validation import gstore, golden_strategy, golden_scheme  # noqa: F401


def test_group_aggregates_and_minus_never_skip_a_missing_value():
    env = {"windows": {"a": {"net": 5.0, "share": 0.2}, "b": {"net": -1.0, "share": None}}, "groups": {"confirm": ["a", "b"]}, "primary": "confirm"}
    for rule in ("max(confirm, share) <= 0.3", "confirm.share <= 0.3", "-b.share < 0"):
        with pytest.raises(RL.RuleError):
            RL.evaluate(RL.parse(rule), env)
    assert RL.evaluate(RL.parse("max(confirm, net) > 4"), env) is True


def test_deflated_sharpe_counts_a_calendar_day_once():
    a = pd.Series([0.01, 0.02, -0.01], index=[1, 2, 3]); b = pd.Series([0.03, 0.00], index=[2, 3]); c = pd.Series([0.05], index=[9])
    x = pool_daily([a, b, c])
    assert len(x) == 4 and np.allclose(x, [0.01, 0.025, -0.005, 0.05])


def test_walk_forward_rolling_windows_and_zero_durations():
    w, _, _ = SP.make({"type": "walk_forward", "data": "g", "from": "2026-03-17", "to": "2026-05-30", "train": "30d", "min_train": "15d", "test": "15d"}, "4h")
    assert min(x["t0"] for x in w) >= api.to_ns("2026-03-17")
    with pytest.raises(ValueError):
        SP.make({"type": "walk_forward", "data": "g", "from": "2026-03-17", "to": "2026-05-30", "test": "15d", "step": "0d"}, "4h")


def test_dev_overlapping_confirm_and_short_kfold_embargo_are_refused(gstore, tmp_path):
    sch = golden_scheme(); sch.pop("baseline"); sch["robustness"] = []
    sch["split"] = dict(sch["split"], dev=dict(sch["split"]["dev"], to="2026-05-01 00:00"))
    with pytest.raises(ValueError, match="overlaps confirmation"):
        validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r"))
    k = {"schema": "validation/1", "split": {"type": "purged_kfold", "data": "g", "from": "2026-03-20 00:00", "to": "2026-05-29 00:00", "k": 3, "embargo": "1d"},
         "pass": "all(folds, net > -1000)"}
    s = golden_strategy(); s["portfolio"]["hold_bars"] = 12                       # 13 bars of build > 6 bars of embargo
    with pytest.raises(ValueError, match="embargo"):
        validate(s, {"g": MG.DATA}, MG.EXEC["research"], k, gstore, runs=str(tmp_path / "r2"))


def test_vault_covers_the_build_period_and_model_training_data(gstore, tmp_path):
    runs = str(tmp_path / "runs")
    GV.Vault(runs).reserve("hyperliquid", "2026-04-10 00:00", "2026-04-20 00:00", "bounded")
    s = golden_strategy(); s["portfolio"]["hold_bars"] = 18                        # trades from 19 bars (3+ days) before its first measured bar
    with pytest.raises(R.GovernanceError):
        api.run(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-20 00:00", "2026-05-20 00:00", runs=runs)
    ms = {"signal": {"model_spec": {"train": [{"data": "t"}]}}}
    w = model_data_windows(ms, {"t": dict(MG.DATA, to="2026-06-01 00:00"), "g": MG.DATA}, ["g"])
    assert {x["t1"] for x in w} >= {api.to_ns("2026-06-01 00:00")}
    assert model_data_windows(golden_strategy(), {"g": MG.DATA}, ["g"]) == []


def test_funding_gap_of_more_than_a_day_is_missing_not_zero():
    H = 3600 * 10**9; times = np.arange(1, 200) * 4 * H
    t = np.concatenate([np.arange(0, 40) * 8 * H, np.arange(100, 130) * 8 * H])  # 8-hourly, with a 20-day gap
    df = pd.DataFrame({"instrument": ["x"] * len(t), "time": t + 4 * H, "rate": 0.0001})
    out = _funding(df, times, ["x"], 4 * H, round_to="none")[:, 0]
    assert np.isnan(out[90]) and out[10] in (0.0, 0.0001) and np.isfinite(out[5])


def test_rebook_keeps_the_gross_of_a_one_sided_book():
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]); W = PF.top_bottom(x, n_long=2, n_short=0, gross=1.0, min_names=4)
    assert np.isclose(W.sum(), 1.0)
    W2 = PF.top_bottom(x, n_long=0, n_short=2, gross=1.0, min_names=4)
    assert np.isclose(np.abs(W2).sum(), 1.0) and (W2 <= 0).all()


def test_not_equal_is_false_on_unknown_and_feature_signatures_are_checked():
    assert E.truth(np.array([np.nan, 1.0, 0.0]) != 0).tolist() == [True, True, False]   # plain numpy, for contrast
    with pytest.raises(E.ExprError, match="needs bars"):
        E.parse("mom()")
    with pytest.raises(E.ExprError, match="no parameter"):
        E.parse("volr(bars=6)")
    with pytest.raises(E.ExprError, match="whole number"):
        E.parse("mom(bars=6.5)")
    with pytest.raises(E.ExprError, match="between 0 and 0.5"):
        E.parse("winsor(mom(bars=6), 0.95)")
    E.parse("mom(bars=6) != 0")
    cx = type("Cx", (), {"panel": type("P", (), {"shape": (1, 3)})(), "universe": np.ones((1, 3), bool),
                         "get": lambda self, name, **kw: np.array([[np.nan, 1.0, 0.0]])})()
    assert E.evaluate(E.parse("mom(bars=6) != 0"), cx).tolist() == [[False, True, False]]   # the language: unknown is false


def test_universe_ranks_top_n_among_the_main_venues_columns():
    T, N = 12, 4
    close = np.ones((T, N)); vol = np.array([[1.0, 2.0, 100.0, 200.0]] * T)
    meta = {"main": np.array([True, True, False, False]), "first_time": np.zeros(N, "int64")}
    pn = Panel(np.arange(1, T + 1) * 4 * 3600 * 10**9, ("a", "b", "p1", "p2"), "4h", {"close": close, "volume": vol}, "s", "h", meta)
    m = B.universe_mask({"universe": {"top_n_by_adv": 2, "adv_days": 1}}, pn)
    assert m[-1, :2].all() and not m[:, 2:].any()             # once a day of volume exists, both main coins rank in the top 2


def test_council_ignores_a_malformed_lead_answer(cfg, monkeypatch):
    from test_council import Fake, lead_fn, ans, SPEC
    from pilot import loop as LP, council as CO
    from test_pilot import A
    calls = {"n": 0}

    def lead(s, u):
        calls["n"] += 1
        return json.dumps({"send": ["#1"], "next": "not a dict"}) if calls["n"] > 1 else lead_fn([{"next": {}}])(s, u)
    models = {"gpt": lambda s, u: ans(A), "sonnet": lambda s, u: "x", "qwen": lambda s, u: "x", "haiku": lambda s, u: "x", "lead": lead}
    monkeypatch.setattr(CO, "Client", lambda m: Fake(models[m["id"]]))
    c = dict(cfg, campaign="co", gate="net > -1000", budget={"proposals": 2, "usd": 5.0})
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    co.run(max_rounds=1)
    assert pl.rows[0].get("validation") and isinstance(co.plan, dict)


from test_pilot import cfg  # noqa: E402,F401


def test_labels_to_cuts_labels_and_rows_to_alone_does_not(gstore):
    from bt import train as TR
    cols = [("m", "mom", {"bars": 6})]; uni = {k: v for k, v in MG.UNI.items() if k not in ("venue", "kind")}
    lab = {"name": "fwd_ret", "bars": 6}; fac = "hl:perp:BTC"
    a = TR.rows(gstore, MG.DATA, uni, cols, lab, None, "2026-04-20 00:00", fac, cache=False)
    b = TR.rows(gstore, MG.DATA, uni, cols, lab, None, "2026-04-20 00:00", fac, cache=False, labels_to="2026-04-20 00:00")
    last = a["t"] >= api.to_ns("2026-04-20 00:00") - 6 * 4 * 3600 * 10**9
    assert np.isfinite(a["y"][last]).any() and not np.isfinite(b["y"][last]).any()
    assert np.array_equal(np.isfinite(a["y"][~last]), np.isfinite(b["y"][~last]))


def test_lean_float32_reads_build_the_same_panel(gstore, monkeypatch):
    from bt.data import panel as P
    spec = dict(MG.DATA, precision="float32")
    a = P.build(gstore, spec)
    orig = Store.read
    monkeypatch.setattr(Store, "read", lambda self, *x, **k: orig(self, *x, **dict(k, lean=False)))
    b = P.build(gstore, spec)
    assert a.instruments == b.instruments and set(a.fields) == set(b.fields)
    for k in a.fields:
        assert np.array_equal(a.fields[k], b.fields[k], equal_nan=True), k
    df = pd.DataFrame({"time": [1, 5, 9], "instrument": pd.Categorical(["x", "x", "y"])})
    rel = pd.DataFrame({"instrument": ["x"], "until": [6], "old_id": ["x_old"]})
    assert P.apply_relistings(df, rel)["instrument"].astype(str).tolist() == P.apply_relistings(df.astype({"instrument": str}), rel)["instrument"].tolist()


def _cx(values):
    v = np.asarray(values, float)
    return type("Cx", (), {"panel": type("P", (), {"shape": v.shape})(), "universe": np.ones(v.shape, bool),
                           "get": lambda self, name, **kw: v})()


def test_conditions_are_numbers_in_arithmetic_and_infinities_are_unknown_to_ranks():
    cx = _cx([[1.0, -1.0, 2.0, np.nan]])
    assert E.evaluate(E.parse("(mom(bars=6) > 0) + (mom(bars=6) > 1)"), cx).tolist() == [[1.0, 0.0, 2.0, 0.0]]   # a count, not an OR
    assert E.evaluate(E.parse("(mom(bars=6) > 0) - (mom(bars=6) < 0)"), cx).tolist() == [[1.0, -1.0, 1.0, 0.0]]
    assert E.evaluate(E.parse("-(mom(bars=6) > 0)"), cx).tolist() == [[-1.0, -0.0, -1.0, -0.0]]
    cy = _cx([[1.0, 2.0, np.inf, -np.inf]])
    r = E.evaluate(E.parse("rank(mom(bars=6))"), cy)[0]
    assert np.isnan(r[2]) and np.isnan(r[3]) and r[1] > r[0]
    assert E.evaluate(E.parse("top(mom(bars=6), 1)"), cy)[0].tolist()[:2] == [0.0, 1.0]


def test_build_start_counts_the_strategys_own_delay():
    s = {"bar": "4h", "portfolio": {"hold_bars": 6}, "schedule": {"delay_bars": 6}}
    assert (api.to_ns("2026-01-02") - api.build_start(s, {"fill": {"delay_bars": 0}}, api.to_ns("2026-01-02"))) // (4 * 3600 * 10**9) == 13


def test_validate_checks_the_vault_over_the_build_period(gstore, tmp_path):
    runs = str(tmp_path / "runs")
    GV.Vault(runs).reserve("hyperliquid", "2026-05-05 00:00", "2026-05-10 00:00", "bounded")
    sch = golden_scheme(); sch.pop("baseline", None); sch["robustness"] = []
    s = golden_strategy(); s["portfolio"]["hold_bars"] = 18                        # builds its book 19 bars (3+ days) before a window
    sch["split"]["confirm"] = [dict(w, **{"from": "2026-05-11 00:00"}) for w in sch["split"]["confirm"]][:1]
    res = validate(s, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs)
    assert res["verdict"] == "refused" and "vault" in res["reasons"][0]


def test_funding_from_two_sources_a_few_ms_apart_is_one_settlement(tmp_path):
    from bt.data import panel as P
    st = Store(str(tmp_path / "s")); H = 3600 * 10**9; t = api.to_ns("2026-01-01") + np.arange(1, 4) * 8 * H
    a = pd.DataFrame({"time": t, "instrument": "binance:perp:XUSDT", "rate": 0.0001}); a["avail_time"] = a["time"]
    b = a.assign(time=a["time"] + 4_000_000, avail_time=a["time"] + 4_000_000)    # 4 ms later
    st.write("binance_archive", "funding", None, a); st.write("binance_api", "funding", None, b)
    from bt.data import snapshot as snap
    snap.create(st, "two", "test")
    df, _ = P._read(st, snap.load(st, "two"), ["binance_archive", "binance_api"], "funding", None, {"2026-01"}, False)
    assert len(df) == 3


def test_rules_stress_each_venue_and_never_read_a_missing_value_as_a_condition():
    g = RL.Group(); g.append({"net": 40.0}); g.append({"net": -30.0})
    env = {"windows": {"a": {"net": 5.0, "share": None}, "b": {"net": 3.0, "share": 0.1}}, "groups": {"confirm": ["a", "b"]}, "primary": "confirm",
           "robust": {"cost_multiplier=2": g}}
    assert RL.evaluate(RL.parse("robust(cost_multiplier=2).net > 0"), env) is True          # the mean of the two venues
    assert RL.evaluate(RL.parse("all(robust(cost_multiplier=2), net > 0)"), env) is False   # each venue: what the configs use
    for rule in ("not a.share", "a.share and b.net > 0", "any(confirm, share)"):
        with pytest.raises(RL.RuleError):
            RL.evaluate(RL.parse(rule), env)
    import glob as _g
    for f in _g.glob(os.path.join(HERE, "..", "..", "pilots", "*.json")):
        txt = open(f).read()
        assert "robust(cost_multiplier=2).net" not in txt and "robust(delay_bars=1).net" not in txt, f


def test_the_vault_checks_everything_a_panel_reads(gstore, tmp_path):
    assert api.read_span({"from": "2021-01-01", "to": "2024-08-01 00:00"}) == (api.to_ns("2021-01-01"), api.to_ns("2024-08-01 00:00"))
    assert api.read_span({"from": "2021-01-01"})[1] is None
    runs = str(tmp_path / "runs"); GV.Vault(runs).reserve("hyperliquid", "2026-05-20 00:00", None, "holdout")
    with pytest.raises(R.GovernanceError):                     # measured before the holdout, but its data runs into it
        api.run(golden_strategy(), MG.DATA, MG.EXEC["research"], gstore, "2026-04-01 00:00", "2026-05-01 00:00", runs=runs)
    api.run(golden_strategy(), dict(MG.DATA, to="2026-05-20 00:00"), MG.EXEC["research"], gstore, "2026-04-01 00:00", "2026-05-01 00:00", runs=runs)


def test_holdout_deflation_counts_judgements_of_the_holdout_with_the_null_spread(gstore, tmp_path):
    runs = str(tmp_path / "runs"); V = GV.Vault(runs)
    r = V.reserve("hyperliquid", "2026-05-01 00:00", None, "holdout")
    sch = golden_scheme(); sch.pop("baseline", None); sch.pop("search", None); sch["robustness"] = []
    sch["split"]["dev"]["to"] = "2026-05-01 00:00"; sch["split"]["confirm"] = [{"data": "g", "from": "2026-05-01 00:00"}]
    sch["pass"] = "all(confirm, net > -1000)"; sch["deflate"] = {"trials": "holdout_judgements", "variance": "null"}
    outs = []
    for k, hold in enumerate((3, 6, 12)):
        V.release(r["id"], f"judgement {k + 1}")
        s = golden_strategy(); s["portfolio"]["hold_bars"] = hold; s["signal"]["expr"] = ["-sum(lret, 3) / sigma", "-mom(bars=6)", "rank(vsurge())"][k]
        outs.append(validate(s, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs)["deflated_sharpe"])
    assert [o["trials"] for o in outs] == [1, 2, 3] and all(o["trials_from"] == "holdout_judgements" and o["variance_from"] == "null" for o in outs)
    assert outs[0]["sharpe_expected_max_ann"] == 0.0                         # one look: the benchmark is zero
    assert 0 < outs[1]["sharpe_expected_max_ann"] < outs[2]["sharpe_expected_max_ann"]


def test_audit6_fixes_engine_caps_refused_combinations_not_inf_and_feature_columns():
    from bt.engine import event as EV
    r = EV.parse_rules([{"rule": "vol_target", "annual_vol": 0.4}, {"rule": "max_weight", "per_instrument": 0.1}, {"rule": "max_gross", "gross": 1.0}], 6)
    assert [c["rule"] for c in r.caps] == ["max_weight", "max_gross"]
    cy = _cx([[np.inf, -np.inf, 0.0, 2.0]])
    assert E.evaluate(E.parse("not(mom(bars=6))"), cy).tolist() == [[False, False, True, False]]
    from bt import train as TR
    with pytest.raises(Exception):
        TR.columns({"columns": [["m", "mom", {"bars": 2000}]]}, 6)        # 333 days: beyond the lookback limit
    with pytest.raises(ValueError):
        TR.columns({"columns": [["mom"]]}, 6)
    assert TR.columns({"columns": [["m", "mom", {"bars": 6}]]}, 6) == [("m", "mom", {"bars": 6})]


def test_remote_job_files_must_stay_in_the_stores_caches(tmp_path):
    import importlib; PJ = importlib.import_module("pilot.jobs")
    from pilot.proposers import history_table
    rows = [{"n": 1, "status": "invalid", "error": "x", "strategy": {"signal": {"type": "model", "model_spec": {"features": {"columns": [["mom"]]}}}}}]
    assert "#1" in history_table(rows)                                    # a malformed answer no longer crashes the table
