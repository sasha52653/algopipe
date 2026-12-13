"""The pilot loop on the golden dataset with a scripted proposer: what the proposer may see, trial counting, the
family rule, repairs, budgets, governance, resume and the report."""
import copy, json, os, shutil, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt import registry as R
from bt.registry import GovernanceError
from bt.validation import governance as GV
from pilot import loop as LP, proposers as PR, report as RP, catalog

UNI = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 10}


def strat(expr, hold=3, name="s"):
    return {"schema": "strategy/1", "name": name, "bar": "4h", "universe": dict(UNI), "signal": {"type": "expression", "expr": expr},
            "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "weight": "equal", "hold_bars": hold, "min_names": 6}}


A, B, C = strat("-mom(bars=6)", name="A"), strat("-mom(bars=12)", name="B same family"), strat("rank(vsurge()) - rank(funding_ann(bars=18))", 6, "C")


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    root = tmp_path / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("models", "cache"))
    runs = str(tmp_path / "runs"); monkeypatch.setenv("BT_GOVERNANCE", runs)
    c = {"name": "t", "campaign": "t", "store": str(root), "runs": runs, "out": str(tmp_path / "out"), "budget": {"proposals": 6, "usd": 1.0},
         "data": {"g": dict(MG.DATA, to="2026-05-05 00:00"), "gh": dict(MG.DATA)}, "execution": copy.deepcopy(MG.EXEC["research"]),
         "dev": {"data": "g", "from": "2026-03-12 00:00", "to": "2026-04-15 00:00"},
         "gate": "net > -1000",
         "validation": {"gate": "all(validation, net > -1000)", "windows": [{"name": "v1", "data": "g", "from": "2026-04-15 00:00", "to": "2026-05-05 00:00"}]},
         "holdout": {"windows": [{"name": "h1", "data": "gh", "from": "2026-05-05 00:00", "to": "2026-05-30 00:00"}]},
         "robustness": [{"delay_bars": 1}], "pass": "all(confirm, net > -1000) and robust(delay_bars=1).net > -1000 and dsr >= 0",
         "min_lead_days": 0}                                         # the golden data spans three months
    GV.Vault(runs).reserve("hyperliquid", "2026-05-05 00:00", None, "holdout")
    return LP.load_config(c)


class Seen(PR.ScriptedProposer):
    def propose(self, history, check):
        self.seen = getattr(self, "seen", []) + [copy.deepcopy(history)]
        return super().propose(history, check)


def test_loop_visibility_trials_family_and_dedupe(cfg):
    p = Seen([A, "answer is not valid JSON: x", dict(A, name="A again"), B, C])
    cfg = dict(cfg, budget={"proposals": 5, "usd": 1.0})
    pl = LP.Pilot(cfg, p, log=lambda m: None)
    r = pl.run()
    rows = pl.rows
    assert [x["status"] for x in rows] == ["ok", "invalid", "invalid", "ok", "ok"] and r["stop"].startswith("proposal budget")
    assert "identical to strategy #1" in rows[2]["error"]
    assert rows[0]["validation"] == "passed" and rows[0]["holdout"] and rows[4]["holdout"] and "validation" not in rows[3]   # one validation per family
    assert "already validated" in rows[3]["stage"] and rows[0]["family"] == rows[3]["family"]
    # what the proposer saw: only the whitelisted keys, of validation only the word, never a holdout result
    for hist in p.seen:
        for h in hist:
            assert set(h) <= set(LP.VISIBLE) and "holdout" not in h and "validation_metrics" not in h
    h1, v1 = rows[0]["holdout"]["windows"]["h1"], rows[0]["validation_metrics"]["v1"]
    for text in p.prompts:
        rest = text.replace(f"{rows[0]['dev']['sharpe']:.2f}", "")
        assert "h1" not in text and f"{h1['sharpe']:.2f}" not in rest and f"{v1['sharpe']:.2f}" not in rest
    # trials: each distinct configuration run once is one trial of the campaign; the validation used the planned budget
    tr = R.Registry(cfg["runs"]).trials_union(R.family_ids(A), "t")
    assert tr["campaign"] == 3 and tr["this_strategy_family"] == 2
    assert rows[0]["holdout"]["dsr"]["trials"] >= cfg["budget"]["proposals"]
    assert rows[0]["holdout"]["verdict"] in ("pass", "fail") and rows[0]["holdout"]["windows"].keys() == {"dev", "h1"}
    assert rows[0]["success"] == (rows[0]["holdout"]["verdict"] == "pass")
    # the holdout judgement recorded its vault releases, one per reservation, consumed by the validation
    v = GV.Vault(cfg["runs"]).list()
    assert len(v["releases"]) == 2 and all(r["used_by"] for r in v["releases"]) and "final judgement" in v["releases"][0]["note"]


def test_budget_stop_and_resume(cfg):
    cfg = dict(cfg, budget={"proposals": 6, "usd": 0.025})
    pl = LP.Pilot(cfg, PR.ScriptedProposer([A, C, B, strat("-mom(bars=24)")]), log=lambda m: None)
    r = pl.run()
    assert r["proposals"] == 3 and r["stop"].startswith("dollar budget")
    more = LP.Pilot(dict(cfg, budget={"proposals": 4, "usd": 1.0}), PR.ScriptedProposer([strat("-res(bars=6)")]), log=lambda m: None)
    assert len(more.rows) == 3 and abs(more.spent - 0.03) < 1e-9
    more.run()
    assert [x["n"] for x in more.rows] == [1, 2, 3, 4]


def test_invalid_in_a_row_stops(cfg):
    pl = LP.Pilot(cfg, PR.ScriptedProposer(["bad"] * 6), log=lambda m: None)
    assert pl.run(max_invalid_in_a_row=3)["stop"].startswith("3 invalid")


def test_checks_refuse_what_does_not_carry_over(cfg):
    pl = LP.Pilot(cfg, None, log=lambda m: None)
    assert "include, exclude" in pl.check(dict(A, universe=dict(UNI, exclude=["hl:perp:ETH"])))
    assert "signal type" in pl.check(dict(A, signal={"type": "external", "scores_id": "x"}))
    assert "invalid" in pl.check({"schema": "strategy/1"})
    assert "backtest failed" in pl.check(strat("-mom(bars=6) + nosuch(bars=2)")) or "invalid" in pl.check(strat("-mom(bars=6) + nosuch(bars=2)"))


def test_holdout_required(cfg, tmp_path, monkeypatch):
    runs2 = str(tmp_path / "runs2"); monkeypatch.setenv("BT_GOVERNANCE", runs2)
    with pytest.raises(GovernanceError):
        LP.Pilot(dict(cfg, runs=runs2), PR.ScriptedProposer([A]), log=lambda m: None).run()
    late = dict(cfg, validation=dict(cfg["validation"], windows=[dict(cfg["validation"]["windows"][0], data="gh", to="2026-05-10 00:00")]))
    monkeypatch.setenv("BT_GOVERNANCE", cfg["runs"])
    with pytest.raises(ValueError):
        LP.Pilot(late, PR.ScriptedProposer([A]), log=lambda m: None).run()


def test_llm_proposer_repairs_once(cfg, monkeypatch):
    answers = iter(["not json at all", json.dumps({"hypothesis": "h", "differs_from_earlier": "d", "strategy": A})])
    monkeypatch.setattr(PR, "Client", lambda m: type("C", (), {"chat": lambda self, s, u: {"text": next(answers), "cost": 0.002, "prompt_tokens": 10,
                                                                                           "completion_tokens": 5, "seconds": 0.1}})())
    pl = LP.Pilot(dict(cfg, budget={"proposals": 1, "usd": 1}), PR.LLMProposer({"id": "x"}, "brief", 1), log=lambda m: None)
    pl.run()
    row = pl.rows[0]
    assert row["status"] == "ok" and row["repaired"] and row["calls"] == 2 and "not valid JSON" in row["errors"][0] and abs(row["cost"] - 0.004) < 1e-9
    assert len(open(os.path.join(cfg["out"], "calls.jsonl")).readlines()) == 2


def test_random_baseline_and_report(cfg):
    pl = LP.Pilot(dict(cfg, budget={"proposals": 4, "usd": 1}), PR.RandomProposer(3), log=lambda m: None)
    pl.run()
    assert all(r["status"] in ("ok", "invalid") for r in pl.rows) and any(r["status"] == "ok" for r in pl.rows)
    s = RP.summarize(cfg["out"])
    assert s["proposals"] == 4 and s["dev"]["valid"] >= 1 and s["validation"]["validated"] >= 1
    assert "# Pilot report" in RP.markdown([s, s])


def test_catalog_examples_and_prompt_fit():
    from bt import strategy as ST
    for e in catalog.EXAMPLES:
        ST.load(copy.deepcopy(e))
    sp = PR.system_prompt()
    assert len(sp) < 20000 and "top_bottom" in sp and "funding_ann" in sp and "{" in sp


def test_same_idea_by_returns_is_validated_once(cfg):
    a2 = strat("-mom(bars=6) * 2 + 0", name="A reworded")                       # other formula, other family, same positions
    assert R.family_id(a2) != R.family_id(A)
    p = Seen([A, a2, C])
    pl = LP.Pilot(dict(cfg, budget={"proposals": 3, "usd": 1.0}), p, log=lambda m: None)
    pl.run()
    r1, r2, r3 = pl.rows
    assert r1.get("validation") and "validation" not in r2 and "same idea as #1" in r2["stage"] and r2["nearest"][0] == "#1" and r2["nearest"][1] > 0.99
    assert r2["same_idea"] == ["#1"] and r3["nearest"][1] < 0.7
    assert any(h.get("nearest") for h in p.seen[-1])                            # the proposer sees the closest earlier strategy
    s = RP.summarize(cfg["out"])
    assert s["diversity"]["ideas"] == 2 and s["diversity"]["families"] == 3
    more = LP.Pilot(dict(cfg, budget={"proposals": 3, "usd": 1.0}), PR.ScriptedProposer([]), log=lambda m: None)
    assert list(more.daily.columns) == ["1", "2", "3"] and more.validated_n == {1, 3}         # resume keeps the returns


def test_report_first_n_and_overlap_between_arms(cfg):
    c1 = dict(cfg, budget={"proposals": 3, "usd": 1.0}, campaign="arm1", gate="net > 1000")
    LP.Pilot(c1, PR.ScriptedProposer([A, C, strat("-mom(bars=24)")]), log=lambda m: None).run()
    c2 = dict(cfg, budget={"proposals": 2, "usd": 1.0}, campaign="arm2", out=cfg["out"] + "2", gate="net > 1000")
    LP.Pilot(c2, PR.ScriptedProposer([strat("-mom(bars=6) * 2 + 0"), strat("-res(bars=12)")]), log=lambda m: None).run()
    assert RP.summarize(c1["out"], first=2)["proposals"] == 2 and list(RP.arm_daily(c1["out"], 2).columns) == ["1", "2"]
    dl = {"a": RP.arm_daily(c1["out"]), "b": RP.arm_daily(c2["out"])}
    sh = {"a": {"1": 1.0, "2": 0.5, "3": 0.2}, "b": {"1": 2.0, "2": 0.1}}
    ov = RP.overlap(dl, sh)
    assert ov["a"]["strategies"] == 3 and ov["b"]["strategies"] == 2
    assert ov["b"]["new_vs_others"] <= 0.5                                       # b's first strategy is a's first, reworded
    assert ov["_all"]["ideas"] <= 4 and ov["a"]["ideas_found"] >= 1
    assert "Overlap between arms" in RP.markdown([dict(RP.summarize(c1["out"]), _key="a"), dict(RP.summarize(c2["out"]), _key="b")], ov)


def ml_strat(model="ridge", params=None, cols=None, label=None, name="M", set=None):
    s = strat("0", name=name)
    fs = {"columns": cols or [["m", "mom", {"bars": 6}], ["r", "expr", {"expr": "-sum(lret, 3) / sigma"}]]}
    if set:
        fs = {"set": set, **({"columns": cols} if cols else {})}
    s["signal"] = {"type": "model", "model_spec": {"type": model, "params": params if params is not None else {"alpha": 1.0},
                                                   "features": fs,
                                                   "label": label or {"name": "fwd_ret", "bars": 6, "vol_scaled": True, "clip": 4}}}
    return s


ML = {"refit": {"every": "5d", "from": "2026-03-25 00:00"}, "seeds": [0], "min_train_rows": 50}


def test_model_strategies_train_walk_forward_and_validate(cfg):
    c = dict(cfg, ml=ML, budget={"proposals": 2, "usd": 1.0})
    p = Seen([ml_strat(), ml_strat(params={"alpha": 50.0}, name="M2")])
    pl = LP.Pilot(c, p, log=lambda m: None)
    pl.run()
    r1, r2 = pl.rows
    assert r1["status"] == "ok" and r1["validation"] in ("passed", "not passed") and "v1" in r1["validation_metrics"], r1.get("error")
    assert r1["validation"] == "not passed" or r1["holdout"]["windows"].keys() == {"dev", "h1"}
    ms = r1["strategy"]["signal"]["model_spec"]
    assert ms["train"] == [{"data": "g", "universe": {k: v for k, v in UNI.items() if k not in ("venue", "kind")}, "rows_to": c["dev"]["to"], "labels_to": c["dev"]["to"]}] and ms["seeds"] == [0]
    man = json.load(open(os.path.join(c["runs"], r1["dev_run"], "manifest.json")))
    assert man["inputs"]["signal_inputs"]["refit"]["from"] == ML["refit"]["from"] and man["inputs"]["window"]["from"] == ML["refit"]["from"]
    assert r1["family"] == r2["family"] and r1["config"] != r2["config"] and "family was already validated" in r2["stage"]
    assert "model ridge" in p.prompts[-1] and "m=mom(bars=6)" in p.prompts[-1]


@pytest.mark.parametrize("bad, msg", [({"params": {"alpha": -1}}, "alpha must be"), ({"params": {"n_estimators": 5}}, "not available"),
                                      ({"cols": [["x", "nosuch", {}]]}, "unknown feature"), ({"cols": [["x", "expr", {"expr": "mom(bars=6) +"}]]}, "formula is invalid"),
                                      ({"cols": [[f"c{i}", "mom", {"bars": 6}] for i in range(81)]}, "at most 80"),
                                      ({"set": "portable64", "cols": [[f"c{i}", "mom", {"bars": 6}] for i in range(17)]}, "at most 80 columns in all"),
                                      ({"set": "nosuch"}, "feature set must be"), ({"label": {"name": "resid2_fwd", "bars": 18, "demean_within": {"feature": "sigma", "params": {"n": 5}}}}, "demean_within must be"),
                                      ({"label": {"name": "peek", "bars": 6}}, "label must be"), ({"label": {"name": "fwd_ret", "bars": 99}}, "label bars"),
                                      ({"model": "xgboost"}, "lightgbm or ridge")])
def test_model_menu_is_enforced(cfg, bad, msg):
    pl = LP.Pilot(dict(cfg, ml=ML), None, log=lambda m: None)
    assert msg in pl.check(ml_strat(**bad))


def test_a_feature_set_is_written_out_and_extra_training_data_is_added(cfg):
    c = dict(cfg, ml=dict(ML, train_extra=["g"]))
    pl = LP.Pilot(c, None, log=lambda m: None)
    s = ml_strat(set="portable64", label={"name": "resid2_fwd", "bars": 6, "vol_scaled": True, "clip": 4,
                                          "demean_within": {"feature": "vol_bucket", "params": {"n": 5}}})
    assert pl.check(s) is None
    f = pl.ml_fill(s)["signal"]["model_spec"]
    assert len(f["features"]["columns"]) == 64 and "set" not in f["features"]
    assert [t["data"] for t in f["train"]] == [pl.dk, "g"] and all(t["rows_to"] == c["dev"]["to"] for t in f["train"])


def test_model_strategies_need_ml_enabled(cfg):
    assert "signal type must be one of" in LP.Pilot(cfg, None, log=lambda m: None).check(ml_strat())


def test_shipped_configs_load():
    """Every config in pilots/ loads; one with an ml block gives a refit block, a model scheme and the model reference."""
    import glob
    from pilot import catalog as CT
    root = os.path.join(os.path.dirname(__file__), "..", "..", "pilots")
    files = sorted(glob.glob(os.path.join(root, "*.json")))
    assert files
    for f in files:
        c0 = LP.load_config(f)
        assert "{n_max}" in c0["brief"]
        assert c0["bt_fingerprint"] == LP.bt_fingerprint(), f"{f} pins bt {c0['bt_fingerprint']}, the code is {LP.bt_fingerprint()}: bt changed (a new version needs a new pin)"
        LP.system_for(c0)
        from bt import execution as EX
        from bt.schemas import validate as SV
        from bt.validation import rules as RU
        EX.load(c0["execution"])
        for d in c0["data"].values():
            SV(d, "data")
        if os.path.basename(f).startswith("council_tf_"):
            LP.check_periods(c0)                                               # no development window on a judging one, 180 days of lead
        for c in LP.tf_configs(c0).values():
            assert c["validation"]["windows"] and LP.judge_windows(c)
            RU.parse(c["gate"]); RU.parse(c["validation"]["gate"])
            sc = LP.scheme(c); RU.parse(sc["pass"])
            if c.get("ml"):
                assert LP.ml_refit(c)["from"] == c["ml"]["refit"]["from"]
                assert LP.scheme_ml(c)["split"]["dev"]["from"] == c["ml"]["refit"]["from"]
                assert "Model signal" in CT.reference(c["ml"])


def test_horizon_profile_picks_the_horizon_a_signal_pays_at_after_costs():
    """A score that predicts the 6-bar return ranks the 72-bar return too, but a book of it nets most per year at 6."""
    import numpy as np
    from pilot.loop import ic_profile
    from pilot.proposers import horizon_text
    rng = np.random.default_rng(0); T, N = 3000, 40
    c = np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), 0))
    f6 = np.full_like(c, np.nan); f6[:-6] = np.log(c[6:]) - np.log(c[:-6])
    p = ic_profile(f6 + rng.normal(0, 0.05, (T, N)), c, np.ones((T, N), bool), np.ones(T, bool), cost=0.001)
    best = max(p, key=lambda h: p[h][4])
    assert best == 6 and p[1][3] > p[6][3] > p[72][3]                       # faster trading costs more
    line = horizon_text({"hold": 72, "ic": {str(k): v for k, v in p.items()}, "best": best, "cost_bps": 10.0})
    assert "best 6 bars" in line and "held 72 bars" in line
    for h in (1, 6):                                                        # the t after costs is below the t before them, and the other side pays costs too
        t, tn, tl = p[h][1], p[h][6], p[h][7]
        assert t > tn and tl < -tn and tl < -t
    free = ic_profile(f6 + rng.normal(0, 0.05, (T, N)), c, np.ones((T, N), bool), np.ones(T, bool), horizons=(6,), cost=0.0)[6]
    assert free[1] == free[6] == -free[7]                                   # without costs the three agree
    g = c.copy(); g[1500:, :5] = np.nan                                     # five coins stop trading: bars that held them still count, closed at the last price
    a = ic_profile(f6, g, np.isfinite(g), np.ones(T, bool), horizons=(6,), cost=0.001)[6]
    assert np.isfinite(a[2]) and a[1] is not None
    assert horizon_text({"hold": 3, "ic": {"1": [0.01, 1.0]}}) == ""        # older rows: rank IC only


def test_ic_profile_measures_what_a_book_earns_simple_returns():
    """Volatile coins with zero mean simple return: shorting them earns nothing, though their mean log return is
    negative (the -sigma^2/2 drag). The profile must not show that drag as profit."""
    import numpy as np
    from pilot.loop import ic_profile
    rng = np.random.default_rng(3); T, N = 4000, 40
    vol = np.where(np.arange(N) < N // 2, 0.002, 0.08)                        # half calm, half wild
    r = rng.choice([-1.0, 1.0], (T, N)) * vol                                 # simple returns of mean exactly zero per coin
    c = 100 * np.cumprod(1 + r, axis=0)
    x = np.broadcast_to(-vol + 1e-6 * np.arange(N), (T, N)).copy()           # long the calm, short the wild (no ties)
    p = ic_profile(x, c, np.ones((T, N), bool), np.ones(T, bool), horizons=(1,), cost=0.0, bars_per_year=365)
    assert abs(p[1][2]) < 15, p                                                # %/yr: noise, not the ~58%/yr the log drag would show
