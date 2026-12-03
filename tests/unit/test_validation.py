"""Phase 4: rule language, splits, statistics, governance, and bt validate on the golden dataset."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt.data import scores as SC
from bt.validation import rules as RL, splits as SP, stats as STA, governance as GV, validate, apply_overrides, candidates
from bt.util import to_ns
from bt import registry as R


@pytest.fixture()
def gstore(tmp_path):
    root = tmp_path / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("models", "cache"))
    return Store(str(root))


ENV = {"windows": {"a": {"net": 10.0, "sharpe": 1.5}, "b": {"net": -2.0, "sharpe": 0.5}, "d": {"net": 30.0, "sharpe": 3.0}},
       "groups": {"confirm": ["a", "b"], "dev": ["d"]}, "primary": "confirm",
       "robust": {"delay_bars=1": RL.Group([{"net": 5.0}, {"net": -1.0}])}, "vs_baseline": {"t": 2.5, "mean": 3.0}}


@pytest.mark.parametrize("rule, want", [("all(confirm, net > 0)", False), ("any(confirm, net > 0)", True), ("share(confirm, net > 0) >= 0.5", True),
                                        ("mean(confirm, sharpe) >= 1", True), ("confirm.net == 4", True), ("net == 4", True), ("a.net > d.net", False),
                                        ("robust(delay_bars=1).net > 0", True), ("vs_baseline.t >= 2 and not any(confirm, sharpe > 2)", True),
                                        ("min(confirm, net) > -5 or false", True)])
def test_rules(rule, want):
    assert bool(RL.evaluate(RL.parse(rule), ENV)) is want


@pytest.mark.parametrize("bad", ["all(confirm)", "robust(delay_bars=2).net > 0", "nosuch > 1", "all(net, net > 0)", "a.b.c +",
                                 "all(empty, net > 0)", "not (n.dd < 0)", "n.dd + 1 > 0", "any(confirm, x > 0)"])
def test_rules_errors(bad):
    env = dict(ENV, windows=dict(ENV["windows"], n={"net": 1.0, "dd": float("nan")}), groups=dict(ENV["groups"], empty=[]))
    env["windows"]["a"] = dict(env["windows"]["a"], x=None)
    with pytest.raises(RL.RuleError):                     # an empty group, a NaN or a missing value is an error, never a silent True
        RL.evaluate(RL.parse(bad), env)


def test_splits():
    w, g, p = SP.make({"type": "walk_forward", "data": "x", "from": "2024-01-01", "to": "2024-12-31", "train": "expanding", "min_train": "90d", "test": "30d"}, "4h")
    tests = [x for x in w if "tests" in x["groups"]]
    assert p == "tests" and tests[0]["from"] == "2024-03-31 00:00" and all(x["t1"] - x["t0"] <= 30 * 86400e9 for x in tests)
    trains = [x for x in w if "trains" in x["groups"]]
    assert all(t["t0"] == to_ns("2024-01-01") and t["t1"] == s["t0"] for t, s in zip(trains, tests))
    w, g, p = SP.make({"type": "purged_kfold", "data": "x", "from": "2024-01-01", "to": "2024-11-01", "k": 5, "embargo": "3d"}, "4h")
    f1, t1 = w[0], w[1]
    assert f1["name"] == "fold_1" and len(t1["segments"]) == 1 and t1["segments"][0][0] == f1["t1"] + 3 * 86400 * 10**9
    f3 = [x for x in w if x["name"] == "train_3"][0]
    assert len(f3["segments"]) == 2
    w, g, p = SP.make({"type": "dev_confirm", "dev": {"data": "a", "from": "2021-01-01", "to": "2022-01-01"}, "confirm": [{"data": "b", "from": "2023-01-01"}]}, "4h")
    assert [x["name"] for x in w] == ["dev", "confirm_1"] and p == "confirm" and w[1]["t1"] is None


def test_overrides_and_grid():
    s = {"a": {"b": 1, "c": 2}}
    assert apply_overrides(s, {"a.b": 5, "a.c": None, "x.y": [1]}) == {"a": {"b": 5}, "x": {"y": [1]}} and s == {"a": {"b": 1, "c": 2}}
    c = candidates({"grid": {"p": [1, 2], "q": ["x", "y", "z"]}})
    assert len(c) == 6 and c[0] == {"p": 1, "q": "x"} and c[1] == {"p": 1, "q": "y"}


def test_stats():
    rng = np.random.default_rng(0); x = rng.normal(0.002, 0.01, 700)
    d1, d50 = STA.deflated_sharpe(x, 1), STA.deflated_sharpe(x, 50, list(rng.normal(0, 0.05, 50)))
    assert d1["dsr"] > d50["dsr"] and d50["sharpe_expected_max_ann"] > 0
    same = STA.deflated_sharpe(x, 450, [0.01, 0.0100001])                 # two near-equal known trials of a planned 450
    assert same["sharpe_expected_max_ann"] == STA.deflated_sharpe(x, 450)["sharpe_expected_max_ann"] > 0     # variance floored at 1/T
    assert STA.block_bootstrap_sharpe(x, 50, 3) == STA.block_bootstrap_sharpe(x, 50, 3)
    p = STA.paired({i: 0.01 for i in range(30)}, {i: 0.0 + (i % 2) * 0.001 for i in range(30)})
    assert p["t"] > 10 and p["days"] == 30


def test_vault_and_frozen_specs(tmp_path):
    v = GV.Vault(str(tmp_path)); r = v.reserve("hyperliquid", "2026-09-01", None, "final")
    w = [{"venue": "hyperliquid", "t0": to_ns("2026-10-01"), "t1": to_ns("2026-11-01")}]
    assert v.check([{"venue": "binance", "t0": w[0]["t0"], "t1": w[0]["t1"]}], "x") == []           # other venue: fine
    with pytest.raises(GV.GovernanceError):
        v.check(w, "run1")
    with pytest.raises(ValueError):
        v.release(r["id"], " ")
    v.release(r["id"], "final test of the frozen spec")
    assert len(v.check(w, "run2")) == 1
    with pytest.raises(GV.GovernanceError):                                                          # a release is used once
        v.check(w, "run3")
    f = GV.FrozenSpecs(str(tmp_path))
    n = len(R.Registry(str(tmp_path)).lines())
    a = f.register("s1", "fam", {}); R.Registry(str(tmp_path)).append({"run_id": "x", "family": "fam", "kind": "run", "status": "ok", "trial": True})
    b = f.register("s1", "fam", {})
    assert a == b and a["registry_line"] == n                                                        # counted inside the lock, at first registration
    lines = [{"family": "fam", "status": "ok", "windows": [{"venue": "hyperliquid", "t0": w[0]["t0"], "t1": w[0]["t1"]}]}]
    assert GV.prior_results(lines, "fam", 1, [dict(w[0], name="c")]) and not GV.prior_results(lines, "fam", 0, [dict(w[0], name="c")])


def golden_scheme(**kw):
    s = {"schema": "validation/1", "split": {"type": "dev_confirm", "dev": {"data": "g", "from": "2026-03-17 00:00", "to": "2026-04-20 00:00"},
                                             "confirm": [{"data": "g", "from": "2026-04-20 00:00"}]},
         "search": {"on": "dev", "grid": {"portfolio.hold_bars": [3, 6, 12]}, "select": {"maximize": "sharpe"}},
         "robustness": [{"delay_bars": 1}, {"bootstrap": 50}],
         "baseline": {"strategy": {"schema": "strategy/1", "name": "flat btc", "universe": MG.UNI, "bar": "4h", "signal": {"type": "none"},
                                   "portfolio": {"type": "fixed_weights", "weights": {"hl:perp:BTC": 0.0001}, "hold_bars": 1}}},
         "pass": "all(confirm, net > -1000) and robust(delay_bars=1).net > -1000 and vs_baseline.t > -100"}
    s.update(kw)
    return s


def golden_strategy():
    return {"schema": "strategy/1", "name": "golden reversal", "universe": MG.UNI, "bar": "4h",
            "signal": {"type": "expression", "expr": "-sum(lret, 3) / sigma", "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 3}}]},
            "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "hold_bars": 6, "min_names": 6}}


def test_validate_golden_search_select_and_governance(gstore, tmp_path):
    runs = str(tmp_path / "runs")
    res = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], golden_scheme(), gstore, runs=runs)
    sh = {c["overrides"]["portfolio.hold_bars"]: c["metrics"]["sharpe"] for c in res["candidates"]}
    assert res["selected"] == {"portfolio.hold_bars": max(sh, key=sh.get)}
    assert {w["name"] for w in res["windows"]} == {"dev", "confirm_1"} and res["pass"]["value"] is True
    assert res["verdict"] in ("pass", "fail") and (res["verdict"] == "pass") == (not res["dev"])
    assert res["trials"]["this_strategy_family"] == 3 and res["deflated_sharpe"]["trials"] == 3
    assert "bootstrap=50" in res["robustness"] and res["baseline"]["vs_baseline"]["days"] > 10
    again = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], golden_scheme(), gstore, runs=runs)
    assert again["selected"] == res["selected"] and again["governance"]["prior_results"] == [] and again["trials"] == res["trials"]
    other = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], golden_scheme(robustness=[{"delay_bars": 2}], pass_="x") if False else
                     dict(golden_scheme(), robustness=[{"delay_bars": 1}, {"delay_bars": 2}]), gstore, runs=runs)
    assert other["verdict"] == "unfrozen" and other["exit_code"] == 3                               # a new scheme after looking at confirm
    GV.Vault(runs).reserve("hyperliquid", "2026-05-01 00:00", None, "holdout")
    refused = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], golden_scheme(), gstore, runs=runs)
    assert refused["verdict"] == "refused" and refused["exit_code"] == 3


def test_walk_forward_split_selects_per_step(gstore, tmp_path):
    sch = golden_scheme(split={"type": "walk_forward", "data": "g", "from": "2026-03-10 00:00", "to": "2026-05-30 00:00", "min_train": "20d", "test": "20d"},
                        search={"on": "trains", "grid": {"portfolio.hold_bars": [3, 12]}, "select": {"maximize": "net"}},
                        pass_="x")
    sch.pop("pass_"); sch["pass"] = "share(tests, net > -1000) == 1"; sch["robustness"] = []; sch.pop("baseline")
    res = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r"))
    n = len([w for w in SP.make(sch["split"], "4h")[0] if "tests" in w["groups"]])
    assert n == 4 and set(res["selected"]) == {f"step_{k}" for k in range(1, n + 1)} and res["pass"]["value"] is True
    assert {w["name"] for w in res["windows"]} >= {"test_1", "test_2", "test_3"}


def test_model_spec_refit_on_golden(gstore, tmp_path):
    pytest.importorskip("lightgbm")
    s = golden_strategy()
    s["signal"] = {"type": "model", "post": s["signal"]["post"],
                   "model_spec": {"type": "lightgbm", "seeds": [0, 1], "params": {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 20, "max_depth": 3},
                                  "features": {"columns": [["mom_1d", "mom", {"bars": 6}], ["volr", "volr", {}], ["xr_mom_1d", "xr", {"name": "mom", "bars": 6}]]},
                                  "label": {"name": "fwd_ret", "bars": 6, "vol_scaled": True, "clip": 4},
                                  "train": [{"data": "g", "universe": MG.UNI}], "min_train_rows": 50}}
    s["universe"] = dict(MG.UNI)
    sch = {"schema": "validation/1", "split": {"type": "regimes", "data": "g", "windows": {"late": ["2026-04-25 00:00", None]}},
           "refit": {"every": "10d", "from": "2026-04-20 00:00"}, "pass": "all(regimes, net > -1000)"}
    a = validate(s, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r1"))
    shutil.rmtree(os.path.join(gstore.root, "cache"))                                # refit again from scratch, not from the cache
    b = validate(s, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r2"))
    assert not a["refits"]["g"].get("cached") and not b["refits"]["g"].get("cached")
    assert a["refits"]["g"]["blocks"] and a["refits"]["g"]["scores_id"] == b["refits"]["g"]["scores_id"]     # deterministic refits
    sc = SC.get(gstore, a["refits"]["g"]["scores_id"])
    assert sc["time"].min() >= to_ns("2026-04-20 00:00") and len(sc) > 100
    blk = a["refits"]["g"]["blocks"][0]
    assert blk["block"][0] == to_ns("2026-04-20 00:00") and blk["train_rows"] > 0
    for bad, msg in (({"purge": 3}, "label horizon"), ({"embargo": "2d"}, "embargo")):
        with pytest.raises(ValueError, match=msg):
            validate(s, {"g": MG.DATA}, MG.EXEC["research"], dict(sch, refit=dict(sch["refit"], **bad)), gstore, runs=str(tmp_path / "r3"))
    s2 = json.loads(json.dumps(s)); s2["signal"]["model_spec"]["params"]["seed"] = 7
    with pytest.raises(ValueError, match="seeds"):
        validate(s2, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r4"))


def test_through_bps_variant_needs_maker_fills(gstore, tmp_path):
    s = golden_strategy()
    sch = golden_scheme(robustness=[{"through_bps": 20}], pass_rule=None); sch.pop("search"); sch.pop("baseline"); sch.pop("pass_rule")
    sch["pass"] = "robust(through_bps=20).net > -1000"
    with pytest.raises(ValueError, match="maker fills"):
        validate(s, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r1"))
    mk = dict(MG.EXEC["research"], fill={"type": "maker", "offset_sigma": 0.25, "through_bps": 5, "fallback_after_bars": 2})
    res = validate(s, {"g": MG.DATA}, mk, sch, gstore, runs=str(tmp_path / "r2"))
    conf = [w["metrics"]["net"] for w in res["windows"] if "confirm" in w["groups"]]; strict = [r["metrics"]["net"] for r in res["robustness"]["through_bps=20"]]
    assert len(strict) == len(conf) == 1 and strict[0] != conf[0]          # fewer limit orders fill when the bar must trade 20 bps through


def test_registry_chain_vault_and_shared_governance_folder(gstore, tmp_path, monkeypatch):
    from bt import registry as R, api
    gov = str(tmp_path / "gov"); monkeypatch.setenv("BT_GOVERNANCE", gov)
    reg = R.Registry(str(tmp_path / "runs1"))
    for k in range(3):
        reg.append({"run_id": f"r{k}", "family": "f", "kind": "run", "status": "ok", "trial": True, "config": f"c{k}"})
    assert R.Registry(str(tmp_path / "another_runs_folder")).trials("f")["this_strategy_family"] == 3      # one registry for every runs folder
    p = os.path.join(gov, "registry.jsonl"); good = open(p).read()
    for bad in (good.replace('"c1"', '"cX"'), "\n".join(good.splitlines()[:2]) + "\n", "\n".join(good.splitlines()[::2]) + "\n"):
        open(p, "w").write(bad); R.Registry._cache = {}
        with pytest.raises(R.GovernanceError):
            reg.lines()
    open(p, "w").write(good); R.Registry._cache = {}
    assert len(reg.lines()) == 3
    v = GV.Vault(str(tmp_path / "runs1")); vid = v.reserve("hyperliquid", "2026-04-20 00:00", None, "holdout")["id"]
    s = golden_strategy()
    with pytest.raises(R.GovernanceError, match="unrecorded"):                         # no peeking through the Python API
        api.backtest(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-20 00:00", None)
    api.run(s, dict(MG.DATA, to="2026-04-20 00:00"), MG.EXEC["research"], gstore, "2026-03-17 00:00", "2026-04-20 00:00", runs=str(tmp_path / "runs2"))   # its data ends where the holdout begins
    with pytest.raises(R.GovernanceError):                                             # a new runs folder still sees the vault
        api.run(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-20 00:00", None, runs=str(tmp_path / "runs3"))
    vp = os.path.join(gov, "vault.json"); d = json.load(open(vp)); d["reserved"] = []; json.dump(d, open(vp, "w"))
    with pytest.raises(R.GovernanceError, match="edited"):
        GV.Vault(str(tmp_path / "runs1")).list()
    R.Registry(str(tmp_path / "runs1")).reseal("test: vault file restored by hand")
    assert GV.Vault(str(tmp_path / "runs1")).list()["reserved"] == [] and any(r.get("kind") == "reseal" for r in reg.lines())


def test_search_family_covers_the_picked_strategy_and_search_scope(gstore, tmp_path):
    runs = str(tmp_path / "runs"); sch = golden_scheme(robustness=[]); sch.pop("baseline")
    res = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs)
    pick = apply_overrides(golden_strategy(), res["selected"])
    alone = validate(pick, {"g": MG.DATA}, MG.EXEC["research"], dict(sch, search=None) if False else {k: v for k, v in sch.items() if k != "search"}, gstore, runs=runs)
    assert alone["verdict"] == "unfrozen"                          # the search already saw the confirm window with this candidate
    for on in ("confirm", "windows"):
        with pytest.raises(ValueError, match="search.on"):
            validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], dict(sch, search=dict(sch["search"], on=on)), gstore, runs=runs)


def test_family_ids_ignore_spelling_and_defaults():
    from bt import registry as R
    s = golden_strategy(); fid = R.family_id(s)
    same = [dict(s, signal=dict(s["signal"], expr="-sum(lret,3)/sigma")), dict(s, signal=dict(s["signal"], expr="-sum( lret , 3.0 ) / sigma")),
            dict(s, portfolio=dict(s["portfolio"], weight="equal")), dict(s, portfolio={k: v for k, v in s["portfolio"].items() if k != "gross"}),
            dict(s, name="another name"), dict(s, portfolio=dict(s["portfolio"], hold_bars=42))]
    assert all(R.family_id(x) == fid for x in same)
    other = [dict(s, signal=dict(s["signal"], expr="-sum(lret, 3) * sigma")), dict(s, portfolio=dict(s["portfolio"], type="bucket_neutral"))]
    assert all(R.family_id(x) != fid for x in other)
    assert R.canonical_formula("x * -0.5") == R.canonical_formula("x*.5") == "x * #" and R.canonical_formula("x - 0.5") == "x - #"
    assert R.family_id_v1(s) in R.family_ids(s)                     # older registry lines still match


def test_purged_kfold_end_to_end(gstore, tmp_path):
    sch = {"schema": "validation/1", "split": {"type": "purged_kfold", "data": "g", "from": "2026-03-20 00:00", "to": "2026-05-29 00:00", "k": 3, "embargo": "2d"},
           "search": {"on": "trains", "grid": {"portfolio.hold_bars": [3, 6]}, "select": {"maximize": "net"}}, "pass": "all(folds, net > -1000)"}
    res = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "r"))
    assert set(res["selected"]) == {"step_1", "step_2", "step_3"} and res["pass"]["value"] is True
    w, g, _ = SP.make(sch["split"], "4h"); tr2 = next(x for x in w if x["name"] == "train_2"); f2 = next(x for x in w if x["name"] == "fold_2")
    assert len(tr2["segments"]) == 2 and tr2["segments"][0][1] <= f2["t0"] - 2 * 86400 * 10**9 and tr2["segments"][1][0] >= f2["t1"] + 2 * 86400 * 10**9
    led = pd.read_parquet(os.path.join(res["run_dir"], "ledger", "train_2.parquet"))
    t = led["time"].to_numpy()
    assert not ((t >= f2["t0"]) & (t < f2["t1"] + 2 * 86400 * 10**9)).any() and (t < f2["t0"]).any() and (t > f2["t1"]).any()


def test_campaign_summary_uses_every_trial(gstore, tmp_path, monkeypatch):
    from bt import registry as R
    from bt.cli import campaign_summary
    monkeypatch.setenv("BT_GOVERNANCE", str(tmp_path / "gov"))
    reg = R.Registry(str(tmp_path / "other"))
    for k in range(5):                                             # trials filed under another campaign
        reg.append({"run_id": f"x{k}", "family": "f", "kind": "run", "status": "ok", "trial": True, "config": f"c{k}", "campaign": "old", "sharpe_daily": 0.1 * k})
    sch = golden_scheme(robustness=[]); sch.pop("baseline"); sch.pop("search")
    validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=str(tmp_path / "runs"), campaign="new")
    out = campaign_summary(R.Registry(str(tmp_path / "elsewhere")), "new")       # another runs folder: the run dir is found through the registry
    assert out["trials_used"] == 6 and len(out["validations"]) == 1 and out["validations"][0]["dsr_now"] is not None


def test_comparable_trial_sharpes_and_test_runs(tmp_path):
    from bt.validation import trial_sharpes
    reg = R.Registry(str(tmp_path)); D = 86400 * 10**9; t0 = to_ns("2024-01-01")
    dev = [{"venue": "binance", "t0": t0, "t1": t0 + 365 * D}]
    run_like = [{"venue": "binance", "t0": t0, "t1": t0 + 365 * D - 4 * 3600 * 10**9 + 1}]          # a run's line: measured bars
    other = [{"venue": "binance", "t0": t0 + 400 * D, "t1": t0 + 700 * D}]
    hl = [{"venue": "hyperliquid", "t0": t0, "t1": t0 + 365 * D}]
    assert R.same_windows(run_like, dev) and not R.same_windows(other, dev) and not R.same_windows(hl, dev)
    assert not R.same_windows(dev + other, dev)                          # a mean over more windows is another statistic
    add = lambda rid, camp, sh, w, fam="f": reg.append({"run_id": rid, "family": fam, "config": rid, "kind": "run", "status": "ok", "trial": True,
                                                        "campaign": camp, "sharpe_daily": sh, "windows": w})
    add("a", "c1", 1.0, run_like); add("b", "c1", -1.0, dev); add("c", "c1", 30.0, other); add("d", "c2", 25.0, dev)
    add("e", "c1", 40.0, dev, fam="g")
    assert sorted(reg.trial_sharpes(dev, campaign="c1")) == [-1.0, 1.0, 40.0]
    with pytest.raises(ValueError):
        reg.mark_test(["e"], "")
    with pytest.raises(ValueError):
        reg.mark_test(["nosuch"], "planted edge")
    reg.mark_test(["e"], "planted edge for the verifier")
    assert sorted(reg.trial_sharpes(dev, campaign="c1")) == [-1.0, 1.0]
    assert reg.trials()["registry_total"] == 5                           # a test run still counts as a trial
    assert trial_sharpes(reg, "c1", {"f"}, dev) == ([1.0, -1.0], "campaign", 1)                 # the exclusion is reported
    assert trial_sharpes(reg, "c3", {"f"}, dev)[1] == "family" and sorted(trial_sharpes(reg, "c3", {"f"}, dev)[0]) == [-1.0, 1.0, 25.0]
    assert trial_sharpes(reg, "c3", {"zzz"}, dev) == ([], "null", 0)


def test_concentration_metrics():
    from bt import metrics as M
    T = to_ns("2024-01-31 04:00"); H = 4 * 3600 * 10**9
    bars = pd.DataFrame({"time": [T, T + H, to_ns("2024-02-15 04:00")], "net": [0.02, 0.01, 0.01]})
    bi = pd.DataFrame({"instrument": ["x", "y"], "net": [0.03, 0.01]})
    c = M.concentration(bi, bars)
    assert c == {"top_instrument_share": 0.75, "top_month_share": 0.75, "top_tenth_share": 0.75}
    assert M.concentration(bi, bars.assign(net=-bars["net"])) == {"top_instrument_share": None, "top_month_share": None, "top_tenth_share": None}
    even = pd.DataFrame({"time": [to_ns("2024-01-01 04:00") + k * 86400 * 10**9 for k in range(100)], "net": [0.01] * 100})
    assert abs(M.top_span_share(even, 0.1, 1.0) - 0.1) < 1e-9                  # 10 days of 100 make 10% of an even profit
    spike = even.assign(net=[0.01] * 95 + [0.2] * 5)
    assert M.top_span_share(spike, 0.1, spike["net"].sum()) > 0.5              # a burst inside one tenth of the window
    env = {"windows": {"w": dict(net=1.0, **c)}, "groups": {"confirm": ["w"]}, "primary": "confirm"}
    assert RL.evaluate(RL.parse("all(confirm, net > 0 and top_instrument_share <= 0.8)"), env)
    lost = {"windows": {"w": {"net": -1.0, "top_instrument_share": None}}, "groups": {"confirm": ["w"]}, "primary": "confirm"}
    assert RL.evaluate(RL.parse("all(confirm, net > 0 and top_instrument_share <= 0.8)"), lost) is False     # no error: 'and' stops at net


def test_validate_also_families_and_variance_source(gstore, tmp_path):
    runs = str(tmp_path / "runs"); sch = dict(golden_scheme(), search={"on": "dev", "list": [{}], "select": {"maximize": "sharpe"}})
    a = validate(golden_strategy(), {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs, campaign="k")
    assert a["deflated_sharpe"]["variance_from"] in ("campaign", "family", "null") and "top_instrument_share" in a["windows"][1]["metrics"]
    other = dict(golden_strategy(), signal={"type": "expression", "expr": "-sum(lret, 6) / sigma * 2"})
    assert R.family_id(other) != R.family_id(golden_strategy())
    b = validate(other, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs, campaign="k")
    assert b["verdict"] != "unfrozen"
    other2 = dict(other, signal={"type": "expression", "expr": "-sum(lret, 9) / sigma * 3 + 0"})
    c = validate(other2, {"g": MG.DATA}, MG.EXEC["research"], sch, gstore, runs=runs, campaign="k", also_families={R.family_id(golden_strategy())})
    assert c["verdict"] == "unfrozen" and c["trials"]["this_strategy_family"] >= 2      # the same idea was already judged on confirm


def _ml_strategy(model_type="lightgbm", params=None, cols=None, rows_to=None):
    s = golden_strategy()
    tr = {"data": "g", "universe": MG.UNI}
    if rows_to:
        tr["rows_to"] = rows_to
    s["signal"] = {"type": "model", "post": s["signal"]["post"],
                   "model_spec": {"type": model_type, "seeds": [0, 1], "params": params if params is not None else {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 20, "max_depth": 3},
                                  "features": {"columns": cols or [["mom_1d", "mom", {"bars": 6}], ["rev", "expr", {"expr": "-sum(lret, 3) / sigma"}]]},
                                  "label": {"name": "fwd_ret", "bars": 6, "vol_scaled": True, "clip": 4}, "train": [tr], "min_train_rows": 50}}
    s["universe"] = dict(MG.UNI)
    return s


ML_SCHEME = {"schema": "validation/1", "split": {"type": "regimes", "data": "g", "windows": {"late": ["2026-04-25 00:00", None]}},
             "refit": {"every": "5d", "from": "2026-04-20 00:00"}, "pass": "all(regimes, net > -1000)"}


def test_formula_features_ridge_and_fit_reuse(gstore, tmp_path):
    pytest.importorskip("lightgbm")
    a = validate(_ml_strategy(), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "a"))
    assert a["verdict"] in ("pass", "fail") and a["refits"]["g"]["blocks"]
    with pytest.raises(Exception):
        validate(_ml_strategy(cols=[["bad", "expr", {"expr": "nosuch(bars=2) +"}]]), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "b"))
    r1 = validate(_ml_strategy("ridge", {"alpha": 0.5}), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "c"))
    shutil.rmtree(os.path.join(gstore.root, "cache"))
    r2 = validate(_ml_strategy("ridge", {"alpha": 0.5}), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "d"))
    assert r1["refits"]["g"]["scores_id"] == r2["refits"]["g"]["scores_id"]                     # ridge is deterministic
    with pytest.raises(ValueError, match="ridge takes only"):
        validate(_ml_strategy("ridge", {"alpha": 1, "n_estimators": 5}), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "e"))
    with pytest.raises(ValueError, match="not registered"):
        validate(_ml_strategy("xgboost"), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "f"))
    # training rows stop at 2026-04-26: later blocks see the same rows and reuse the fit, with the same predictions as fresh fits
    fz = validate(_ml_strategy(rows_to="2026-04-26 00:00"), {"g": MG.DATA}, MG.EXEC["research"], ML_SCHEME, gstore, runs=str(tmp_path / "g"))
    blocks = fz["refits"]["g"]["blocks"]
    assert any(b.get("reused") for b in blocks) and len({b["fit"] for b in blocks if b.get("reused")}) == 1
    from bt import train as TR
    import numpy as np
    rng = np.random.default_rng(0); X = rng.normal(size=(300, 2)).astype(np.float32); y = (X[:, 0] + rng.normal(size=300) * 0.1).astype(np.float32)
    t = np.repeat(np.arange(30), 10) * 4 * 3600 * 10**9
    tr = {"X": X, "y": y, "t": t}; te = {"X": X, "t": t, "y": y}
    blk = [(int(t[100]), int(t[150])), (int(t[150]), int(t[200]))]
    p1, i1 = TR.walk_forward(gstore, {"type": "ridge"}, tr, te, blk, 0, None, 4 * 3600 * 10**9, (0,), 10, save_fits=False)
    tr2 = dict(tr, y=np.where(t <= blk[0][0], y, np.nan).astype(np.float32))             # no new labelled rows for block 2
    p2, i2 = TR.walk_forward(gstore, {"type": "ridge"}, tr2, te, blk, 0, None, 4 * 3600 * 10**9, (0,), 10, save_fits=False)
    assert i2[1].get("reused") and not i1[1].get("reused")
    assert np.allclose(p2[te["t"] >= blk[1][0]][: (t < blk[1][1]).sum() - (t < blk[1][0]).sum()],
                       TR._fit_predict({"type": "ridge"}, X[t <= blk[0][0]], y[t <= blk[0][0]], X[(t >= blk[1][0]) & (t < blk[1][1])], (0,))[0])


def test_recorded_run_with_a_walk_forward_signal(gstore, tmp_path):
    from bt import api
    import numpy as np
    from bt.data import panel as P
    pn = P.build(gstore, MG.DATA); sig = np.random.default_rng(1).normal(size=pn.main_view().shape)
    s = golden_strategy()
    with pytest.raises(ValueError, match="signal_inputs"):
        api.run(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-01 00:00", None, runs=str(tmp_path / "r"), panel=pn, signal=sig)
    a = api.run(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-01 00:00", None, runs=str(tmp_path / "r"), panel=pn, signal=sig, signal_inputs={"refit": {"every": "5d"}})
    b = api.run(s, MG.DATA, MG.EXEC["research"], gstore, "2026-04-01 00:00", None, runs=str(tmp_path / "r"), panel=pn, signal=sig, signal_inputs={"refit": {"every": "10d"}})
    assert a["run_id"] != b["run_id"]
    man = json.load(open(os.path.join(a["run_dir"], "manifest.json")))
    assert man["inputs"]["signal_inputs"] == {"refit": {"every": "5d"}}
