"""The knowledge base on the golden dataset: sync from a registry and pilot logs, what a View shows and refuses, test
runs, insights and their scope, the digest, and the same-idea rule across campaigns."""
import copy, json, os
import pytest
from bt import registry as R
from kb import KB, View, windows_for
from kb import analyst as AN
from pilot import loop as LP, proposers as PR
from test_pilot import cfg, strat, A, C  # noqa: F401  (the fixture and strategies)


@pytest.fixture()
def campaign1(cfg):
    c = dict(cfg, budget={"proposals": 2, "usd": 1.0}, campaign="t1")
    pl = LP.Pilot(c, PR.ScriptedProposer([A, C]), log=lambda m: None)
    pl.run()
    k = KB(os.path.join(os.path.dirname(cfg["out"]), "kb", "kb.sqlite"))
    return c, pl, k


def sources(c):
    return [{"name": "research", "runs": c["runs"]}], [c["out"]]


def test_sync_is_complete_and_idempotent(campaign1):
    c, pl, k = campaign1
    r = k.sync(*sources(c))
    assert r["research"]["runs"] == 4 and r["research"]["validations"] == 2 and r["proposals"] == 2     # 2 dev runs, 2 validation runs, 2 holdout judgements
    s1 = k.stats()
    assert s1["strategies"] == 2 and s1["validations"] == 2 and s1["proposals"] == 2
    assert k.sync(*sources(c))["research"] == {"runs": 0, "validations": 0, "missing": 0} and k.stats() == s1
    cfgs = set(k.q("SELECT config FROM proposals")["config"])
    assert set(k.q("SELECT config FROM validations")["config"]) == cfgs == set(k.q("SELECT config FROM strategies")["config"])
    assert k.q("SELECT COUNT(*) AS n FROM daily")["n"][0] > 0


def test_view_hides_judging_windows_and_refuses_overlap(campaign1):
    c, pl, k = campaign1
    k.sync(*sources(c))
    vis, judge = windows_for(c)
    v = View(k, vis, judge)
    res = v.results()
    v_t0 = min(w["t0"] for w in json.loads(k.q("SELECT windows FROM validations")["windows"][0]) if w["name"] == "h1")
    assert len(res) == 4 and (res["t1"] <= v_t0).all()                # dev runs and the holdout judgements' dev windows only (validation runs hidden)
    assert v.validations().empty                                        # a verdict depends on the holdout window
    assert len(v.results(kinds=("robustness",))) == 0
    with pytest.raises(ValueError):
        View(k, [{"venue": "hyperliquid", "from": "2026-03-17 00:00", "to": "2026-05-01 00:00"}], judge)
    with pytest.raises(ValueError):
        View(k, [{"venue": "hyperliquid", "from": "2026-03-17 00:00", "to": None}], [])
    d = v.digest()
    assert "KNOWLEDGE BASE" in d and "-mom(bars=6)" in d and "h1" not in d and "v1" not in d
    assert d.count("ALREADY JUDGED") == 2                               # both strategies were validated: that much is shown, never the result
    for r in pl.rows:                                                   # no validation or holdout figure reaches the digest
        for cn in (r["holdout"]["windows"]["h1"]["net"], r["validation_metrics"]["v1"]["net"]):
            assert f"net {cn:.1f}%/yr" not in d


def test_test_runs_and_insight_scope(campaign1):
    c, pl, k = campaign1
    os.environ["BT_GOVERNANCE"] = c["runs"]
    R.Registry(c["runs"]).mark_test([pl.rows[0]["dev_run"]], "a test")
    k.sync(*sources(c))
    vis, judge = windows_for(c); v = View(k, vis, judge)
    assert pl.rows[0]["dev_run"] not in set(v.results()["run_id"]) and len(View(k, vis, judge, include_tests=True).results()) == 4
    k.add_insight("m", "t1", v.scope(), "dev-period note", {})
    k.add_insight("m", "t1", [{"venue": "hyperliquid", "t0": 0, "t1": 2**62}], "note that saw everything", {})
    assert list(v.insights()["text"]) == ["dev-period note"] and "dev-period note" in v.digest()


def test_analyst_writes_scoped_notes(campaign1, monkeypatch):
    c, pl, k = campaign1
    k.sync(*sources(c))
    ans = {"findings": [{"claim": "reversal works", "evidence": "idea 1", "confidence": "low"}], "dead_ends": ["x"], "directions": ["y"]}
    seen = {}
    class Fake:
        def __init__(self, m): pass
        def chat(self, s, u):
            seen["prompt"] = u
            return {"text": json.dumps(ans), "cost": 0.01, "prompt_tokens": 10, "completion_tokens": 5}
    monkeypatch.setattr(AN, "Client", Fake)
    vis, judge = windows_for(c)
    out = AN.analyze(View(k, vis, judge), {"id": "fake-model"}, "t1")
    assert "reversal works" in out["notes"] and "KNOWLEDGE BASE" in seen["prompt"]
    assert "reversal works" in View(k, vis, judge).digest()


def test_same_idea_across_campaigns(campaign1):
    c, pl, k = campaign1
    kb_cfg = {"path": k.path, "sources": sources(c)[0], "pilots": [os.path.dirname(c["out"])]}
    class Know(PR.ScriptedProposer):
        knowledge = ""
    a2 = strat("-mom(bars=6) * 2 + 0", name="A reworded")
    c2 = dict(c, campaign="t2", out=c["out"] + "2", kb=kb_cfg, budget={"proposals": 1, "usd": 1.0})
    p = Know([a2])
    pl2 = LP.Pilot(c2, p, log=lambda m: None)
    pl2.run()
    r = pl2.rows[0]
    assert "KNOWLEDGE BASE" in p.knowledge and "t1 #1" in p.knowledge
    assert "same idea as t1 #1" in r["stage"] and "validation" not in r and "holdout" not in r and r["nearest"][0] == "t1 #1"
    assert "t2" in set(KB(k.path).q("SELECT DISTINCT campaign FROM results")["campaign"])            # the campaign joined the base


def test_digest_sections_with_several_strategies(cfg):
    c = dict(cfg, budget={"proposals": 5, "usd": 1.0}, campaign="t3", gate="net > 1000")
    items = [strat(f"-mom(bars={b})", hold=h) for b, h in ((3, 3), (6, 6), (12, 3), (24, 6))] + [C]
    pl = LP.Pilot(c, PR.ScriptedProposer(items), log=lambda m: None)
    pl.run()
    k = KB(os.path.join(os.path.dirname(cfg["out"]), "kb3", "kb.sqlite")); k.sync(*sources(c))
    vis, judge = windows_for(c)
    d = View(k, vis, judge).digest()
    assert "BY FEATURE" in d and "mom 4," in d and "BY HOLDING" in d and "BY TURNOVER" in d and "RARELY OR NEVER USED FEATURES" in d
    short = View(k, vis, judge).digest(chars=1500)
    assert len(short) <= 1500
