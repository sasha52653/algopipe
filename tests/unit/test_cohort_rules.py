"""Cohort rules: the condition language is closed (statistics, numbers, comparisons), and the proposal round keeps valid,
distinct cohorts from every member."""
import json
import numpy as np, pytest
from pilot import cohort_rules as CR


def test_rule_language_is_closed_and_evaluates():
    env = {k: np.array([1.0, 5.0, np.nan]) for k in CR.STATS}
    r = CR.parse_rule("taker > 0.5 and (vol60 >= 5 or not age < 2) and pnl60 / vol60 < 2")
    assert CR.eval_rule(r, env).tolist() == [False, True, False]              # an undefined statistic fails
    assert CR.eval_rule(CR.parse_rule("1 < gross <= 5"), env).tolist() == [False, True, False]
    for bad in ("__import__('os').system('x')", "gross.real > 1", "nosuch > 1", "gross > 'a'", "[1][0] > gross", "lambda: 1", "gross if 1 else 2"):
        with pytest.raises((ValueError, SyntaxError)):
            CR.parse_rule(bad)
    ok = {"name": "sharp_takers", "where": "taker > 0.8", "top": {"by": "mark_edge", "n": 20}}
    assert CR.check_cohort(ok) is None and "taken" in CR.check_cohort(ok, {"sharp_takers"})
    assert CR.check_cohort({"name": "x"}) and CR.check_cohort({"name": "abc"}) and CR.check_cohort({"name": "abc", "top": {"by": "nosuch", "n": 5}})
    assert CR.check_cohort({"name": "abc", "top": {"by": "mark", "n": 5}, "bottom": {"by": "mark", "n": 5}})


def test_proposal_round_keeps_valid_distinct_cohorts():
    cfg = {"model": {"key_file": None}, "council": {"members": [{"role": "explorer", "id": "a"}, {"role": "refiner", "id": "b"}]}}
    seen = []

    class Fake:
        def __init__(self, m): self.m = m
        def chat(self, system, user):
            seen.append((self.m["role"], system, user))
            if self.m["role"] == "refiner":
                raise RuntimeError("down")
            return {"text": json.dumps({"cohorts": [{"name": "sharp", "where": "vol60 > 1e5", "top": {"by": "mark_edge", "n": 20}, "who": "w", "why": "y"},
                                                    {"name": "sharp", "where": "vol60 > 1"}, {"name": "same_rule", "where": "vol60 > 1e5", "top": {"by": "mark_edge", "n": 20}},
                                                    {"name": "old_one", "where": "age > 100"}, {"name": "bad_rule", "where": "os.system"},
                                                    {"name": "only_where", "where": "liq60 > 0", "top": {"by": "", "n": 0}}]}), "cost": 0.5}
    r = CR.propose(cfg, {"as_of": "20260620", "quantiles": {"vol60": {"50": 10.0}}, "leaders": {"vol60": [{"id": "0xabc", "vol60": 5.0}]}}, 6, "TRIED: x", ["old_one"], Fake, log=lambda m: None)
    assert [c["name"] for c in r["cohorts"]] == ["sharp", "only_where"] and r["cohorts"][0]["member"] == "explorer" and "top" not in r["cohorts"][1]
    assert len(r["rejected"]) == 4 and r["cost"] == 0.5 and r["calls"][1]["error"] == "down"
    role, system, user = next(x for x in seen if x[0] == "explorer")
    assert "mark_edge" in system and "p50: 10" in user and "TRIED: x" in user and "old_one" in user and "nobody has grouped" in user
    assert "sharp: where vol60 > 1e5 ; top 20 by mark_edge [about 18 accounts]. w y" in CR.cohorts_text(r["cohorts"], {"sharp": 18.2})
