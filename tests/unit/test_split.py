"""The development window split in two (the second part shown only as passed or not), the tradability check before a
trial, the backfill of earlier knowledge onto the first part, critic scores, the lead's shorter context, and the audit
of model strategies."""
import copy, json, os
import pytest
from bt import registry as R
from kb import KB, View, windows_for
from pilot import loop as LP, proposers as PR, council as CO, report as RP
from test_pilot import cfg, strat, A, C, ml_strat, ML, Seen  # noqa: F401
from test_council import Fake, make, lead_fn, ans, SPEC
import make_golden as MG

AT = "2026-04-03 00:00"


def split(cfg, gate2="net > -1000", **kw):
    return dict(cfg, dev=dict(cfg["dev"], split={"at": AT, "gate": gate2}), **kw)


def kb_block(c, out):
    return {"path": os.path.join(os.path.dirname(c["out"]), "kb", "kb.sqlite"), "sources": [{"name": "research", "runs": c["runs"]}],
            "pilots": [out], "read_sources": ["research"]}


def test_split_shows_the_first_part_and_only_passed_or_not_for_the_second(cfg):
    c = split(cfg, gate2="net > 1000", budget={"proposals": 2, "usd": 1.0})      # nothing passes the second part
    p = Seen([A, C])
    pl = LP.Pilot(c, p, log=lambda m: None)
    assert [x["part"] for x in pl.parts] == ["first", "second"]
    assert pl.scheme["split"]["dev"] == {"data": "g", "from": cfg["dev"]["from"], "to": AT}
    pl.run()
    a, b = pl.rows
    assert a["gate_first"] and not a["gate_second"] and not a["gate"] and a["second"] == "not passed" and "confirm" not in a
    assert "passed the gate on the first part, not on the second" in a["stage"]
    assert a["dev"]["years"] < a["dev_second"]["years"] + 0.1 and a["dev_run"] != a["dev_second_run"]
    # the proposer sees the first part and the word, never a figure from the second part
    v = LP.visible(a)
    assert "dev_second" not in v and v["second"] == "not passed" and set(v) <= set(LP.VISIBLE)
    text = PR.history_table([LP.visible(r) for r in pl.rows])
    assert "second part of the development period: not passed" in text and f"Sharpe {a['dev_second']['sharpe']:.2f}" not in text
    assert all(y <= "2026" for y in a["by_year"])
    # both parts are recorded runs of one configuration: one trial
    reg = R.Registry(c["runs"])
    runs = [x for x in reg.lines() if x.get("kind") == "run" and x.get("config") == a["config"]]
    assert len(runs) == 2 and reg.trials_union(R.family_ids(A), "t")["campaign"] == 2
    # the knowledge base: visible = the first part; the second part judges the reader
    vis, judge = windows_for(c)
    assert vis[0]["to"] == AT and any(j["from"] == AT and j["to"] == cfg["dev"]["to"] for j in judge)
    with pytest.raises(ValueError):
        View(KB(os.path.join(os.path.dirname(c["out"]), "kb2.sqlite")), [{"venue": "hyperliquid", "from": cfg["dev"]["from"], "to": cfg["dev"]["to"]}], judge)
    s = RP.summarize(c["out"])
    assert s["dev"]["second_part"]["passed_first"] == 2 and s["dev"]["second_part"]["passed_second_of_those"] == 0


def test_split_passed_goes_to_confirmation_on_the_first_part(cfg):
    c = split(cfg, budget={"proposals": 1, "usd": 1.0})
    pl = LP.Pilot(c, PR.ScriptedProposer([A]), log=lambda m: None)
    pl.run()
    r = pl.rows[0]
    assert r["second"] == "passed" and r.get("confirm") and r["confirm"]["verdict"] in ("pass", "fail")
    assert r["confirm"]["windows"].keys() == {"dev", "c1"}
    with pytest.raises(ValueError):
        LP.dev_parts(dict(cfg, dev=dict(cfg["dev"], split={"at": "2026-05-01 00:00"})))


def test_tradability_check_before_the_trial(cfg):
    c = dict(cfg, data=dict(cfg["data"], g2=copy.deepcopy(MG.DATA)), confirm=[dict(cfg["confirm"][0], data="g2")])
    pl = LP.Pilot(c, None, log=lambda m: None)
    thin = copy.deepcopy(A); thin["universe"]["min_adv_usd"] = 1e13
    err = pl.check(thin)
    assert err and "hardly trade" in err and "hyperliquid" in err and pl.last is None
    big = copy.deepcopy(A); big["portfolio"].update(n_long=40, n_short=40)
    assert "(80: n_long" in pl.check(big)
    assert pl.check(A) is None
    assert LP.Pilot(dict(c, tradable_check=False), None, log=lambda m: None).check(thin) != err


def test_backfill_runs_earlier_strategies_on_the_first_part(cfg, tmp_path):
    old = dict(cfg, campaign="old", budget={"proposals": 2, "usd": 1.0})
    LP.Pilot(old, PR.ScriptedProposer([A, C]), log=lambda m: None).run()
    total = R.Registry(cfg["runs"]).trials()["registry_total"]
    new_out = str(tmp_path / "out2")
    c = split(cfg, campaign="new", out=new_out, budget={"proposals": 1, "usd": 1.0})
    c["kb"] = kb_block(c, cfg["out"]); c["kb"]["pilots"] = [cfg["out"], new_out]
    pl = LP.Pilot(c, None, log=lambda m: None)
    pl.proposer = PR.LLMProposer.__new__(PR.LLMProposer)
    pl.knowledge()
    assert pl.prior_meta.empty                                              # nothing on the first part yet
    r = pl.backfill()
    assert r["run_on_first_part"] == 2 and not r["failed"]
    assert R.Registry(cfg["runs"]).trials()["registry_total"] == total     # the same configurations: no new trial
    camp = [x["campaign"] for x in R.Registry(cfg["runs"]).lines() if x.get("kind") == "run"][-2:]
    assert camp == ["old", "old"]
    pl.knowledge()
    assert len(pl.prior_meta) == 2 and set(pl.prior_meta["label"]) == {"old #1", "old #2"}
    assert "KNOWLEDGE BASE" in pl.proposer.knowledge and AT[:10] in pl.proposer.knowledge
    assert pl.backfill()["run_on_first_part"] == 0                          # done once


def test_critic_scores_and_the_leads_shorter_context(cfg, monkeypatch):
    assert [CO.score_of(x) for x in (85, "70/100", "40%", 150, -3, "x", None)] == [85, 70, 40, 100, 0, None, None]
    Fake.prompts = []
    seen = {}

    def crit(s, u):
        if s.startswith("You review"):
            return json.dumps({"score": 35, "concerns": ["one year carries it"], "fix": "fewer conditions"})
        if s.startswith("You proposed"):
            return json.dumps({"response": "fair", "concede": True})
        return None

    def lead(s, u):
        seen.setdefault("lead", []).append(u)
        return lead_fn([{"send": [], "next": {}}])(s, u)
    models = {"gpt": lambda s, u: ans(A), "sonnet": lambda s, u: ans(C), "qwen": lambda s, u: "x", "haiku": lambda s, u: "x", "lead": lead}
    monkeypatch.setattr(CO, "Client", lambda m: Fake(lambda s, u: crit(s, u) or models[m["id"]](s, u)))
    c = dict(cfg, campaign="co", budget={"proposals": 4, "usd": 5.0})
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, dict(SPEC, members=SPEC["members"][:2], lead_rows=2), "brief", None)
    co.run(max_rounds=1)
    assert all(r["critique"]["score"] == 35 for r in pl.rows)
    u = seen["lead"][-1]
    assert "score 35/100; one year carries it; fix: fewer conditions" in u and "(concedes)" in u
    assert "shown: the 1 best by Sharpe and the 1 most recent" not in u    # 2 rows fit in lead_rows=2
    assert RP.summarize(c["out"])["by_member"]["explorer"]["critic_score_median"] == 35


def test_audit_runs_model_strategies_with_their_walk_forward_signal(cfg):
    c = dict(cfg, ml=ML, gate="net > 1000", budget={"proposals": 1, "usd": 1.0})   # the gate stops it: only the audit sees c1
    pl = LP.Pilot(c, PR.ScriptedProposer([ml_strat(params={"alpha": 4.0})]), log=lambda m: None)
    pl.run()
    assert pl.rows[0]["status"] == "ok" and "confirm" not in pl.rows[0]
    a = pl.audit()
    assert "net" in a[0]["windows"]["c1"], a
    assert pl.audit() == []                                                 # done


def test_demean_within_a_continuous_feature_is_an_error_not_a_hang(cfg):
    pl = LP.Pilot(cfg, None, log=lambda m: None)
    err = pl.check(strat("demean_within(-mom(bars=6), sigma())"))
    assert err and "at most 64 distinct values" in err
    s = strat("-mom(bars=6)"); s["signal"]["post"] = [{"op": "demean_within", "by": "sigma", "params": {}}]
    assert "at most 64 distinct values" in pl.check(s)
    assert pl.check(strat("demean_within(-mom(bars=6), vol_bucket(n=3))")) is None


def test_resume_after_a_round_stopped_before_its_rows_were_saved(cfg):
    c = dict(cfg, budget={"proposals": 3, "usd": 1.0})
    pl = LP.Pilot(dict(c, budget={"proposals": 2, "usd": 1.0}), PR.ScriptedProposer([A, C]), log=lambda m: None)
    pl.run()
    import pandas as pd
    d = pd.read_parquet(pl.p_daily); d["3"] = d["1"]; d.to_parquet(pl.p_daily)     # evaluated, then the process was killed
    more = LP.Pilot(c, PR.ScriptedProposer([dict(A, name="A copy", portfolio=dict(A["portfolio"], hold_bars=4))]), log=lambda m: None)
    assert list(more.daily.columns) == ["1", "2"]
    more.run()
    assert [r["n"] for r in more.rows] == [1, 2, 3] and more.rows[2]["status"] == "ok"
