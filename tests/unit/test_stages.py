"""The stages of a campaign: development (shown), validation (shown only as passed / not passed, once per idea),
holdout (never shown; passing it is success), the frozen backtester, the analyst after each campaign, the backfill of
earlier strategies onto the development window, the tradability check, and recovery of a stopped round."""
import copy, json, os
import pandas as pd
import pytest
from bt import registry as R
from bt.registry import GovernanceError
from bt.validation import governance as GV
from kb import KB, View, windows_for
from kb import analyst as AN
from pilot import loop as LP, proposers as PR, report as RP
from test_pilot import cfg, strat, A, C, Seen, UNI  # noqa: F401
import make_golden as MG


def test_validation_not_passed_stops_before_the_holdout(cfg):
    c = dict(cfg, validation=dict(cfg["validation"], gate="all(validation, net > 1000)"), budget={"proposals": 2, "usd": 1.0})
    p = Seen([A, C])
    pl = LP.Pilot(c, p, log=lambda m: None)
    r = pl.run()
    a, b = pl.rows
    assert a["validation"] == "not passed" and "holdout" not in a and "validation not passed" in a["stage"] and r["successes"] == []
    assert GV.Vault(c["runs"]).list()["releases"] == []                        # the holdout was never opened
    v = LP.visible(a)
    assert v["validation"] == "not passed" and "validation_metrics" not in v
    assert "validation: not passed (only this is shown)" in PR.history_table([LP.visible(x) for x in pl.rows])
    s = RP.summarize(c["out"])
    assert s["validation"]["validated"] == 2 and s["validation"]["passed"] == 0


def test_success_is_passing_the_holdout(cfg, monkeypatch):
    real = R.code_state                                                        # as from committed code, so it runs while editing
    monkeypatch.setattr(R, "code_state", lambda *a, **k: dict(real(*a, **k), dev=False))
    c = dict(cfg, budget={"proposals": 1, "usd": 1.0})
    pl = LP.Pilot(c, PR.ScriptedProposer([A]), log=lambda m: None)
    r = pl.run()
    row = pl.rows[0]
    assert row["validation"] == "passed" and row["holdout"]["verdict"] == "pass" and row["success"] and r["successes"] == [1]
    assert RP.summarize(c["out"])["validation"]["successes"] == [1]
    strict = dict(cfg, campaign="t2", out=cfg["out"] + "2", budget={"proposals": 1, "usd": 1.0},
                  **{"pass": "all(confirm, net > 1000)"})
    pl2 = LP.Pilot(strict, PR.ScriptedProposer([C]), log=lambda m: None); pl2.run()
    assert pl2.rows[0]["holdout"]["verdict"] == "fail" and not pl2.rows[0]["success"]


def test_the_backtester_is_frozen(cfg, monkeypatch):
    with pytest.raises(GovernanceError, match="frozen"):
        LP.Pilot(dict(cfg, bt_fingerprint="0" * 16), None, log=lambda m: None)
    pl = LP.Pilot(dict(cfg, bt_fingerprint=LP.bt_fingerprint(), budget={"proposals": 3, "usd": 1.0}), PR.ScriptedProposer([A, C, A]), log=lambda m: None)
    pl.step()
    monkeypatch.setattr(LP, "bt_fingerprint", lambda: "f" * 16)                # bt edited while the campaign runs
    with pytest.raises(GovernanceError, match="changed during the campaign"):
        pl.step()
    assert len(pl.rows) == 1


def kb_block(c, out):
    return {"path": os.path.join(os.path.dirname(c["out"]), "kb", "kb.sqlite"), "sources": [{"name": "research", "runs": c["runs"]}],
            "pilots": [out], "read_sources": ["research"]}


def test_analyst_writes_notes_after_each_campaign(cfg, monkeypatch):
    ans = {"findings": [{"claim": "reversal works", "evidence": "idea 1", "confidence": "low"}], "dead_ends": [], "directions": ["funding"]}

    class Fake:
        def __init__(self, m): self.m = m
        def chat(self, s, u): return {"text": json.dumps(ans), "cost": 0.02, "prompt_tokens": 10, "completion_tokens": 5}
    monkeypatch.setattr(AN, "Client", Fake)
    c = dict(cfg, budget={"proposals": 2, "usd": 1.0}, model={"id": "fake-analyst"})
    c["kb"] = kb_block(c, os.path.dirname(c["out"]))
    LP.Pilot(c, PR.ScriptedProposer([A, C]), log=lambda m: None).run()
    k = KB(c["kb"]["path"]); vis, judge = windows_for(c)
    assert "reversal works" in View(k, vis, judge).digest()                   # the next campaign reads the notes
    calls = [json.loads(x) for x in open(os.path.join(c["out"], "calls.jsonl"))]
    assert any(x.get("purpose") == "analyst" for x in calls)
    c2 = dict(c, campaign="t2", out=cfg["out"] + "2", kb=dict(c["kb"], analyst=False))
    assert LP.Pilot(c2, None, log=lambda m: None).analyst() is None


def test_backfill_runs_earlier_strategies_on_the_whole_development_window(cfg):
    old = dict(cfg, campaign="old", budget={"proposals": 2, "usd": 1.0}, dev=dict(cfg["dev"], to="2026-04-05 00:00"),
               data=dict(cfg["data"], g=dict(cfg["data"]["g"], to="2026-04-05 00:00")))   # its data ended with its window
    # (a run that ends where the window ends but starts later, like council-2's second part, does not count as the whole window)
    LP.Pilot(old, PR.ScriptedProposer([A, C]), log=lambda m: None).run()
    total = R.Registry(cfg["runs"]).trials()["registry_total"]
    c = dict(cfg, campaign="new", out=cfg["out"] + "2", budget={"proposals": 1, "usd": 1.0})
    c["kb"] = dict(kb_block(c, os.path.dirname(c["out"])), analyst=False)
    pl = LP.Pilot(c, None, log=lambda m: None)
    pl.proposer = PR.LLMProposer.__new__(PR.LLMProposer)
    pl.knowledge()
    assert pl.prior_meta.empty                                                 # nothing on the whole window yet
    r = pl.backfill()
    assert r["run_on_the_development_window"] == 2 and not r["failed"]
    assert R.Registry(cfg["runs"]).trials()["registry_total"] == total        # the same configurations: no new trial
    pl.knowledge()
    assert set(pl.prior_meta["label"]) == {"old #1", "old #2"}
    ends = {x["windows"][0]["t1"] for x in R.Registry(cfg["runs"]).lines() if x.get("kind") == "run" and x.get("campaign") == "old"}
    assert LP.to_ns(c["dev"]["to"]) - 4 * 3600 * 10**9 + 1 in ends               # run to the new end (its last 4h bar), on the current data
    assert pl.backfill()["run_on_the_development_window"] == 0


def test_tradability_check_reads_validation_windows_only(cfg):
    c = dict(cfg, data=dict(cfg["data"], g2=copy.deepcopy(dict(MG.DATA, to="2026-05-05 00:00"))),
             validation=dict(cfg["validation"], windows=[dict(cfg["validation"]["windows"][0], data="g2")]))
    pl = LP.Pilot(c, None, log=lambda m: None)
    thin = copy.deepcopy(A); thin["universe"]["min_adv_usd"] = 1e13
    err = pl.check(thin)
    assert err and "hardly trade" in err and "hyperliquid" in err and pl.last is None
    big = copy.deepcopy(A); big["portfolio"].update(n_long=40, n_short=40)
    assert "(80: n_long" in pl.check(big)
    assert pl.check(A) is None
    assert "gh" not in pl.sess.panels                                          # the holdout's data was never read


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
    d = pd.read_parquet(pl.p_daily); d["3"] = d["1"]; d.to_parquet(pl.p_daily)     # evaluated, then the process was killed
    more = LP.Pilot(c, PR.ScriptedProposer([dict(A, name="A copy", portfolio=dict(A["portfolio"], hold_bars=4))]), log=lambda m: None)
    assert list(more.daily.columns) == ["1", "2"]
    more.run()
    assert [r["n"] for r in more.rows] == [1, 2, 3] and more.rows[2]["status"] == "ok"


def test_knowledge_base_shows_one_timeframe(cfg):
    c = dict(cfg, budget={"proposals": 1, "usd": 1.0})
    c["kb"] = dict(kb_block(c, os.path.dirname(c["out"])), analyst=False)
    LP.Pilot(c, PR.ScriptedProposer([A]), log=lambda m: None).run()
    k = KB(c["kb"]["path"]); vis, judge = windows_for(c)
    assert len(View(k, vis, judge, bar="4h").results()) > 0 and View(k, vis, judge, bar="1m").results().empty


def test_stages_keep_only_the_panels_they_read(cfg, monkeypatch):
    from pilot import loop as LP
    c = dict(cfg, data=dict(cfg["data"], g2=dict(cfg["data"]["g"])))
    pl = LP.Pilot(c, None, log=lambda m: None)
    for k in ("g", "gh", "g2"):
        pl.sess.panel(k)
    pl.keep_panels({"gh"})
    assert set(pl.sess.panels) == {"g", "gh", "g2"}                          # 4h panels are small: kept
    pl.tcfg = dict(pl.tcfg, memory="lean"); pl.keep_panels({"gh"})
    assert set(pl.sess.panels) == {"g", "gh"}                                # lean: only the development panel and what is needed
    monkeypatch.setattr(LP, "HEAVY_BARS", ("4h",)); pl.tcfg = dict(pl.tcfg, memory=None)
    pl.sess.panel("g2"); pl.keep_panels({"gh"}, dev=False)
    assert set(pl.sess.panels) == {"gh"} and not any(ck[0] != "gh" for ck in pl.sess.ctx)   # heavy: everything else goes


def test_a_failed_holdout_judgement_leaves_at_most_one_unused_release(cfg, monkeypatch):
    from pilot import loop as LP, proposers as PR
    from bt.validation import governance as GV
    import test_pilot as TP
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise RuntimeError("panel build failed")
    monkeypatch.setattr(LP, "validate", boom)
    c = dict(cfg, budget={"proposals": 2, "usd": 1.0})
    pl = LP.Pilot(c, PR.ScriptedProposer([TP.A, TP.C]), log=lambda m: None)
    pl.run()
    rel = GV.Vault(c["runs"]).list()["releases"]
    assert calls["n"] == 2 and [r["holdout"]["verdict"] for r in pl.rows] == ["error", "error"]
    assert len(rel) == 1 and rel[0]["used_by"] is None                     # reused, not piled up


def test_a_family_judged_in_an_earlier_campaign_or_a_lost_round_is_not_validated_again(cfg):
    from pilot import loop as LP, proposers as PR
    import copy as _c, test_pilot as TP
    c1 = dict(cfg, budget={"proposals": 1, "usd": 1.0})
    p1 = LP.Pilot(c1, PR.ScriptedProposer([TP.A]), log=lambda m: None); p1.run()
    assert p1.rows[0].get("validation")
    variant = _c.deepcopy(TP.A); variant["portfolio"]["hold_bars"] = 5; variant["name"] = "A, other numbers"
    c2 = dict(cfg, campaign="t2", out=cfg["out"] + "2", budget={"proposals": 1, "usd": 1.0})
    p2 = LP.Pilot(c2, PR.ScriptedProposer([variant]), log=lambda m: None); p2.run()
    r = p2.rows[0]
    assert not r.get("validation") and "already validated in an earlier campaign" in r["stage"]
    # a round lost before it was saved: the registry still has its validation runs, so a restart knows the family
    c3 = dict(cfg, campaign="t3", out=cfg["out"] + "3", budget={"proposals": 2, "usd": 1.0})
    p3 = LP.Pilot(c3, PR.ScriptedProposer([TP.C]), log=lambda m: None)
    p = p3.proposer.propose([], p3.check); row = p3.evaluate(p); p3.advance(row)          # validated, never saved
    assert row.get("validation")
    c3b = dict(c3, budget={"proposals": 1, "usd": 1.0})
    v = _c.deepcopy(TP.C); v["portfolio"]["hold_bars"] = 4; v["name"] = "C again"
    p3b = LP.Pilot(c3b, PR.ScriptedProposer([v]), log=lambda m: None); p3b.run()
    assert not p3b.rows[0].get("validation") and "earlier campaign" in p3b.rows[0]["stage"]


def test_an_idea_correlated_with_a_validated_familys_sibling_is_not_validated(cfg):
    from pilot import loop as LP, proposers as PR
    import test_pilot as TP
    pl = LP.Pilot(dict(cfg, budget={"proposals": 1, "usd": 1.0}), PR.ScriptedProposer([TP.A]), log=lambda m: None); pl.run()
    pl.rows.append({"n": 2, "status": "ok", "family": pl.rows[0]["family"]})                # a sibling never validated itself
    assert pl.judged(2) and not pl.judged(1) is False
