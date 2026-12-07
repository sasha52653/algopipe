"""The thesis council on the golden dataset with fake models: theses checked and tested on development, the skeptic's
added control and rejection, one revision per family, duplicates refused, confirmation once and hidden from prompts,
the engineer's strategies running through the pilot, the wishlist, and resuming from the registry."""
import json, os
import pytest
from pilot import loop as LP, thesis as TH, thesis_council as TC
from test_pilot import cfg, A  # noqa: F401
from test_council import Fake, make

SPEC = {"orchestrator": {"id": "lead"}, "members": [{"role": "economist", "id": "gpt"}, {"role": "behaviouralist", "id": "sonnet"}],
        "skeptic": {"id": "skep"}, "engineer": {"id": "eng"}, "repairer": {"id": "haiku"}, "max_horizon": {"4h": 30}}

T1 = {"name": "losers keep losing", "class": "behavioural", "mechanism": "m", "losers": "l", "persistence": "p", "bar": "4h",
      "universe": {}, "event": "rank(mom(bars=6)) < -0.3", "direction": "down", "horizon": 6, "horizons": [3],
      "predictions": [{"kind": "stable"}, {"kind": "dose", "by": "-mom(bars=6)", "expect": "higher"}]}
T2 = dict(T1, name="winners keep winning", event="rank(mom(bars=6)) > 0.3", direction="up", **{"class": "information"})


def th(t, **kw):
    return json.dumps({"thesis": t, **kw})


@pytest.fixture()
def tcfg(cfg):
    Fake.prompts = []
    return dict(cfg, campaign="th", budget={"proposals": 6, "usd": 5.0})


def lead(u):
    return json.dumps({"notes": "n", "next": {"economist": "forced sellers", "behaviouralist": "crowding"}})


def test_a_round_tests_theses_and_keeps_validation_out_of_prompts(tcfg, monkeypatch):
    calls = {"skep": 0}

    def skep(s, u):
        calls["skep"] += 1
        if "winners keep winning" in u.split("THE THESIS TO REVIEW")[1]:
            return json.dumps({"decision": "reject", "reason": "no forced trader named"})
        return json.dumps({"decision": "test", "reason": "ok", "control": {"event": "rank(mom(bars=6)) > 0.3", "expect": "weaker"}})
    models = {"lead": lambda s, u: lead(u), "gpt": lambda s, u: th(T1, data_needed="token unlock calendar"),
              "sonnet": lambda s, u: th(T2), "skep": skep, "eng": lambda s, u: "{}", "haiku": lambda s, u: "{}"}
    monkeypatch.setattr(TC, "Client", make(models))
    pl = LP.Pilot(tcfg, None, log=lambda m: None)
    co = TC.ThesisCouncil(pl, SPEC, "brief", None)
    r = co.run(max_rounds=1)
    reg = [json.loads(x) for x in open(co.p_reg)]
    e1, e2 = reg
    assert r["rounds"] == 1 and e1["id"] == "T1" and e1["family"] == "T1" and calls["skep"] == 2
    assert e1["dev"]["events"] > 0 and "verdict" in e1["dev"] and e1["dev"]["verdict"]["t_required"] == 2.0
    assert e1["thesis"]["predictions"][-1]["added_by"] == "skeptic" and len(e1["dev"]["predictions"]) == 3
    assert e2["rejected"] == "no forced trader named" and "dev" not in e2
    assert co.status(e2) == "rejected by the skeptic"
    w = [json.loads(x) for x in open(co.p_wish)]
    assert w[0]["data"] == "token unlock calendar"
    assert "base 2.0 (0 tested)" in Fake.prompts[0]
    assert all("v1" not in p for p in Fake.prompts)
    rounds = [json.loads(x) for x in open(co.p_rounds)]
    assert rounds[1]["theses"] == ["T1", "T2"] and rounds[1]["t_bar"]["base"] == TH.t_required(1)
    # resumed: the registry and the plan come back, and the bar counts tested theses
    co2 = TC.ThesisCouncil(LP.Pilot(tcfg, None, log=lambda m: None), SPEC, "brief", None)
    assert co2.n_tested() == 1 and co2.round == 1 and co2.plan["economist"] == "forced sellers"
    assert e1["campaign"] == "th"
    # the thesis budget counts this campaign's theses only (the registry is shared across campaigns)
    co3 = TC.ThesisCouncil(LP.Pilot(dict(tcfg, campaign="th-next"), None, log=lambda m: None), dict(SPEC, max_theses=2), "brief", None)
    assert co3.run(max_rounds=3)["rounds"] == 2


def test_revisions_duplicates_confirmation_and_the_engineer(tcfg, monkeypatch):
    state = {"r": 0}
    rev = dict(T1, name="losers keep losing, slower", horizon=12, horizons=[6], revises="T1")
    script = {1: (th(T1), th(T2)), 2: (th(rev), th(dict(T2, name="copy of T2"))), 3: (th(dict(rev, name="second revision")), "not json")}

    def member(i):
        return lambda s, u: script[min(state["r"], 3)][i]

    def lead_(s, u):
        state["r"] += 1
        return lead(u)
    models = {"lead": lead_, "gpt": member(0), "sonnet": member(1), "skep": lambda s, u: json.dumps({"decision": "test", "reason": "ok"}),
              "eng": lambda s, u: json.dumps({"hypothesis": "trade it", "strategy": A}), "haiku": lambda s, u: "{}"}
    monkeypatch.setattr(TC, "Client", make(models))
    pl = LP.Pilot(tcfg, None, log=lambda m: None)
    co = TC.ThesisCouncil(pl, SPEC, "brief", None)
    passed = {"T2"}                                                        # make T2 pass development; T1 fails

    def test_(e, orig=co.test):
        orig(e)
        if e.get("dev"):
            e["dev"]["verdict"]["pass"] = e["id"] in passed
        return e
    monkeypatch.setattr(co, "test", test_)
    monkeypatch.setattr(co, "confirm", lambda e: dict.update(e, confirmed=True, build={"attempts": 0, "done": False}) or e)
    co.run(max_rounds=3)
    reg = {e["id"]: e for e in (json.loads(x) for x in open(co.p_reg))}
    assert reg["T2"]["confirmed"] is True and co.status(reg["T2"]) == "passed development, CONFIRMED"
    assert reg["T3"]["family"] == "T1" and reg["T3"]["thesis"]["revises"] == "T1"           # one revision of a failed thesis
    assert "not tested: the same events as T2" in reg["T4"]["error"]                     # a copy of T2's events
    assert "already had its one revision" in reg["T5"]["error"]
    assert reg["T6"]["error"]                                                              # not JSON, and the repair failed
    strat_rows = [r for r in pl.rows if r.get("thesis") == "T2"]
    assert strat_rows and strat_rows[0]["member"] == "engineer" and reg["T2"]["strategies"] == [r["n"] for r in strat_rows]
    assert len(strat_rows) <= 3
    assert TC.formula_reference(pl.cfg).startswith("Universe filters") and "Portfolio (positions" not in TC.formula_reference(pl.cfg)


def test_per_source_bars_and_near_misses_go_to_confirmation(tcfg, monkeypatch):
    models = {"lead": lambda s, u: lead(u), "gpt": lambda s, u: th(T1), "sonnet": lambda s, u: th(T2),
              "skep": lambda s, u: json.dumps({"decision": "test", "reason": "ok"}), "eng": lambda s, u: "{}", "haiku": lambda s, u: "{}"}
    monkeypatch.setattr(TC, "Client", make(models))
    pl = LP.Pilot(tcfg, None, log=lambda m: None)
    co = TC.ThesisCouncil(pl, SPEC, "brief", None)
    base = [{"id": f"T{k}", "family": f"T{k}", "thesis": dict(T1), "dev": {"verdict": {"pass": False, "reasons": ["x"]}, "primary": {"mean": -1, "t": -1}}}
            for k in range(1, 31)]
    co.reg = base + [{"id": "T31", "family": "T31", "thesis": dict(T1, event="liq(bars=6, side='long') > 0.01"),
                      "dev": {"verdict": {"pass": False, "reasons": ["primary net mean +3.00% with t 2.80 (needs > 0 with t >= 3.0)"]},
                              "primary": {"mean": 0.03, "t": 2.8}}}]
    assert co.n_tested(T1) == 30 and co.n_tested(dict(T1, event="liq(bars=6, side='long') > 0.01")) == 1
    assert co.n_tested(dict(T1, event="ls_ratio() > 0.5")) == 0
    assert "hl_flow 2.07 (1 tested)" in co.bars_text() and "base 3.0 (30 tested)" in co.bars_text()
    assert co.pending_confirmation(co.reg[-1]) and not co.pending_confirmation(co.reg[0])
    assert co.status(co.reg[-1]) == "near miss (only the t bar), awaiting confirmation"
    seen = []
    monkeypatch.setattr(TC.TH, "summary", lambda r: "summary")              # the stand-in entries carry no full study
    monkeypatch.setattr(co, "confirm", lambda e: seen.append(e["id"]) or e.update(confirmed=False) or e)
    co.one_round()                                                          # an earlier near miss is confirmed at the round's start
    assert seen[0] == "T31" and co.status(next(x for x in co.reg if x["id"] == "T31")) == "near miss (only the t bar), not confirmed (closed)"
