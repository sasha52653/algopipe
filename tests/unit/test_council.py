"""The council on the golden dataset with fake models: roles and tasks, repair by the cheap model, critiques and the
debate, the lead's send and hold, one confirmation per idea within a round, the non-blocking contrarian, logs, and
that no prompt to any model ever holds a confirmation result."""
import json, os, threading
import pytest
from pilot import loop as LP, council as CO, report as RP
from test_pilot import cfg, strat, A, B, C  # noqa: F401


def ans(s, h="h"):
    return json.dumps({"hypothesis": h, "differs_from_earlier": "d", "strategy": s})


class Fake:
    """A model: answers from a function of (system, user) and records every prompt it got."""
    prompts: list = []

    def __init__(self, fn):
        self.fn = fn

    def chat(self, system, user):
        Fake.prompts.append(user)
        return {"text": self.fn(system, user), "cost": 0.01, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.0}


SPEC = {"orchestrator": {"id": "lead"}, "members": [{"role": "explorer", "id": "gpt"}, {"role": "refiner", "id": "sonnet"},
                                                      {"role": "contrarian", "id": "qwen"}],
        "critics": {"explorer": "refiner", "refiner": "explorer", "contrarian": "explorer"}, "repairer": {"id": "haiku"}}


def lead_fn(decisions):
    state = {"i": 0}

    def fn(system, user):
        if "start of the campaign" in user:
            return json.dumps({"send": [], "notes": "start", "next": {"explorer": "try funding", "refiner": "make reversal robust", "contrarian": "go against"}})
        d = decisions[min(state["i"], len(decisions) - 1)]; state["i"] += 1
        return json.dumps(d)
    return fn


def crit_rebut(system, user):
    if system.startswith("You review"):
        return json.dumps({"recommend": "send", "concerns": ["one year"], "fix": "fewer conditions"})
    if system.startswith("You proposed"):
        return json.dumps({"response": "fair", "concede": False})
    return None


def make(models):
    """models: id -> function(system, user) -> text for proposals; critiques and rebuttals answered generically."""
    def factory(m):
        f = models[m["id"]]
        return Fake(lambda s, u: crit_rebut(s, u) or f(s, u))
    return factory


@pytest.fixture()
def council_cfg(cfg):
    Fake.prompts = []
    return dict(cfg, campaign="co", budget={"proposals": 6, "usd": 5.0})


def test_round_send_hold_repair_and_no_leak(council_cfg, monkeypatch):
    c = council_cfg
    models = {"gpt": lambda s, u: ans(A, "explorer idea"), "sonnet": lambda s, u: "not json at all", "qwen": lambda s, u: ans(B, "contrarian"),
              "haiku": lambda s, u: ans(C, "repaired"), "lead": lead_fn([{"send": [1, 2, 3], "hold": {}, "notes": "n1", "next": {"explorer": "x"}},
                                                                          {"send": [], "hold": {"4": "one coin"}, "notes": "n2", "next": {}}])}
    monkeypatch.setattr(CO, "Client", make(models))
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, SPEC, "brief", None)
    r = co.run(max_rounds=1)
    rows = pl.rows
    assert r["rounds"] == 1 and [x["member"] for x in rows] == ["explorer", "refiner", "contrarian"]
    e, f, g = rows
    assert e["task"] == "try funding" and f["repaired"] and f["status"] == "ok" and f["hypothesis"] == "repaired"
    assert all(x.get("critique", {}).get("by") for x in rows) and e["critique"]["by"] == "refiner" and f["critique"]["by"] == "explorer"
    assert e.get("rebuttal") == {"response": "fair", "concede": False}
    assert e.get("confirm") and f.get("confirm")                                   # A and C are different ideas
    assert "confirm" not in g and ("same idea as #1" in g["stage"] or "family" in g["stage"])      # B: A's idea and family
    rounds = [json.loads(x) for x in open(os.path.join(c["out"], "rounds.jsonl"))]
    assert rounds[0]["round"] == 0 and rounds[1]["sent"] == [1, 2] and rounds[1]["notes"] == "n1"
    purposes = {json.loads(x).get("purpose") for x in open(os.path.join(c["out"], "calls.jsonl"))}
    assert {"propose", "repair", "critique", "rebuttal", "orchestrate"} <= purposes
    total = sum(json.loads(x)["cost"] for x in open(os.path.join(c["out"], "calls.jsonl")))
    assert abs(total - pl.spent) < 1e-9
    # round 2: the lead holds an eligible strategy back, with its reason in the stage the models see
    models["gpt"] = lambda s, u: ans(strat("-res(bars=12)"), "second")
    pl2 = LP.Pilot(dict(c, budget={"proposals": 9, "usd": 5.0}, same_idea_corr=0.99), None, log=lambda m: None)
    co2 = CO.Council(pl2, dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    assert co2.round == 1 and co2.plan == {"explorer": "x"}                       # resumed from rounds.jsonl
    co2.run(max_rounds=1)
    h = pl2.rows[-1]
    assert h["n"] == 4 and h.get("held") == "one coin" and "held it back: one coin" in h["stage"] and "confirm" not in h
    # no prompt to any model holds a confirmation figure or window
    for r_ in rows:
        cw = r_.get("confirm", {}).get("windows", {}).get("c1")
        if cw:
            for p in Fake.prompts:
                assert "c1" not in p and f"net {cw['net']:.1f}" not in p
    assert RP.summarize(c["out"], first=2)["proposals"] == 2                     # orchestrator calls (no proposal number) are kept
    s = RP.summarize(c["out"])
    assert set(s["by_member"]) == {"explorer", "refiner", "contrarian"} and s["by_member"]["refiner"]["repaired"] == 1
    assert "by_purpose" in s["cost"] and "| member |" in RP.markdown([s])


def test_contrarian_does_not_hold_up_the_round(council_cfg, monkeypatch):
    c = council_cfg
    go = threading.Event()
    def slow(s, u):
        go.wait(30); return ans(C, "late contrarian")
    models = {"gpt": lambda s, u: ans(A if "number 1 " in u else strat("-res(bars=24)")), "qwen": slow, "haiku": lambda s, u: "x",
              "sonnet": lambda s, u: "x", "lead": lead_fn([{"send": [], "next": {}}])}
    monkeypatch.setattr(CO, "Client", make(models))
    spec = dict(SPEC, members=[{"role": "explorer", "id": "gpt"}, {"role": "contrarian", "id": "qwen", "blocking": False}])
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, spec, "brief", None); co.plan = {"explorer": "e", "contrarian": "c"}
    r1 = co.one_round()
    assert list(r1["by"].values()) == ["explorer"] and "contrarian" in co.pending and r1["pending"] == ["contrarian"]
    go.set(); co.pending["contrarian"].result(timeout=30)
    r2 = co.one_round()                                                           # the late answer joins the next round
    assert sorted(r2["by"].values()) == ["contrarian", "explorer"] and not co.pending
    late = [r for r in pl.rows if r["member"] == "contrarian"][0]
    assert late["task"] == "c" and late["hypothesis"] == "late contrarian"
