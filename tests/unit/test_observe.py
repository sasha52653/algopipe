"""Observation: the data queries of a member's session (free ones never read later returns; counted ones raise the bar),
the session flow with fake models on the golden data, several claims from one session, research notes, claims grown from a
node of the tree, and the rule that a main formula closed by later data is not accepted again under another name."""
import copy, json, os
import numpy as np, pytest
from pilot import loop as LP, council as CO, mech as M, mech_council as MC, observe as OB
from test_pilot import cfg, strat  # noqa: F401
from test_council import Fake, make, SPEC
from test_tune import idea_cfg, idea, SP  # noqa: F401
from test_mech import claim, mech_cfg, EASY, PARSE

DAY = 86400 * 10**9


def panel(T=600, N=30, seed=0):
    r = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(r.normal(0, 0.01, (T, N)), 0)); times = (np.arange(T) * (DAY // 6) + 1_700_000_000 * 10**9).astype("int64")
    return close, times, np.ones((T, N), bool), np.ones(T, bool), r


def test_free_queries_describe_count_relate():
    close, times, uni, rows, r = panel()
    x = np.cumsum(r.normal(0, 1, close.shape), 0)                            # slow: a coin keeps its rank
    d = OB.describe(x, uni, rows, times, 6)
    assert d["coverage"] == 1.0 and d["coins"] == 30 and d["persistence"]["bar"] > 0.9 and d["persistence"]["week"] < d["persistence"]["bar"]
    assert d["q"][0] < d["q"][2] < d["q"][4] and len(d["median_by_year"]) >= 1
    noise = r.normal(0, 1, close.shape)
    assert abs(OB.describe(noise, uni, rows, times, 6)["persistence"]["bar"]) < 0.1
    assert "error" in OB.describe(np.full(close.shape, np.nan), uni, rows, times, 6)
    c = np.zeros(close.shape); c[100:103, :10] = 1; c[300:302, 5] = 1          # one market-wide episode of 3 bars in 10 coins, one single
    k = OB.count(c, uni, rows, times, 6)
    assert k["events"] == 32 and k["episodes"] == 11 and k["coins"] == 10 and k["bars_per_episode"] == 2.9 and k["coins_at_once_median"] == 10
    assert k["share_when_fifth_of_coins_at_once"] == round(30 / 32, 2) and k["top_tenth_of_days_share"] > 0.8
    assert OB.count(np.zeros(close.shape), uni, rows, times, 6)["events"] == 0
    rel = OB.relate(x, x + 0.1 * noise, uni, rows); assert rel["rank_corr"] > 0.9
    assert abs(OB.relate(x, noise, uni, rows)["rank_corr"]) < 0.1
    t = OB.text({"kind": "count", "bar": "4h", "expr": "c"}, k)
    assert "11 episodes" in t and "10 coins" in t and "COUNTED" not in t


def test_counted_queries_sort_and_event_and_their_text():
    close, times, uni, rows, r = panel(T=900)
    fwd = np.full(close.shape, np.nan); fwd[:-3] = close[3:] / close[:-3] - 1
    x = np.nan_to_num(fwd) + r.normal(0, 0.02, close.shape)                   # a score that knows the next three bars
    s = OB.sort(x, close, uni, rows, [3], 0.001, 2190.0)
    b = s[3]["fifths_bps"]
    assert b[0] < b[2] < b[4] and s[3]["t_before_costs"] > 3 and s[3]["gross"] > s[3]["net"] and s[3]["t_long_top_after_costs"] < s[3]["t_before_costs"]
    assert s[3]["t_long_bottom_after_costs"] < -s[3]["t_long_top_after_costs"]                                 # the other side pays costs too
    assert "error" in OB.sort(x, close, uni, rows, [5000], 0.001, 2190.0)[5000]
    e = OB.event(np.where(x > 0.03, 1.0, 0.0), close, uni, rows, [3], 0.001, 6)
    assert e[3]["gross"] > 0 and e[3]["net"] == round(e[3]["gross"] - 20, 1) and e[3]["long_share"] == 1.0 and e[3]["gross_vs_average_coin"] > 0
    txt = OB.text({"kind": "sort", "bar": "4h", "expr": "x", "hold": [3]}, s)
    assert "(COUNTED)" in txt and "top minus bottom" in txt
    assert "(COUNTED)" in OB.text({"kind": "event", "bar": "4h", "expr": "x", "hold": [3]}, e)


def test_query_shape_and_blanked_formulas():
    ok = lambda q: OB.check(q, ["4h"], PARSE)
    assert ok({"kind": "describe", "bar": "4h", "expr": "mom(bars=6)"}) is None
    assert ok({"kind": "papers", "query": "funding rate predictability"}) is None
    assert "kind" in ok({"kind": "peek", "bar": "4h", "expr": "mom(bars=6)"})
    assert "bar" in ok({"kind": "describe", "bar": "1m", "expr": "mom(bars=6)"})
    assert "hold" in ok({"kind": "sort", "bar": "4h", "expr": "mom(bars=6)"})
    assert "expr2" in ok({"kind": "relate", "bar": "4h", "expr": "mom(bars=6)"})
    assert "expr" in ok({"kind": "count", "bar": "4h", "expr": "nosuch(bars=6"})
    assert "$" in ok({"kind": "describe", "bar": "4h", "expr": "mom(bars=$L)"})
    n = OB.norm_formula
    assert n("where(mkt(bars=$W) > 0, cloc(bars=14), 0/0)") == n("where(mkt(bars=7)>0,cloc(bars=30),0/0)") != n("where(mkt(bars=7) < 0, cloc(bars=14), 0/0)")
    assert n("ext(name='hl_cflow', field='ts_taker_elite20')") != n("ext(name='hl_cflow', field='ts_taker_elite5')")     # names keep their digits
    assert OB.spec_of({}) is None and OB.spec_of({"observe": True})["steps"] == 4 and OB.spec_of({"observe": {"steps": 2}})["steps"] == 2


def session_model(log, final=None, queries=None):
    qs = queries or [{"kind": "describe", "bar": "4h", "expr": "mom(bars=6)"}, {"kind": "count", "bar": "4h", "expr": "where(mom(bars=6) < 0, 1, 0)"},
                     {"kind": "sort", "bar": "4h", "expr": "-mom(bars=6)", "hold": [2]}, {"kind": "peek"}]
    def fn(system, user):
        log.append(user)
        if "MOVE: implement" in user:
            return idea(name="x")
        if "YOUR TURN SO FAR" not in user:
            return json.dumps({"observe": qs})
        return json.dumps(final or dict(claim(), notes=["A 6-bar fall of any size happens on about half of all coin-bars.", "x"]))
    return fn


def obs_run(c, monkeypatch, fn, rounds=1):
    monkeypatch.setattr(CO, "Client", make({"gpt": fn, "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    co.run(max_rounds=rounds)
    return pl, co


def test_a_session_asks_the_data_then_claims_and_counted_queries_raise_the_bar(idea_cfg, tmp_path, monkeypatch):
    seen = []; c = mech_cfg(idea_cfg, tmp_path, observe={"steps": 3}, foci=False)
    pl, co = obs_run(c, monkeypatch, session_model(seen))
    assert "WORKING WITH THE DATA" in co.system_claim and "at most 3;" in co.system_claim
    assert "STEP 1 OF 3" in seen[0] and "YOUR TURN SO FAR" in seen[1] and "STEP 2 OF 3" in seen[1] and len(seen) == 2
    assert "[describe 4h] mom(bars=6)" in seen[1] and "quantiles 5/25/50/75/95%" in seen[1] and "episodes" in seen[1] and "(COUNTED)" in seen[1]
    assert "NOT RUN" in seen[1]                                               # the malformed query is answered with its error, the others run
    (cl,) = co.tree.claims.values()
    assert cl["looks"] == 1 and "found after 1 counted query" in M.claim_text(cl)
    obs = [json.loads(x) for x in open(os.path.join(str(tmp_path / "tree"), "observations.jsonl"))]
    assert [o["query"]["kind"] for o in obs] == ["describe", "count", "sort"] and [o["counted"] for o in obs] == [False, False, True] and obs[0]["member"] == "explorer"
    assert [n["text"] for n in co.tree.notes] == ["A 6-bar fall of any size happens on about half of all coin-bars."]      # one line kept; "x" is too short to be a fact
    assert "RESEARCH NOTES" in M.tree_text(co.tree) and "half of all coin-bars" in M.tree_text(co.tree)
    calls = [json.loads(x) for x in open(os.path.join(c["out"], "calls.jsonl"))]
    assert calls[0]["steps"] == 1 and calls[0]["looks"] == 1 and calls[0]["calls"] == 2
    # the bar: one counted query makes the main prediction's first measurement a second try
    strict = mech_cfg(idea_cfg, tmp_path / "s", observe={"steps": 3}, foci=False); strict["out"] += "s"; strict["tree"]["base_p"] = M.DEFAULT["base_p"]
    pl2, co2 = obs_run(strict, monkeypatch, session_model([]))
    need = next(iter(co2.tree.claims.values()))["predictions"]["p1"]["result"].get("need", "")
    assert f"median t >= {M.z_needed(2):.2f}" in need


def test_the_last_step_must_answer_and_a_session_may_give_two_claims(idea_cfg, tmp_path, monkeypatch):
    seen = []
    def always_asks(system, user):
        seen.append(user); return json.dumps({"observe": [{"kind": "describe", "bar": "4h", "expr": "vsurge()"}]})
    c = mech_cfg(idea_cfg, tmp_path, observe={"steps": 4, "steps_by": {"explorer": 2}}, foci=False)       # a member can be given fewer steps
    pl, co = obs_run(c, monkeypatch, always_asks)
    assert "LAST step" in seen[1] and "STEP 2 OF 2" in seen[1] and len(seen) == 2 and not co.tree.claims     # it never committed: no claim, and no third call
    two = {"claims": [claim("first claim"), claim("second claim", main="mom(bars=$L)"), claim("third claim")], "notes": ["Volume surges are rare: under 2% of coin-bars."]}
    c2 = mech_cfg(idea_cfg, tmp_path / "b", observe={"steps": 2}, foci=False); c2["out"] += "b"
    pl2, co2 = obs_run(c2, monkeypatch, session_model([], final=two, queries=[{"kind": "describe", "bar": "4h", "expr": "vsurge()"}]))
    assert [x["name"] for x in co2.tree.claims.values()] == ["first claim", "second claim"] and len(co2.tree.notes) == 1     # at most two claims a session
    ev = [json.loads(x) for x in open(os.path.join(c2["out"], "claims.jsonl"))]
    assert len(ev) == 2 and ev[1]["cost"] == 0


def test_a_formula_closed_by_later_data_is_not_accepted_again_and_claims_grow_from_near_misses(idea_cfg, tmp_path, monkeypatch):
    old = M.Tree(str(tmp_path / "old")); o = old.add(claim("old name"), {})
    o["predictions"] = {p["id"]: M.clean_prediction(p) for p in claim()["predictions"]}; o["status"] = "shot"; old.save()
    seen = []; c = mech_cfg(idea_cfg, tmp_path, closed_from=[str(tmp_path / "old")], foci=False)
    renamed = lambda s, u: (seen.append(u), json.dumps(claim("a fresh name", main="-mom(bars=$L)")))[1]
    pl, co = obs_run(c, monkeypatch, renamed)
    ev = [json.loads(x) for x in open(os.path.join(c["out"], "claims.jsonl"))]
    assert ev[0]["status"] == "invalid" and "already closed by a check on later data" in ev[0]["errors"][0] and not co.tree.claims
    c4 = mech_cfg(idea_cfg, tmp_path / "n", main_needs=["spot", "cb"], foci=False); c4["out"] += "n"           # a campaign about new tables
    pl4, co4 = obs_run(c4, monkeypatch, lambda s_, u: json.dumps(claim("no new table")))
    e4 = [json.loads(x) for x in open(os.path.join(c4["out"], "claims.jsonl"))]
    assert e4[0]["status"] == "invalid" and "must use at least one of this campaign's new tables: ext(name='spot', ...)" in e4[0]["errors"][0]
    # the scheduler: a claim that came close is a parent for a new one (twice at most); one closed by later data never is
    t = M.Tree(str(tmp_path / "t2")); S = M.spec_of({"tree": {"foci": False}})
    a = t.add(claim("near miss"), {}); b = t.add(claim("failed later"), {})
    for x in (a, b):
        x["predictions"] = {p["id"]: M.clean_prediction(p) for p in claim()["predictions"]}; x["predictions"]["p1"]["result"] = {"state": "weak", "med_t": 1.7}
    a["status"] = "refuted"; b["status"] = "unconfirmed"
    got = [m for n in range(1, 7) for m in M.schedule(t, ["explorer"], S, n, [], {}).values()]
    assert {m.get("parent") for m in got} == {None, a["id"]} and all(m["kind"] == "claim" for m in got)
    for nm in ("child one", "child two"):
        ch = t.add(dict(claim(nm), _parent=a["id"]), {}); ch["predictions"] = {p["id"]: M.clean_prediction(p) for p in claim()["predictions"]}; ch["status"] = "refuted"
    assert t.children(a["id"]) == 2 and all("parent" not in m for n in range(1, 7) for m in M.schedule(t, ["explorer"], S, n, [], {}).values())
    co.tree = t; txt = co.task_text({"kind": "claim", "origin": "knowledge", "parent": a["id"]})
    assert "grown from the tree" in txt and "near miss" in txt and "derived from" in M.claim_text(t.find("child one"))


def test_trade_query_and_named_coins():
    from pilot import mech as M
    parse = lambda e, b: None; S = dict(M.DEFAULT)
    q = {"kind": "trade", "bar": "1h", "expr": "where(mom(bars=24) > 0, 1, 0/0)", "exit": {"stop": 0.02, "target": 0.04, "limit": 24}, "coins": ["BTC"]}
    assert OB.check(q, ["1h"], parse, S) is None and "trade" in OB.COUNTED
    assert "limit" in OB.check({**q, "exit": {"stop": 0.02}}, ["1h"], parse, S) and "names from" in OB.check({**q, "coins": ["NOPE"]}, ["1h"], parse, S)
    T = 900; rng = np.random.default_rng(0); c = 100 * np.cumprod(1 + rng.normal(0, 0.004, (T, 3)), 0)
    o = np.vstack([c[:1], c[:-1]]); h = np.maximum(o, c) * 1.002; l = np.minimum(o, c) * 0.998
    x = np.where(np.arange(T)[:, None] % 12 == 0, 1.0, np.nan) * np.ones((1, 3))
    r = OB.trade(x, o, h, l, c, np.ones((T, 3), bool), np.ones(T, bool), q["exit"], 0.0005, 24.0)
    v = r[24]; assert v["n"] > 30 and abs(sum(v["ended"].values()) - 1) < 0.03
    t = OB.text(q, r); assert "(COUNTED)" in t and "BTC" in t and "ended by stop" in t
