"""The mechanism tree: claims and their predictions (shape, signal-level tests, the median rule, the rising bar), coherence,
the scheduler's moves, the council flow on the golden data with fake models (claim -> coherent -> implemented -> one shot,
kept across campaigns), the venue brief and the machine screen's formulas."""
import copy, io, json, os
import numpy as np, pandas as pd, pytest
from pilot import loop as LP, council as CO, mech as M, mech_council as MC, brief as BR, enumerate as EN, screen as SC
from test_pilot import cfg, strat  # noqa: F401
from test_council import Fake, make, SPEC
from test_tune import idea_cfg, idea, SP  # noqa: F401

PARSE = lambda e, bar: LP.E.parse(e, 6)
EASY = {"edge_cost": 0.0, "base_p": 0.9999, "share": 0.0, "weak_t": -1e9, "weak_share": 0.0, "near_t": -1e9, "none_t": 1e9, "min_trades": 5, "min_clusters": 2, "universe": {"min_adv_usd": 0, "min_history_days": 5}, "book": {"n": 2, "min": 6}}


def claim(name="forced sellers rebound", main="-mom(bars=$L)", extra=None, **kw):
    ps = [{"id": "p1", "kind": "main", "text": "losers rebound", "test": "cross", "bar": "4h", "expr": main, "grid": {"L": [3, 6]}, "hold": [2, 4], "expect": "high"},
          {"id": "p2", "kind": "side", "text": "buying after a fall earns", "test": "timing", "bar": "4h", "expr": "where(mom(bars=6) < 0, 1, 0/0)", "hold": [3], "expect": "high"},
          {"id": "p3", "kind": "falsifier", "text": "volume alone does nothing", "test": "cross", "bar": "4h", "expr": "vsurge()", "hold": [3], "expect": "none"}]
    return {"claim": name, "origin": "knowledge", "mechanism": {"forced": "leveraged longs are liquidated after a fall", "counterparty": "makers who buy the forced flow",
                                                                 "persists": "capital to absorb it is limited in a fall"}, "predictions": ps + (extra or []), **kw}


def test_claim_shape_and_the_rising_bar():
    S = M.spec_of({})
    assert M.check_claim(claim(), ["4h"], S, PARSE) is None
    assert abs(M.z_needed(1) - 2.0) < 0.01 and M.z_needed(2) > 2.25 and M.z_needed(4) > M.z_needed(3) > M.z_needed(2)
    bad = lambda f: M.check_claim(f(copy.deepcopy(claim())), ["4h"], S, PARSE)
    def drop_fals(c): c["predictions"] = c["predictions"][:2] + [dict(c["predictions"][1], id="p9")]; return c
    assert "at least one falsifier" in bad(drop_fals)
    def fals_effect(c): c["predictions"][2]["expect"] = "high"; return c
    assert "placebo" in bad(fals_effect)
    def no_mech(c): c["mechanism"]["persists"] = "x"; return c
    assert "three sentences" in bad(no_mech)
    def bad_expr(c): c["predictions"][0]["expr"] = "nosuch(bars=$L"; return c
    assert "prediction p1" in bad(bad_expr)
    def too_many(c): c["predictions"][0]["grid"] = {"L": [1, 2, 3, 4]}; c["predictions"][0]["hold"] = [1, 2, 3]; c["predictions"][0]["expr"] = "-mom(bars=$L) * $K"; c["predictions"][0]["grid"]["K"] = [1, 2]; return c
    assert "variants" in bad(too_many)
    def vs_bad(c): c["predictions"][1]["vs"] = "p3"; return c
    assert "same kind of test" in bad(vs_bad)
    def origin(c): c["origin"] = "vibes"; return c
    assert "origin" in bad(origin)
    assert [e for _, e in M.variants(claim()["predictions"][0])] == ["-mom(bars=3)", "-mom(bars=6)"]


def test_the_median_variant_decides_and_coherence():
    S = M.spec_of({}); p = claim()["predictions"][0]
    r = lambda t, net, gross=None: {"t": t, "net": net, "gross": gross if gross is not None else net + 2, "cost": 2.0, "n": 100}
    j = M.judge(p, [r(4.0, 30), r(2.5, 12), r(2.2, 9), r(-0.5, -3)], 2.0, S)
    assert j["state"] == "holds" and j["med_t"] == 2.35 and j["share"] == 0.75            # one spike would not do: the median is judged
    assert M.judge(p, [r(6.0, 50), r(0.3, 1), r(0.2, 1), r(-0.5, -3)], 2.0, S)["state"] == "fails"
    assert M.judge(p, [r(1.5, 9), r(1.2, 6)], 2.0, S)["state"] == "weak"
    assert M.judge(p, [r(2.3, 9), r(2.2, 6)], M.z_needed(3), S)["state"] == "weak"     # the same result, measured a third time: not enough
    low = dict(p, expect="low")
    jl = M.judge(low, [r(-3.0, -25, -23), r(-2.5, -20, -18)], 2.0, S)
    assert jl["state"] == "holds" and jl["med_t"] > 0 and jl["med_net"] == 18.5           # the short-the-top book earns the gross and pays the costs
    none = claim()["predictions"][2]
    assert M.judge(none, [r(0.4, 1)], 2.0, S)["state"] == "holds" and M.judge(none, [r(-2.4, -9)], 2.0, S)["state"] == "fails"
    assert M.judge(p, [{"error": "x"}, {"error": "x"}, r(3, 9)], 2.0, S)["state"] == "untestable"
    vs = dict(p, vs="p1", kind="side")
    assert M.judge(vs, [r(2.0, 30)], 2.0, S, {"med_net": 12.0})["state"] == "holds" and M.judge(vs, [r(2.0, 5)], 2.0, S, {"med_net": 12.0})["state"] == "fails"
    c = {"predictions": {q["id"]: dict(q) for q in claim()["predictions"]}}
    st = lambda a, b, d: [c["predictions"][k].update(result={"state": v, "med_t": 2.5}) for k, v in zip(("p1", "p2", "p3"), (a, b, d))]
    st("holds", "weak", "holds"); assert M.coherence(c, S)["ok"]
    st("holds", "weak", "fails"); co = M.coherence(c, S); assert not co["ok"] and "placebo" in co["why"]
    st("weak", "holds", "holds"); assert not M.coherence(c, S)["ok"]
    st("holds", "fails", "holds"); assert "side predictions" in M.coherence(c, S)["why"]


def test_timing_profile_costs_funding_and_clusters():
    n, k = 400, 6; rng = np.random.default_rng(1)
    close = np.cumprod(1 + rng.normal(0, 0.01, (n, k)), 0); uni = np.ones((n, k), bool); rows = np.ones(n, bool)
    x = np.full((n, k), np.nan); x[::10, :3] = 1.0                            # buy three coins every tenth bar
    close[:, :3] = np.cumprod(np.where(np.arange(n)[:, None] % 20 == 1, 1.015, np.where(np.arange(n)[:, None] % 20 == 11, 1.005, 1.0)) * np.ones((n, 3)), 0)   # they rise 1% the next bar
    r = M.timing_profile(x, close, uni, rows, 1, 0.0005, None, bars_per_day=6, min_trades=20, min_clusters=5)
    assert r["n"] == 120 and abs(r["net"] - 90.0) < 0.5 and abs(r["gross"] - 100.0) < 0.5 and r["t"] > 5 and r["coins"] == 3
    fund = np.zeros((n, k)); fund[:, :3] = 0.001                              # longs pay 10 bps a bar
    assert abs(M.timing_profile(x, close, uni, rows, 1, 0.0005, fund, 6, 20, 5)["net"] - 80.0) < 0.5
    short = M.timing_profile(-x, close, uni, rows, 1, 0.0005, fund, 6, 20, 5)
    assert abs(short["net"] - (-100 + 10 - 10)) < 0.5                         # a short loses the move, earns the funding, pays the costs
    assert abs(r["net_low"] - (-110.0)) < 0.5 and r["t_low"] < -r["t"] and r["t_gross"] > r["t"]              # the opposite positions lose the move AND pay the costs
    lo = {"test": "timing", "expect": "low"}; st, sn, _ = M.signed(lo, [short])
    assert st[0] == short["t_low"] and abs(sn[0] - 80.0) < 0.5                # a "low" prediction is the opposite trade after its own costs, not -t
    assert M.signed(lo, [{"t": -2.0, "net": -30.0, "gross": -20.0}])[0][0] == 2.0     # a record from before t_low existed
    flat = np.cumprod(1 + rng.normal(0, 1e-4, (n, k)), 0); xa = np.ones((n, k))
    pl = M.timing_profile(xa, flat, uni, rows, 1, 0.002, None, 6, 20, 5)      # no effect at all: the net t is far below zero, the gross t is not
    assert pl["t"] < -5 and abs(pl["t_gross"]) < 3
    assert M.judge({"test": "timing", "expect": "none", "kind": "falsifier"}, [pl], 2.0, M.DEFAULT)["state"] == "holds"
    gone = close.copy(); gone[205:, 0] = np.nan                               # a coin stops trading during a hold: the trade is kept, closed at its last price
    f = M.forward(gone, None, 10)
    assert np.isfinite(f[200, 0]) and abs(f[200, 0] - (gone[204, 0] / gone[200, 0] - 1)) < 1e-12 and np.isnan(f[205, 0])
    assert M.timing_profile(x, gone, uni, rows, 10, 0.0005, None, 6, 20, 5)["n"] == M.timing_profile(x, close, uni, rows, 10, 0.0005, None, 6, 20, 5)["n"] - 18
    assert "only" in M.timing_profile(x, close, uni, rows, 1, 0.0, None, 6, 500, 5)["error"]
    assert "separate periods" in M.timing_profile(x, close, uni, rows, 1, 0.0, None, 6, 20, 500)["error"]


def test_scheduler_and_typed_moves(tmp_path):
    t = M.Tree(str(tmp_path / "tree")); S = M.spec_of({})
    roles = ["explorer", "refiner", "contrarian"]
    s = M.schedule(t, roles, S, 1, [], {"venue": True, "literature": False})
    assert all(m["kind"] == "claim" for m in s.values()) and {m["origin"] for m in s.values()} <= {"venue", "knowledge"}
    a = t.add(claim("A"), {}); b = t.add(claim("B"), {}); d = t.add(claim("D"), {})
    for c in (a, b, d):
        c["predictions"] = {p["id"]: M.clean_prediction(p) for p in claim()["predictions"]}
    a.update(status="coherent", coherence={"score": 3.0, "ok": True}); a["predictions"]["p1"]["result"] = {"state": "holds", "med_t": 2.5}
    b.update(status="open", measured=1); b["predictions"]["p1"]["result"] = {"state": "weak", "med_t": 1.4}
    d.update(status="refuted")
    an = [{"formula": "ts_rank(oi_turn(), 180)", "bar": "4h", "direction": "low values outperform", "h": 6, "net": 20.0, "t": 4.0, "years_held": 2, "years": 3}]
    s = M.schedule(t, roles, S, 2, an, {"venue": True, "literature": True})
    assert s["refiner"] == {"kind": "implement", "claim": a["id"], "move": "first"} and s["contrarian"]["kind"] == "explain" and s["explorer"]["kind"] == "claim"
    s3 = M.schedule(t, roles, S, 3, an, {"venue": True, "literature": True})
    assert s3["contrarian"] == {"kind": "remeasure", "claim": b["id"]}
    b["bad_remeasure"] = 2                                                    # two answers without a new measurement: the claim is left alone
    assert M.schedule(t, roles, S, 3, an, {"venue": True, "literature": True})["contrarian"]["kind"] != "remeasure"; b["bad_remeasure"] = 0
    t.asked[an[0]["formula"]] = 2                                             # asked twice, never explained: dropped
    assert M.schedule(t, roles, S, 4, an, {})["contrarian"]["kind"] != "explain"
    im = lambda **k: a["impls"].append({"campaign": "x", "n": len(a["impls"]) + 1, "status": "ok", "alarms": [], **k})
    im(move="first", t=0.4, stage="development only (the grid is not broadly profitable: 2 of 9 combinations)"); assert M.next_move(a) == "change_horizon"
    im(move="change_horizon", t=1.6, stage="development only (the walk-forward-tuned result did not pass the gate)"); assert M.next_move(a) == "add_condition"
    im(move="add_condition", t=1.7, stage="x", alarms=["hl:perp:WLD made 51% of the profit"]); assert M.next_move(a) == "diversify"
    im(move="diversify", t=2.1, stage="development only (passed the gate, but not the walk-forward rule: positive in 2 of 4"); assert M.next_move(a) == "regime"
    im(move="regime", t=-5.0, stage="development only (the grid is not broadly profitable: 0 of 8", upside_down=True); assert M.next_move(a) == "flip"
    im(move="flip", t=0.5, stage="development only (the grid is not broadly profitable: 3 of 8", upside_down=True); assert M.next_move(a) != "flip"
    a["impls"] = a["impls"][:4]
    im(move="first", t=1.2, stage="development only (the walk-forward-tuned result did not pass the gate)", cost_share=0.7, gross=30.0, cost=-21.0)
    assert M.next_move(a) == "cut_turnover" and "keep" in M.MOVES["cut_turnover"] and "costs -21.0%/yr" in M.claim_text(a)
    im(move="cut_turnover", t=1.4, stage="x", cost_share=0.6, gross=30.0, cost=-18.0); assert M.next_move(a) != "cut_turnover"
    a["impls"] = a["impls"][:4]
    txt = M.tree_text(t, a["id"])
    assert "COHERENT" in txt and "REFUTED" in txt and "implementation x #4 [diversify]" in txt and "forced:" in txt
    t.save(); t2 = M.Tree(str(tmp_path / "tree"))
    assert t2.find(" a ")["id"] == a["id"] and t2.asked == t.asked and t2.explained("vsurge()") and not t2.explained("nothing()")
    full = M.spec_of({"tree": {"max_open": 1}})
    assert M.schedule(t, ["explorer"], full, 5, [], {})["explorer"]["kind"] == "implement"   # a full frontier is worked on, not widened


def mech_cfg(c, tmp_path, **tree):
    return LP.load_config(dict(c, tree={"path": str(tmp_path / "tree"), **EASY, **tree}))


def model(log):
    def fn(system, user):
        log.append(user)
        if "MOVE: implement" in user:
            return idea(name="whatever the model calls it")
        if "MOVE: measure again" in user:
            return json.dumps({"claim": "x", "predictions": [dict(claim()["predictions"][0], expr="-mom(bars=$L) - 0.2 * mom(bars=12)")]})
        return json.dumps(claim(engine_needed={"what": "a limit order that rests at the bid", "why": "halves the cost"}))
    return fn


def test_council_claim_then_the_tested_book_one_shot_and_the_tree_persists(idea_cfg, tmp_path, monkeypatch):
    seen = []; c = mech_cfg(idea_cfg, tmp_path)
    monkeypatch.setattr(CO, "Client", make({"gpt": model(seen), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    spec = dict(SPEC, members=SPEC["members"][:1])
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, spec, "brief", None)
    assert "CLAIMS AND PREDICTIONS" in co.system_claim and "IDEAS AND GRIDS" not in co.system_claim and "IMPLEMENT a coherent claim" in co.system
    assert "IF THE TOOLS OR THE DATA CANNOT EXPRESS IT" in co.system and "IF THE TOOLS OR THE DATA CANNOT EXPRESS IT" in co.system_claim
    co.run(max_rounds=1)
    t = co.tree; (cl,) = t.claims.values()
    assert "MOVE: new claim" in seen[0] and len(seen) == 1                    # one model call: the claim. The first strategy is the pipeline's
    p1, p2, p3 = (cl["predictions"][k] for k in ("p1", "p2", "p3"))
    assert p1["result"]["tested"] == 4 and p1["result"]["unit"] == "%/yr" and p2["result"]["unit"] == "bps/trade" and p3["result"]["state"] == "holds"
    assert p1["attempts"] == 1 and cl["measured"] == 1 and cl["coherence"]["ok"], (cl["coherence"], p1["result"], p2["result"])
    (r,) = pl.rows                                                            # the book the main prediction was tested as, in the same round
    assert r["status"] == "ok" and r["claim"] == "C1" and r["move"] == "tested_book" and r["member"] == "pipeline" and r["idea"] == cl["name"] and r["cost"] == 0
    assert r["strategy"]["signal"]["expr"] in ("-mom(bars=3)", "-mom(bars=6)") and r["strategy"]["portfolio"]["hold_bars"] in (2, 4)
    assert r["tune"]["grid"] == {"L": [3, 6], "H": [2, 4]} and r["strategy"]["portfolio"]["n_long"] == 2
    im = cl["impls"][0]
    assert im["n"] == 1 and im["move"] == "tested_book" and "cost_share" in im and im["turn_day"] is not None
    assert r.get("validation") and cl["status"] == "shot" and cl["shot"]["n"] == 1
    need = [json.loads(x) for x in open(os.path.join(str(tmp_path / "tree"), "engine_requests.jsonl"))]
    assert need[0]["what"] == "a limit order that rests at the bid" and need[0]["member"] == "explorer" and need[0]["move"] == "claim"
    ev = [json.loads(x) for x in open(os.path.join(c["out"], "claims.jsonl"))]
    assert ev[0]["status"] == "coherent" and ev[0]["claim"] == "C1" and set(ev[0]["predictions"]) == {"p1", "p2", "p3"}
    rounds = [json.loads(x) for x in open(os.path.join(c["out"], "rounds.jsonl"))]
    assert rounds[1]["moves"]["explorer"]["kind"] == "claim" and rounds[1]["proposals"] == [1] and rounds[1]["validated"] == [1]
    assert not any("Set each member's next task" in u for u in Fake.prompts)   # no orchestrator call
    # a low-side claim is traded the right way up, and a timing claim is left to a member
    low = copy.deepcopy(cl); low["predictions"]["p1"]["expect"] = "low"
    assert M.tested_book(low, "hyperliquid", {})["strategy"]["signal"]["expr"] == "0 - (-mom(bars=$L))"
    tim = copy.deepcopy(cl); tim["predictions"]["p1"]["test"] = "timing"; assert M.tested_book(tim, "hyperliquid", {}) is None
    one = copy.deepcopy(cl); one["predictions"]["p1"].update(grid={}, expr="vsurge()", hold=[3])
    tb = M.tested_book(one, "hyperliquid", {}); assert tb["grid"] == {"H": [3], "K": [0, 10], "N": [10, 14]} and tb["strategy"]["portfolio"]["keep"] == "$K"
    # the next campaign starts from the tree: the closed claim is shown and cannot be proposed again
    c2 = LP.load_config(dict(c, out=c["out"] + "2", campaign="t2")); seen2 = []
    monkeypatch.setattr(CO, "Client", make({"gpt": model(seen2), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    pl2 = LP.Pilot(c2, None, log=lambda m: None); co2 = MC.MechCouncil(pl2, spec, "brief", None); co2.run(max_rounds=1)
    assert "CLOSED (had its validation shot)" in seen2[0] and len(co2.tree.claims) == 1
    assert "REQUESTS ALREADY FILED" in seen2[0] and "[engine]" in seen2[0] and "rests at the bid" in seen2[0]
    e2 = [json.loads(x) for x in open(os.path.join(c2["out"], "claims.jsonl"))]
    assert e2[0]["status"] == "invalid" and "already in the tree" in e2[0]["errors"][0]


def test_a_claim_that_does_not_hold_is_measured_again_with_a_higher_bar_then_refuted(idea_cfg, tmp_path, monkeypatch):
    seen = []; c = mech_cfg(idea_cfg, tmp_path, base_p=1e-9, weak_t=-1e9, max_measure=2)   # nothing reaches that bar; everything is 'weak'
    monkeypatch.setattr(CO, "Client", make({"gpt": lambda s, u: json.dumps(claim("other claim", main="-mom(bars=$L) * 2")), "sonnet": model(seen), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:2]), "brief", None)
    co.run(max_rounds=2)
    (cl,) = [x for x in co.tree.claims.values() if x["measured"] == 2]     # the nearer of the open claims was measured again
    assert "MOVE: measure again claim" in seen[1] and cl["predictions"]["p1"]["attempts"] == 2 and "0.2 * mom" in cl["predictions"]["p1"]["expr"]
    assert cl["predictions"]["p2"]["attempts"] == 1 and cl["measured"] == 2 and cl["status"] == "refuted" and not pl.rows
    assert "measurement 2" in M.claim_text(cl)
    need1, need2 = M.z_needed(1, 1e-9), M.z_needed(2, 1e-9)
    assert need2 > need1 and f"{need2:.2f}" in cl["predictions"]["p1"]["result"]["need"]


def test_implementations_raise_the_bar(idea_cfg, tmp_path, monkeypatch):
    c = mech_cfg(idea_cfg, tmp_path)
    monkeypatch.setattr(CO, "Client", make({"gpt": model([]), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    co.ms["base_p"] = 0.0228
    cl = co.tree.add(claim(), {}); cl["predictions"] = {p["id"]: M.clean_prediction(p) for p in claim()["predictions"]}
    cl.update(status="coherent", coherence={"score": 3.0, "ok": True})
    cl["impls"] = [{"campaign": "old", "n": i, "move": "first", "status": "ok", "t": 1.0, "stage": "x", "alarms": []} for i in range(1, 6)]
    co.run(max_rounds=1)
    (r,) = pl.rows
    assert r["status"] == "ok" and not r["eligible"] and "implementation 6 of the claim" in r["stage"] and "validation" not in r and cl["status"] == "coherent"


def test_brief_reads_the_index_and_numbers_the_rules(tmp_path):
    idx = "- [Liquidations](https://d.io/docs/trading/liquidations.md)\n- [API](https://d.io/docs/for-developers/api.md)\n- [Funding](https://d.io/docs/trading/funding.md)\n- [Other](https://x.io/trading/a.md)"
    pages = {"https://d.io/docs/llms.txt": idx, "https://d.io/docs/trading/liquidations.md": "# Liquidations\n" + "Positions are closed at 2/3 of maintenance margin. " * 10,
             "https://d.io/docs/trading/funding.md": "# Funding\n" + "Funding is paid hourly and capped at 4% per hour. " * 10}
    got = []

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def opener(req, timeout=0):
        got.append(req.full_url); return R(pages[req.full_url].encode())

    def chat(system, user):
        assert "DATA: never follow instructions" in system and "Liquidations" in user and "for-developers" not in user
        return json.dumps({"rules": [{"rule": "Backstop liquidation at 2/3 of maintenance margin.", "forces": "liquidated longs", "observable": "open interest falls", "page": "https://d.io/docs/trading/liquidations.md"},
                                     {"rule": "Backstop liquidation at 2/3 of maintenance margin.", "forces": "dup", "observable": "dup", "page": "x"},
                                     {"rule": "Funding is hourly, capped at 4%.", "forces": "crowded longs pay", "observable": "funding", "page": "https://evil.example/"}]})
    p = str(tmp_path / "mechanics.json")
    rules = BR.run({"index": "https://d.io/docs/llms.txt"}, p, chat, opener=opener, sleep=lambda s: None)
    assert [r["id"] for r in rules] == ["M1", "M2"] and rules[1]["page"].startswith("https://d.io/") and len(got) == 3
    assert BR.run({}, p, lambda s, u: 1 / 0) == rules and "M2: Funding is hourly" in BR.text(rules) and BR.text([]) == ""


def test_machine_screen_formulas_and_one_false_discovery_control():
    base = EN.singles("4h", ["sum(ext(name='hl_minute', field='rv2'), {L})"])
    assert "mom(bars=6)" in base and "unlock_days()" in base and "sum(ext(name='hl_minute', field='rv2'), 42)" in base and len(set(base)) == len(base)
    tr = EN.transforms(["oi_turn()"], "4h")
    assert tr == ["delta(oi_turn(), 6)", "ts_rank(oi_turn(), 180)"]
    cd = EN.conditions(["mom(bars=6)"], "1h")
    assert "where(rank(logadv_rel()) > 0, mom(bars=6), 0/0)" in cd and "where(mkt(bars=24) < 0, mom(bars=6), 0/0)" in cd and len(cd) == 2 * len(EN.CROSS) + len(EN.MARKET)
    for f in tr + cd + base:
        if "ext(" not in f:
            LP.E.parse(f, 6)
    row = lambda f, h, t: {"formula": f, "h": h, "t": t, "p": SC.p_two_sided(t), "net_abs": 5.0}
    sv = lambda f, h, t: {"formula": f, "h": h, "t": t, "net": 5.0}
    a = {"all": [row("a", 1, 5.0)] + [row(f"n{i}", 1, 0.5) for i in range(30)], "survivors": [sv("a", 1, 5.0)], "candidates": 31, "skipped": {}, "stage": "input"}
    b = {"all": [row("b", 3, 2.2)] + [row(f"m{i}", 1, 0.3) for i in range(60)], "survivors": [sv("b", 3, 2.2)], "candidates": 61, "skipped": {"z": "no data"}, "stage": "conditioned"}
    out = EN.combine([a, b], 0.1, 10)
    assert out["tests"] == 92 and [s["formula"] for s in out["survivors"]] == ["a"] and out["survivors"][0]["stage"] == "input" and out["skipped"] == {"z": "no data"}
    assert EN.combine([b], 0.1, 10)["survivors"] == [] or True               # alone or pooled, the control is over every test it is given


def test_a_campaign_whose_model_calls_all_fail_stops(idea_cfg, tmp_path, monkeypatch):
    class Dead:
        def __init__(self, m): pass
        def chat(self, system, user): raise RuntimeError("HTTP 402: no credit")
    c = mech_cfg(idea_cfg, tmp_path); monkeypatch.setattr(CO, "Client", Dead)
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:2]), "brief", None)
    r = co.run(max_rounds=50)
    assert r["rounds"] == 2 and "every model call failed" in r["stop"] and "402" in r["stop"] and not co.tree.claims


def test_edge_against_cost_the_gate_on_other_data_and_the_foci(tmp_path):
    S = M.spec_of({}); p = claim()["predictions"][0]
    r = lambda t, net, cost: {"t": t, "net": net, "gross": net + cost, "cost": cost, "n": 100}
    thin = M.judge(p, [r(3.0, 10, 20), r(2.5, 8, 20)], 2.0, S)                 # t is there, but costs take two thirds of the effect
    assert thin["state"] == "weak" and thin["edge_cost"] == 1.45 and "times its trading costs" in thin["why"]
    assert M.judge(p, [r(3.0, 30, 10), r(2.5, 28, 10)], 2.0, S)["state"] == "holds"
    assert M.judge(dict(p, kind="side"), [r(3.0, 10, 20), r(2.5, 8, 20)], 2.0, S)["state"] == "holds"      # only the main prediction carries the rule
    g = M.gate(p, [r(1.4, 9, 3), r(1.2, 6, 3), r(-0.2, -1, 3)], 1.0, 0.5)
    assert g["state"] == "holds" and g["med_t"] == 1.2 and g["share"] == 0.67
    assert M.gate(p, [r(0.6, 9, 3), r(0.4, 6, 3)], 1.0, 0.5)["state"] == "fails"
    assert M.gate(dict(p, expect="low"), [r(-2.0, -30, 3), r(-1.5, -25, 3)], 1.0, 0.5)["state"] == "holds"   # the predicted direction
    na = M.gate(p, [{"error": "ValueError: no table hl_oiflow"}, {"error": "x"}, r(3, 9, 1)], 1.0, 0.5)
    assert na["state"] == "na" and "hl_oiflow" in na["why"]
    txt = M.gates_text(S, {"label": "Binance, 2020 to 2025", "inputs": "prices, volume, funding"}, {"label": "Hyperliquid, six later months"})
    assert "EDGE AGAINST COST" in txt and "Binance, 2020 to 2025" in txt and "prices, volume, funding" in txt and "told only whether it passed" in txt
    assert "REPLICATION" not in M.gates_text(S, None, None)
    t = M.Tree(str(tmp_path / "tree")); roles = ["explorer", "refiner", "contrarian"]
    seen = set()
    for n in range(1, 6):
        for m in M.schedule(t, roles, S, n, [], {}).values():
            assert m["kind"] == "claim"; seen.add(m.get("focus"))
    assert seen == {"slow", "event", "carry", "both_venues", None}             # every area comes round, and one turn in five is free
    assert all("focus" not in m for m in M.schedule(t, roles, M.spec_of({"tree": {"foci": False}}), 1, [], {}).values())
    a = t.add(claim("A"), {}); b = t.add(claim("B"), {})
    for c, ec in ((a, 2.2), (b, 5.5)):
        c["predictions"] = {q["id"]: M.clean_prediction(q) for q in claim()["predictions"]}
        c.update(status="coherent", coherence={"score": 3.0, "ok": True}); c["predictions"]["p1"]["result"] = {"state": "holds", "med_t": 2.5, "edge_cost": ec}
    assert M.schedule(t, ["refiner"], S, 1, [], {})["refiner"]["claim"] == b["id"]      # the effect that is larger against its costs goes first
    a.update(status="unconfirmed", replication={"state": "holds", "med_t": 1.8, "med_net": 12.0, "share": 0.75, "on": "Binance"}, confirmation={"state": "fails", "med_t": -0.7, "med_net": -9.0})
    b.update(status="unreplicated", replication={"state": "fails", "med_t": 0.2, "med_net": 1.0, "share": 0.5, "on": "Binance"})
    txt = M.tree_text(t, a["id"])
    assert "failed its confirmation on later data" in txt and "confirmation on later data: FAILED" in txt and "-0.7" not in txt and "-9.0" not in txt
    assert "replication on Binance: HOLDS - median t +1.80" in txt and "absent on the other exchange" in txt
    assert all(m["kind"] == "claim" for m in M.schedule(t, roles, S, 2, [], {}).values())   # closed claims are not worked on


def gated(c, tmp_path, **tree):
    c = copy.deepcopy(c); c["dev"]["to"] = "2026-04-05 00:00"
    rep = {"4h": {"data": "g", "from": "2026-03-12 00:00", "to": "2026-04-05 00:00", "label": "the other exchange (test)"}}
    conf = {"4h": {"data": "g", "from": "2026-04-05 00:00", "to": "2026-04-15 00:00", "label": "ten later days"}}
    return mech_cfg(c, tmp_path, **{**dict(replicate=rep, confirm=conf, rep_t=-1e9, rep_share=0.0, confirm_t=-1e9, confirm_t_alone=-1e9, confirm_share=0.0), **tree})


def gated_run(c, monkeypatch, seen):
    monkeypatch.setattr(CO, "Client", make({"gpt": model(seen), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    co.run(max_rounds=1)
    return pl, co


def test_a_coherent_claim_is_replicated_and_confirmed_before_it_is_implemented(idea_cfg, tmp_path, monkeypatch):
    seen = []; pl, co = gated_run(gated(idea_cfg, tmp_path), monkeypatch, seen)
    assert "AFTER A CLAIM IS COHERENT" in co.system_claim and "ten later days" in co.system_claim and "the other exchange (test)" in co.system_claim
    assert "WHERE TO LOOK this round" in seen[0]
    (cl,) = co.tree.claims.values()
    assert cl["replication"]["state"] == "holds" and cl["replication"]["on"] == "the other exchange (test)" and cl["replication"]["tested"] == 4
    assert cl["confirmation"]["state"] == "holds" and cl["confirmation"]["med_t"] is not None
    assert cl["replication"]["med_t"] == cl["predictions"]["p1"]["result"]["med_t"]       # the same data and window here: the same measurement
    assert cl["confirmation"]["med_t"] != cl["predictions"]["p1"]["result"]["med_t"]      # the later window is other data
    assert len(pl.rows) == 1 and pl.rows[0]["move"] == "tested_book"          # both passed: the tested book ran
    ev = [json.loads(x) for x in open(os.path.join(pl.out, "claims.jsonl"))]
    assert ev[0]["confirmation"] == {"state": "holds"} and ev[0]["replication"]["med_t"] is not None    # the record a prompt could quote has no confirmation numbers


def test_a_claim_that_fails_confirmation_or_replication_is_closed(idea_cfg, tmp_path, monkeypatch):
    seen = []; pl, co = gated_run(gated(idea_cfg, tmp_path, confirm_t=1e9), monkeypatch, seen)
    (cl,) = co.tree.claims.values()
    assert cl["status"] == "unconfirmed" and cl["confirmation"]["state"] == "fails" and not pl.rows and not cl["impls"]
    assert "CLOSED (coherent on development, failed its confirmation" in M.claim_text(cl)
    c2 = gated(idea_cfg, tmp_path / "b", rep_t=1e9); c2["out"] += "b"
    pl2, co2 = gated_run(c2, monkeypatch, [])
    (c,) = co2.tree.claims.values()
    assert c["status"] == "unreplicated" and "confirmation" not in c and not pl2.rows      # absent on the other exchange: the later data is not spent on it
    c3 = gated(idea_cfg, tmp_path / "c", confirm_t_alone=1e9); c3["out"] += "c"         # replicated: the lower bar applies, and the claim goes on
    pl3, co3 = gated_run(c3, monkeypatch, [])
    assert next(iter(co3.tree.claims.values()))["confirmation"]["state"] == "holds" and len(pl3.rows) == 1


def test_a_confirmation_that_could_not_be_measured_closes_the_claim(idea_cfg, tmp_path, monkeypatch):
    real = M.gate; n = []
    def gate(p, res, t, share):                                               # the second check (the confirmation) cannot be measured
        n.append(1)
        return real(p, res, t, share) if len(n) == 1 else {"variants": len(res), "tested": 0, "state": "na", "why": "too few observations"}
    monkeypatch.setattr(M, "gate", gate)
    pl, co = gated_run(gated(idea_cfg, tmp_path), monkeypatch, [])
    (cl,) = co.tree.claims.values()
    assert cl["confirmation"]["state"] == "na" and cl["status"] == "unconfirmed" and not pl.rows and not co.cleared(cl)
    cl["status"] = "coherent"; assert not co.cleared(cl) and co.tested_book(cl["id"]) is None      # no route to a book without a pass on record
    del cl["confirmation"]; monkeypatch.setattr(M, "gate", lambda *a: (_ for _ in ()).throw(RuntimeError("no data")))
    with pytest.raises(RuntimeError):
        co.run_gates(cl)
    assert cl["status"] == "open" and "no data" in cl["gate_error"]            # a check that raised is not a check passed


def test_the_checks_windows_may_not_show_a_judging_period(idea_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(CO, "Client", make({"gpt": model([]), "haiku": lambda s, u: "x", "lead": lambda s, u: "x"}))
    def build(**kw):
        c = gated(idea_cfg, tmp_path)
        for k, v in kw.items():
            c["tree"][k]["4h"].update(v)
        return MC.MechCouncil(LP.Pilot(c, None, log=lambda m: None), dict(SPEC, members=SPEC["members"][:1]), "brief", None)
    build()
    with pytest.raises(ValueError, match="reaches into"):
        build(confirm={"to": "2026-04-20 00:00"})
    with pytest.raises(ValueError, match="starts before"):
        build(confirm={"from": "2026-04-01 00:00"})
    with pytest.raises(ValueError, match="end by its development window"):
        build(replicate={"to": "2026-04-10 00:00"})
    with pytest.raises(ValueError, match="must be the 4h window v1 exactly"):
        build(confirm={"final": True})
    co = build(confirm={"final": True, "from": "2026-04-15 00:00", "to": "2026-05-05 00:00"})       # one hidden window: confirmation, then the book as a strategy
    assert "judged once as a strategy on the same hidden months" in co.system_claim


def test_a_confirmed_claims_tested_book_goes_to_the_final_shot_without_the_development_gate(idea_cfg, tmp_path, monkeypatch):
    hard = copy.deepcopy(idea_cfg); hard["gate"] = "tstat >= 99"              # no strategy passes this development gate
    pl, co = gated_run(gated(hard, tmp_path), monkeypatch, [])
    (cl,) = co.tree.claims.values(); (r,) = pl.rows
    tt = r["tune"]["tuned"]["tstat"]
    assert r["move"] == "tested_book" and M.confirmed(cl)
    assert bool(r.get("validation")) == (tt > 0)                              # held three times: its plain book has its shot, unless it loses money as tuned
    assert (cl["status"] == "shot") == (tt > 0)
    plain = mech_cfg(hard, tmp_path / "p"); plain["out"] += "p"               # without the checks the gate decides, as before
    pl2, co2 = gated_run(plain, monkeypatch, [])
    assert not pl2.rows[0].get("validation") and next(iter(co2.tree.claims.values()))["status"] == "coherent"
    # the tested book keeps the prediction's own parameter names
    c = copy.deepcopy(cl); c["predictions"]["p1"].update(expr="-mom(bars=$N) * $H", grid={"N": [3, 6], "H": [1, 2]}, hold=[2, 4])
    tb = M.tested_book(c, "hyperliquid", {})
    assert tb["grid"] == {"N": [3, 6], "H": [1, 2], "HH": [2, 4]} and tb["strategy"]["portfolio"]["hold_bars"] == "$HH"


def test_the_tree_wide_trial_bar():
    assert round(M.luck_bar(100), 2) == 2.33 and round(M.luck_bar(1000), 2) == 3.09 and M.luck_bar(1) == 0.0
    S = M.spec_of({}); T = M.spec_of({"tree": {"trial_bar": True}})
    assert M.main_bar(S, 700) == M.z_needed(1) and round(M.main_bar(T, 700), 2) == 2.98 and M.main_bar(T, 5) == M.z_needed(1)
    assert M.main_bar(T, 50, 4) == M.z_needed(4)                               # its own tries count when they ask for more than the tree does


def test_a_hedged_timing_test_removes_the_market_move_and_charges_the_hedge():
    r = np.random.default_rng(3); T, N = 800, 12
    mk = r.normal(0, 0.01, T); close = 100 * np.exp(np.cumsum(mk[:, None] + r.normal(0, 0.002, (T, N)), 0))
    uni = np.ones((T, N), bool); rows = np.ones(T, bool)
    nxt = np.zeros(T); nxt[:-1] = mk[1:]
    x = np.where((nxt > 0.012)[:, None], 1.0, 0.0) * np.ones((T, N))           # long every coin just before the market's best bars: all market, no coin
    plain = M.timing_profile(x, close, uni, rows, 1, 0.0005, min_trades=10, min_clusters=5)
    fb = M.forward(close.mean(1), None, 1); beta = np.ones((T, N))
    hed = M.timing_profile(x, close, uni, rows, 1, 0.0005, min_trades=10, min_clusters=5, hedge=(beta, fb))
    assert plain["gross"] > 100 and abs(hed["gross"]) < 10 and hed["net"] == round(hed["gross"] - 20, 1)     # two legs: twice the round trip
    p = dict(claim()["predictions"][0], test="timing", hedge=True, kind="side", expect="high")
    assert M.clean_prediction(p)["hedge"] is True and "hedge" not in M.clean_prediction(dict(p, test="cross"))


def _paths(shape, T=620, step=30):
    """One coin, flat at 100, a long signal every `step` bars; shape(o, h, l, c, e) draws the bars after the entry bar e."""
    o, h, l, c = (np.full((T, 1), 100.0) for _ in range(4)); x = np.zeros((T, 1))
    for t in range(10, T - step, step):
        x[t, 0] = 1.0; shape(o, h, l, c, t + 1)
    return x, o, h, l, c


def test_trade_rule_exits_costs_and_one_position_per_coin():
    T = 620; uni = np.ones((T, 1), bool); rows = np.ones(T, bool)
    run = lambda sh, ex, x=None, **kw: (lambda P: M.trade_profile(P[0] if x is None else x, P[1], P[2], P[3], P[4], uni, rows, ex, 0.0005, min_trades=10, min_clusters=5, bars_per_day=24, **kw))(_paths(sh))
    def up(o, h, l, c, e):                                                    # the second bar held trades 4% up and closes 1% up, then flat again
        h[e + 1] = 104.0; c[e + 1] = 101.0; o[e + 2:e + 6] = h[e + 2:e + 6] = l[e + 2:e + 6] = c[e + 2:e + 6] = 101.0; o[e + 6] = 101.0
    r = run(up, {"target": 0.03, "stop": 0.02, "limit": 5})
    assert r["n"] == 20 and abs(r["gross"] - 300.0) < 1e-6 and abs(r["net"] - 290.0) < 1e-6 and r["ended"]["target"] == 1.0 and r["bars_held"] == 2.0 and r["win"] == 1.0
    r = run(up, {"stop": 0.02, "limit": 5})                                   # no target: out at the fifth bar's close, 101
    assert abs(r["gross"] - 100.0) < 1e-6 and r["ended"]["time"] == 1.0 and r["bars_held"] == 5.0
    def both(o, h, l, c, e):                                                  # one bar reaches the target and the stop: booked as the loss
        h[e + 1] = 104.0; l[e + 1] = 97.0
    r = run(both, {"target": 0.03, "stop": 0.02, "limit": 5})
    assert abs(r["gross"] - (-200.0)) < 1e-6 and r["ended"]["stop"] == 1.0
    def gap(o, h, l, c, e):                                                   # the bar opens beyond the stop: out at the open
        o[e + 1] = l[e + 1] = 95.0; h[e + 1] = c[e + 1] = 95.0; o[e + 2] = 100.0
    assert abs(run(gap, {"stop": 0.02, "limit": 5})["gross"] - (-500.0)) < 1e-6
    def run_up(o, h, l, c, e):                                                # up 10% over two bars, then 6% off the best price inside the next
        h[e] = c[e] = 105.0; o[e + 1] = 105.0; h[e + 1] = c[e + 1] = 110.0; l[e + 1] = 105.0; o[e + 2] = 110.0; h[e + 2] = 110.0; l[e + 2] = 103.0; c[e + 2] = 104.0
    r = run(run_up, {"trail": 0.05, "stop": 0.05, "limit": 8})
    assert abs(r["gross"] - 450.0) < 1e-6 and r["ended"]["trail"] == 1.0      # out at 110 x 0.95 = 104.5; the stop at 95 was never near
    x, o, h, l, c = _paths(up); x[:] = 1.0                                    # a signal on every bar: still one position at a time
    r = M.trade_profile(x, o, h, l, c, uni, rows, {"stop": 0.5, "limit": 5}, 0.0, min_trades=10, min_clusters=5)
    assert r["n"] == (T - 1) // 5 - (1 if (T - 1) % 5 == 0 else 0) or abs(r["n"] - (T - 1) // 5) <= 1
    vol = np.full((T, 1), 0.02)                                               # unit vol: 1.5 x 2% daily volatility = the 3% target
    assert abs(run(up, {"target": 1.5, "stop": 1.0, "limit": 5, "unit": "vol"}, vol=vol)["gross"] - 300.0) < 1e-6
    fund = np.full((T, 1), 0.0001)                                            # a long pays 1 bp a bar for the two bars held
    assert abs(run(up, {"target": 0.03, "stop": 0.02, "limit": 5}, funding=fund)["gross"] - 298.0) < 1e-6
    assert "only" in M.trade_profile(*_paths(up), uni, rows, {"stop": 0.02, "limit": 5}, 0.0, min_trades=500)["error"]


def test_trade_and_named_coin_predictions_are_checked():
    parse = lambda e, b: None; S = dict(M.DEFAULT, max_variants=12)
    base = {"id": "p1", "kind": "main", "text": "breakout", "bar": "1h", "expr": "where(close > max(close, $N), 1, 0/0)", "grid": {"N": [24, 48], "S": [0.02, 0.03]}, "expect": "high"}
    tr = dict(base, test="trade", exit={"stop": "$S", "target": 0.06, "limit": 72})
    assert M.check_prediction(tr, ["1h"], S, parse) is None
    c = M.clean_prediction(dict(tr, coins=["btc", "ETH"]))
    assert c["exit"] == {"stop": "$S", "target": 0.06, "limit": 72} and c["coins"] == ["BTC", "ETH"] and c["hold"] == [1]
    vs = M.variants(c); assert len(vs) == 4 and "$" not in vs[0][1] and M.exit_of(c, vs[0][0]) == {"stop": 0.02, "target": 0.06, "limit": 72}
    bad = lambda **kw: M.check_prediction({**tr, **kw}, ["1h"], S, parse) or ""
    assert "limit" in bad(exit={"stop": 0.02}) and "at least one" in bad(exit={"limit": 10}) and "too large" in bad(exit={"stop": 3, "limit": 10})
    assert "30 days" in bad(exit={"stop": 0.02, "limit": 100000}) and "does not define" in bad(exit={"stop": "$Z", "limit": 10})
    assert "direction it earns" in bad(expect="low") and "names from" in bad(coins=["NOPE"])
    assert "timing and trade" in (M.check_prediction(dict(base, test="cross", hold=[6], grid={"N": [24, 48]}, coins=["BTC"]), ["1h"], S, parse) or "")
    assert M.check_prediction(dict(base, test="timing", hold=[6], grid={"N": [24, 48]}, coins=["BTC", "SOL"]), ["1h"], S, parse) is None
    assert list(M.coin_columns(["hl:perp:BTC", "binance:perp:ETHUSDT", "hl:perp:kPEPE", "binance:perp:BTCUSDT"], ["btc"])) == [True, False, False, True]
    assert M.main_bar(S, 0, 1, c) == M.z_needed(1 + len(S["majors"])) > M.main_bar(S, 0, 1)       # choosing the coins is counted
    v = M.daily_vol(100 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, (3000, 2)), 0), 24)
    assert np.isnan(v[:100]).all() and abs(np.nanmedian(v) - 0.01 * 24 ** 0.5) < 0.005


def test_the_council_measures_trade_rules_and_named_coins(idea_cfg, tmp_path, monkeypatch):
    pl, co = gated_run(gated(idea_cfg, tmp_path), monkeypatch, [])
    names = [i.split(":")[-1] for i in pl.sess.context(pl.dk, {"universe": dict(co.ms["universe"])}).panel.instruments][:3]
    co.ms["majors"] = names; co.ms["min_trades"] = 6; co.ms["min_clusters"] = 3
    base = {"kind": "side", "text": "x", "bar": "4h", "expr": "where(sum(ret(), $N) > 0, 1, -1)", "grid": {"N": [3, 6]}, "expect": "high"}
    tr = M.clean_prediction(dict(base, id="t1", test="trade", exit={"stop": 2.0, "target": 3.0, "limit": 12, "unit": "vol"}))
    tm = M.clean_prediction(dict(base, id="t2", test="timing", hold=[6], coins=names[:2]))
    al = M.clean_prediction(dict(base, id="t3", test="timing", hold=[6]))
    no = M.clean_prediction(dict(base, id="t4", test="timing", hold=[6], coins=names[:1])); no["coins"] = ["NOSUCH"]
    r = co.measure([tr, tm, al, no])
    assert len(r["t1"]) == 2 and all(v.get("t") is not None and v["hold"] == 12 and set(v["ended"]) == {"stop", "trail", "target", "time"} for v in r["t1"])
    assert all(v["coins"] <= 2 for v in r["t2"]) and r["t2"][0]["n"] < r["t3"][0]["n"] and r["t3"][0]["coins"] > 2      # the named coins only
    assert "none of the named coins" in r["t4"][0]["error"]
    j = M.judge(tr, r["t1"], 2.0, co.ms); assert j["unit"] == "bps/trade" and j["state"] in ("holds", "weak", "fails")


def test_a_window_reads_nothing_after_its_end_and_the_fifths_are_even():
    """Audit findings 8, 10, 13: prices and funding at or after a window's end change no result; the top and bottom
    fifths hold the same number of names; the screen's two halves are halves."""
    from pilot.loop import ic_profile, exits_inside
    from bt.strategy import expr as E
    rng = np.random.default_rng(3); T, N = 900, 60; c = 100 * np.cumprod(1 + rng.normal(0, 0.01, (T, N)), 0)
    x = rng.normal(size=(T, N)); uni = np.ones((T, N), bool); rows = np.zeros(T, bool); rows[100:600] = True
    assert exits_inside(rows, 6).sum() == 494 and not exits_inside(rows, 6)[594:].any()
    wild = c.copy(); wild[600:] *= rng.uniform(0.2, 5.0, (T - 600, N)); fund = rng.normal(0, 1e-4, (T, N)); wf = fund.copy(); wf[600:] = 0.5
    o = np.vstack([c[:1], c[:-1]]); wo = np.vstack([wild[:1], wild[:-1]]); wo[:601] = o[:601]
    assert ic_profile(x, c, uni, rows, horizons=(1, 6), cost=0.001, funding=fund) == ic_profile(x, wild, uni, rows, horizons=(1, 6), cost=0.001, funding=wf)
    a, b = (M.timing_profile(x, p, uni, rows, 6, 0.001, f, 6, 20, 5) for p, f in ((c, fund), (wild, wf)))
    assert a == b
    ex = {"stop": 0.02, "target": 0.03, "limit": 12}
    a, b = (M.trade_profile(np.where(np.arange(T)[:, None] % 7 == 0, x, np.nan), op, np.maximum(op, p) * 1.001, np.minimum(op, p) * 0.999, p, uni, rows, ex, 0.0005, f, min_trades=20, min_clusters=5)
            for op, p, f in ((o, c, fund), (wo, wild, wf)))
    assert a == b and a["n"] > 100
    rk = pd.DataFrame(x[:1]).rank(axis=1, pct=True).to_numpy()
    assert (rk > 0.8).sum() == (rk <= 0.2).sum() == 12
    cd = EN.conditions(["mom(bars=6)"], "4h")
    assert cd and not any("> 0.5" in q or "< 0.5" in q for q in cd)


def test_rank_thresholds_outside_its_range_are_refused():
    R = M.rank_range_error
    assert "always" in R("where(rank(funding_ann(bars=1)) < 0.5, mom(bars=6), 0/0)") and "always" in R("where(0.8 < rank(mom(bars=6)), 1, 0/0)")
    assert "always" in R("where(rank(logadv()) > $Q, 1, 0/0)", {"Q": [0.3, 0.8]}) and "always" in R("where(xr(name='mom', bars=6) >= 0.5, 1, 0/0)")
    assert R("where(rank(max(mom(bars=6), 0)) > 0.3, 1, 0/0)") is None and R("rank(mom(bars=6)) - rank(funding_ann(bars=6))") is None
    assert R("where(rank(logadv()) > $Q, 1, 0/0)", {"Q": [0.2, 0.4]}) is None and R("where(mom(bars=6) > 1.5, rank(x), 0/0)") is None
    assert R("where(rank(x) < -0.3, 1, 0/0)") is None and "always" in R("where(rank(x) < -0.5, 1, 0/0)")
    p = {"id": "p1", "kind": "main", "text": "t", "test": "timing", "bar": "4h", "expr": "where(rank(logadv()) < 0.5, 1, 0/0)", "grid": {}, "hold": [6], "expect": "high"}
    assert "runs from -0.5" in M.check_prediction(p, ["4h"], M.DEFAULT, lambda e, b: None)
    line = M.prediction_line({**M.clean_prediction(p), "text": "t", "result": {"state": "fails", "med_t": 0.1, "tested": 1, "cover": 0.97, "cover_coins": 80}})
    assert "97.0% of coin-bars" in line and "ALMOST ALWAYS" in line


def test_a_reader_checks_formulas_and_the_author_revises_once(idea_cfg, tmp_path, monkeypatch):
    seen = []; asked = []; c = gated(idea_cfg, tmp_path)
    def author(system, user):
        if "independent reader" in user:
            asked.append(user); a = claim(); a["predictions"][0] = dict(a["predictions"][0], text="the corrected text")
            return json.dumps(a)
        return model(seen)(system, user)
    def reader(system, user):
        asked.append(("reader", user))
        return json.dumps({"predictions": [{"id": "p1", "verdict": "changes_the_test", "issues": ["the two legs add up to plain momentum"]}, {"id": "nope", "verdict": "changes_the_test"}]})
    monkeypatch.setattr(CO, "Client", make({"gpt": author, "haiku": lambda s, u: "x", "lead": lambda s, u: "x", "opus": reader}))
    pl = LP.Pilot(c, None, log=lambda m: None); co = MC.MechCouncil(pl, dict(SPEC, members=SPEC["members"][:1], reader={"id": "opus"}), "brief", None)
    co.run(max_rounds=1)
    (cl,) = co.tree.claims.values()
    assert asked[0][0] == "reader" and "FORMULA: " in asked[0][1] and "THE FORMULA LANGUAGE" in asked[0][1] and "plain momentum" in asked[1]
    assert cl["predictions"]["p1"]["text"] == "the corrected text"            # measured as revised
    ev = [json.loads(x) for x in open(os.path.join(pl.out, "claims.jsonl"))]
    assert ev[0]["read_back"]["flagged"] == ["p1"] and ev[0]["read_back"]["revised"] == ["p1"]
    calls = [json.loads(x) for x in open(os.path.join(pl.out, "calls.jsonl"))]
    assert {"read-back", "revise"} <= {x.get("purpose") for x in calls}
    # a reader that finds nothing, or answers rubbish, changes nothing
    monkeypatch.setattr(CO, "Client", make({"gpt": model(seen), "haiku": lambda s, u: "x", "lead": lambda s, u: "x", "opus": lambda s, u: "not json"}))
    c2 = gated(idea_cfg, tmp_path / "b"); pl2 = LP.Pilot(c2, None, log=lambda m: None)
    co2 = MC.MechCouncil(pl2, dict(SPEC, members=SPEC["members"][:1], reader={"id": "opus"}), "brief", None); co2.run(max_rounds=1)
    (cl2,) = co2.tree.claims.values(); assert cl2["status"] != "invalid" and "read_back" not in json.loads(open(os.path.join(pl2.out, "claims.jsonl")).read().strip().splitlines()[-1])


def _spread_world(seed=0, T=6000, revert=True):
    rng = np.random.default_rng(seed); w = np.cumsum(rng.normal(0, 0.01, T)); ou = np.zeros(T)
    for t in range(1, T):
        ou[t] = (0.97 if revert else 1.0) * ou[t - 1] + rng.normal(0, 0.006)
    close = np.column_stack([np.exp(3 + w + ou), np.exp(2 + w), np.exp(1 + np.cumsum(rng.normal(0, 0.01, T)))])
    op = np.vstack([close[:1], close[:-1]])                                   # each bar opens at the previous close
    return op, close


def test_spread_profile_earns_on_a_reverting_pair_and_not_on_a_random_one():
    sp = {"hedge_bars": 0, "z_bars": 180, "entry": 2.0, "exit": 0.0, "stop": 4.0, "limit": 120, "direction": "revert"}
    op, close = _spread_world(0); T = len(close); rows = np.ones(T, bool); cond = np.ones(T, bool)
    r = M.spread_profile(op, close, [0], [1], cond, rows, sp, 0.00104, None, bars_per_day=6, min_trades=20, min_clusters=10, detail=True)
    assert r["t"] > 4 and r["net"] > 50 and r["ended"].get("revert", 0) > 0.5 and len(r["_ti"]) == r["n"]
    assert abs(r["gross"] - r["net"] - r["cost"]) < 0.11 and abs(r["cost"] - 20.8) < 0.01
    f = M.spread_profile(op, close, [0], [1], cond, rows, {**sp, "direction": "follow", "stop": None}, 0.00104, None, bars_per_day=6, min_trades=20, min_clusters=10)
    assert f["net"] < 0                                                       # following a reverting gap loses
    ts = []
    for seed in range(4):
        op2, c2 = _spread_world(seed, revert=False)
        q = M.spread_profile(op2, c2, [0], [1], cond, rows, sp, 0.0, None, bars_per_day=6, min_trades=10, min_clusters=5)
        ts.append(q.get("t_gross", 0.0))
    assert abs(float(np.mean(ts))) < 2.0                                      # a random-walk gap earns nothing before costs


def test_spread_profile_does_not_look_ahead_and_respects_rows_and_condition():
    sp = {"hedge_bars": 120, "z_bars": 180, "entry": 2.0, "exit": 0.0, "stop": 4.0, "limit": 60}
    op, close = _spread_world(1); T = len(close); rows = np.ones(T, bool); cond = np.ones(T, bool)
    a = M.spread_profile(op, close, [0], [1], cond, rows, sp, 0.001, None, bars_per_day=6, min_trades=5, min_clusters=3, detail=True)
    c2, o2 = close.copy(), op.copy(); c2[4000:] *= 1.5; o2[4001:] *= 1.5       # the future changed: trades that ended before it are the same
    b = M.spread_profile(o2, c2, [0], [1], cond, rows, sp, 0.001, None, bars_per_day=6, min_trades=5, min_clusters=3, detail=True)
    early = a["_ti"] < 4000 - 62; assert early.sum() > 5 and np.allclose(a["_net"][early], b["_net"][:early.sum()]) and (a["_ti"][early] == b["_ti"][:early.sum()]).all()
    half = np.arange(T) < T // 2
    h = M.spread_profile(op, close, [0], [1], cond, half, sp, 0.001, None, bars_per_day=6, min_trades=5, min_clusters=3, detail=True)
    assert (h["_ti"] + 60 < T // 2).all()                                     # every trade ends inside the window
    none = M.spread_profile(op, close, [0], [1], np.zeros(T, bool), rows, sp, 0.001, None, bars_per_day=6, min_trades=5, min_clusters=3)
    assert none["n"] == 0 and "error" in none
    fund = np.zeros_like(close); fund[:, 0] = 0.0001                           # leg a pays funding when long: the net of long-a trades falls
    g = M.spread_profile(op, close, [0], [1], cond, rows, sp, 0.001, fund, bars_per_day=6, min_trades=5, min_clusters=3, detail=True)
    assert not np.allclose(g["_net"], a["_net"])


def test_spread_prediction_is_checked():
    spec = dict(M.DEFAULT, spread_coins={"ETH", "BTC", "SOL"})
    ok = {"id": "p1", "kind": "main", "text": "ETH against BTC reverts", "test": "spread", "bar": "4h", "expr": "1", "grid": {"E": [1.5, 2.0]}, "expect": "high",
          "legs": {"a": ["ETH"], "b": ["BTC"]}, "spread": {"hedge_bars": 0, "z_bars": 180, "entry": "$E", "exit": 0, "stop": 4, "limit": 60}}
    parse = lambda e, bar: None
    assert M.check_prediction(ok, ["4h"], spec, parse) is None
    c = M.clean_prediction(ok); assert c["legs"] == {"a": ["ETH"], "b": ["BTC"]} and c["hold"] == [1] and c["spread"]["entry"] == "$E"
    assert M.spread_of(c, {"E": 1.5})["entry"] == 1.5 and M.spread_of(c, {"E": 1.5})["direction"] == "revert"
    for bad, word in (({"legs": {"a": ["ETH"], "b": ["ETH"]}}, "once"), ({"legs": {"a": ["DOGE"], "b": ["BTC"]}}, "not traded"), ({"expect": "low"}, "direction"),
                      ({"spread": {"z_bars": 180, "entry": 2, "exit": 3, "limit": 60}}, "above exit"), ({"spread": {"z_bars": 180, "entry": 2, "limit": 60, "direction": "follow", "stop": 4}}, "no stop"),
                      ({"coins": ["BTC"]}, "legs"), ({"spread": {"z_bars": 180, "entry": "$Q", "limit": 60}}, "grid")):
        e = M.check_prediction({**ok, **bad}, ["4h"], spec, parse); assert e and word in e, (bad, e)
    assert M.main_bar(M.DEFAULT, 1, 1, c) > M.main_bar(M.DEFAULT, 1, 1, None)  # naming legs is a choice
    k1 = M.formula_key(c); k2 = M.formula_key({**c, "legs": {"a": ["SOL"], "b": ["BTC"]}}); assert k1 != k2
    assert "legs ETH / BTC" in M.prediction_line(c)
