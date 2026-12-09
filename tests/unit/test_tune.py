"""Ideas with a grid: placeholders and grid checks, the walk-forward tuner (out of sample for the parameters), the
breadth rule, and the council flow: the tuned result is judged, the pick is validated, one shot per idea."""
import copy, json, os
import numpy as np, pandas as pd, pytest
from pilot import loop as LP, council as CO, tune as TU
from test_pilot import cfg, strat  # noqa: F401
from test_council import Fake, make, lead_fn, SPEC

SP = dict(TU.DEFAULT, every_days=7, min_history_days=10, lookback_days=14, min_obs=5, min_variants=2, max_variants=9)


def idea(expr="-mom(bars=$L)", grid=None, name="reversal", hold="$H"):
    s = strat(expr, name="T"); s["portfolio"]["hold_bars"] = hold
    return json.dumps({"idea": name, "hypothesis": "h", "differs_from_earlier": "d", "strategy": s, "grid": grid or {"L": [3, 6, 12], "H": [2, 4]}})


def test_placeholders_grid_checks_and_expansion():
    t = strat("-mom(bars=$L) * $K", name="T"); t["portfolio"]["hold_bars"] = "$H"
    g = {"L": [3, 6], "K": [0.5, 2.0], "H": [2, 4]}
    assert TU.places(t) == {"L", "K", "H"} and TU.check_grid(t, g, SP) is None
    v = TU.expand(t, g)
    assert len(v) == 8 and v[0][0] == {"L": 3, "K": 0.5, "H": 2}
    s = v[-1][1]
    assert s["signal"]["expr"] == "-mom(bars=6) * 2" and s["portfolio"]["hold_bars"] == 4 and isinstance(s["portfolio"]["hold_bars"], int)
    assert "[L=6, K=2, H=4]" in s["name"] and "$" not in json.dumps(s)
    assert "does not define" in TU.check_grid(t, {"L": [3, 6], "H": [2, 4]}, SP)
    assert "does not use" in TU.check_grid(t, dict(g, Z=[1, 2]), SP)
    assert "2 to 5 different" in TU.check_grid(t, dict(g, L=[3]), SP) and "2 to 5 different" in TU.check_grid(t, dict(g, L=[3, 3]), SP)
    assert "combinations" in TU.check_grid(t, {"L": [1, 2, 3, 4, 5], "K": [1, 2, 3], "H": [2, 4]}, SP)
    assert "needs a 'grid'" in TU.check_grid(t, None, SP)
    assert TU.idea_key(" Funding-Carry  v2 ") == "funding carry v2"


def test_walk_forward_picks_on_the_past_only():
    days = np.arange(20000, 20200); rng = np.random.default_rng(0)
    a = np.where(days < 20100, 0.01, -0.01) + rng.normal(0, 0.002, 200)      # A pays in the first half, B in the second
    D = pd.DataFrame({"0": a, "1": -a}, index=days)
    spec = dict(TU.DEFAULT, every_days=20, min_history_days=40, lookback_days=40, min_obs=10)
    wf = TU.walk_forward(D, spec, switch_cost=0.05)
    x = wf["series"]
    assert x.index[0] == 20040 and x.index[-1] == 20199 and wf["final"] == 1 and wf["switches"] == 1
    picks = [p["pick"] for p in wf["picks"]]
    assert picks[:3] == [0, 0, 0] and picks[-2:] == [1, 1]
    sw = next(p["day"] for p in wf["picks"] if p["pick"] == 1)
    assert sw >= 20120                                                        # the past must show B first: the tuner pays for the turn
    assert abs(x[sw] - (D["1"][sw] - 0.05)) < 1e-12                           # the switch is charged
    assert (x[(x.index >= 20100) & (x.index < sw)] < 0).mean() > 0.9          # those days it still held A: no hindsight
    m = TU.metrics(x)
    assert m["days"] == 160 and m["net"] < float(D.max(axis=1)[x.index].mean() * 36500)
    assert "too short" in TU.walk_forward(D.iloc[:30], spec)["error"]
    nan = D.copy(); nan.loc[nan.index < 20150, "1"] = np.nan                  # a variant that starts late cannot be picked before it has history
    assert all(p["pick"] == 0 for p in TU.walk_forward(nan, spec)["picks"] if p["day"] < 20160)


@pytest.fixture()
def idea_cfg(cfg):
    Fake.prompts = []
    c = copy.deepcopy(cfg)
    c["holdout"] = {"windows": []}; c["pass"] = "all(confirm, net > -1000) and robust(delay_bars=1).net > -1000"
    c.update(folds={"min_days": 5, "min_folds": 1, "min_share": 0.0}, budget={"proposals": 9, "usd": 5.0}, tune=dict(SP, breadth=0.0))
    return LP.load_config(c)


def run(c, models, monkeypatch, rounds=1):
    monkeypatch.setattr(CO, "Client", make(models))
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, SPEC, "brief", None)
    co.run(max_rounds=rounds)
    return pl, co


def test_an_idea_is_tuned_judged_on_the_tuned_result_and_validated_once(idea_cfg, monkeypatch):
    lead = lead_fn([{"notes": "n", "next": {"explorer": "e", "refiner": "r", "contrarian": "c"}}])
    models = {"gpt": lambda s, u: idea(), "sonnet": lambda s, u: idea("-mom(bars=$L) - 0.1 * mom(bars=3)", {"L": [4, 8], "H": [2, 4]}),
              "qwen": lambda s, u: idea("rank(vsurge()) - rank(funding_ann(bars=$L))", {"L": [6, 18], "H": [3, 6]}, name="volume vs funding"),
              "haiku": lambda s, u: "x", "lead": lead}
    pl, co = run(idea_cfg, models, monkeypatch)
    a, b, c = pl.rows
    assert "IDEAS AND GRIDS" in co.system and '"grid"' in co.system and "strategy file>}}}" not in co.system
    assert all(r["status"] == "ok" for r in pl.rows), [r.get("error") for r in pl.rows]
    t = a["tune"]
    assert a["idea"] == "reversal" and t["variants"] == 6 and 0 <= t["positive"] <= 6 and t["picks"] and t["tuned"]["days"] > 5
    assert t["final"] in [p["combo"] for p in [{"combo": dict(L=l, H=h)} for l in (3, 6, 12) for h in (2, 4)]]
    s = a["strategy"]                                                         # the row's strategy is the pick: plain numbers, a recorded run
    assert "$" not in json.dumps(s) and s["portfolio"]["hold_bars"] == t["final"]["H"] and a["dev_run"]
    assert f"bars={t['final']['L']})" in s["signal"]["expr"]
    d = pd.read_parquet(os.path.join(idea_cfg["out"], "dev_daily.parquet"))["1"].dropna()
    assert len(d) == t["tuned"]["days"] and abs(TU.metrics(d)["net"] - t["tuned"]["net"]) < 1e-6   # the tuned returns are the row's daily returns
    assert a.get("validation") and "validation" not in b and "has had its validation shot" in b["stage"] or "validation shot this round: #1" in b["stage"]
    assert c["idea"] == "volume vs funding" and (c.get("validation") or "same idea" in c["stage"] or "family" in c["stage"])
    co2 = CO.Council(pl, SPEC, "brief", None)
    txt = co2.extra()
    assert "THE IDEAS SO FAR" in txt and "'reversal': 2 implementations (#1, #2)" in txt and "CLOSED: #1 went to validation" in txt
    table = co2.history([LP.visible(r) for r in pl.rows])
    assert "TUNED walk-forward" in table and "combinations profitable over development" in table and "idea: reversal" in table
    assert "not the judged result" in table


def test_breadth_and_gate_use_the_grid_and_the_tuned_result(idea_cfg, monkeypatch):
    c = LP.load_config(dict(idea_cfg, tune=dict(SP, breadth=1.01)))           # no grid can be that broad
    lead = lead_fn([{"notes": "n", "next": {"explorer": "e"}}])
    models = {"gpt": lambda s, u: idea(), "haiku": lambda s, u: "x", "lead": lead}
    monkeypatch.setattr(CO, "Client", make(models))
    pl = LP.Pilot(c, None, log=lambda m: None)
    CO.Council(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None).run(max_rounds=1)
    r = pl.rows[0]
    assert r["status"] == "ok" and not r["gate"] and "not broadly profitable" in r["stage"] and "validation" not in r
    c2 = LP.load_config(dict(idea_cfg, gate="net > 100000", out=idea_cfg["out"] + "2", campaign="t2"))
    pl2 = LP.Pilot(c2, None, log=lambda m: None)
    CO.Council(pl2, dict(SPEC, members=SPEC["members"][:1]), "brief", None).run(max_rounds=1)
    assert "walk-forward-tuned result did not pass the gate" in pl2.rows[0]["stage"]


def test_bad_grids_go_back_for_repair(idea_cfg, monkeypatch):
    lead = lead_fn([{"notes": "n", "next": {"explorer": "e"}}])
    bad = json.dumps({"idea": "x", "hypothesis": "h", "strategy": strat("-mom(bars=$L)", name="T")})          # no grid
    models = {"gpt": lambda s, u: bad, "haiku": lambda s, u: idea(name="x"), "lead": lead}
    monkeypatch.setattr(CO, "Client", make(models))
    pl = LP.Pilot(idea_cfg, None, log=lambda m: None)
    CO.Council(pl, dict(SPEC, members=SPEC["members"][:1]), "brief", None).run(max_rounds=1)
    r = pl.rows[0]
    assert r["repaired"] and r["status"] == "ok" and "needs a 'grid'" in r["errors"][0] and r["tune"]["variants"] == 6
    assert any("The idea below was rejected" in p for p in Fake.prompts)


def test_the_idea_council_files_data_requests_and_uses_named_formulas(idea_cfg, monkeypatch, tmp_path):
    """Members of the idea council file data requests (alone or with an idea); the steward defines a named formula that
    a later idea uses as d_<name>(); requests count as activity, not as failed proposals."""
    state = {"n": 0}

    def gpt(s, u):
        state["n"] += 1
        if state["n"] == 1:                                                   # a request only
            return json.dumps({"idea": "liquidation cascades", "strategy": None,
                               "data_needed": {"what": "liquidations by side", "frequency": "hourly", "venues": ["hyperliquid"], "why": "cascades"}})
        return idea("-rank(d_slowmom()) * $K + 0 * mom(bars=$L)", {"K": [1, 2], "L": [3, 6], "H": [2, 4]}, name="named slow momentum")

    def stew(s, u):
        assert "- R1: liquidations by side" in u and "idea liquidation cascades" in u
        return json.dumps({"derive": [{"name": "d_slowmom", "formula": "mom(bars=12)", "doc": "slow momentum", "requests": []}],
                           "decline": [{"request": "R1", "why": "no connector for this venue's history yet"}]})
    lead = lead_fn([{"notes": "n", "next": {"explorer": "e"}}] * 3)
    models = {"gpt": gpt, "haiku": lambda s, u: "x", "lead": lead, "stew": stew}
    monkeypatch.setattr(CO, "Client", make(models))
    spec = dict(SPEC, members=SPEC["members"][:1], steward={"id": "stew"}, data_desk={"dir": str(tmp_path / "desk"), "usd_max": 10, "steward_every": 1})
    pl = LP.Pilot(idea_cfg, None, log=lambda m: None)
    co = CO.Council(pl, spec, "brief", None)
    assert "DATA REQUESTS" in co.system and "DATA\nConnectors" in co.extra()
    r1 = co.one_round()
    assert r1["proposals"] == [] and r1["requests"] == ["R1"] and any("declined" in x for x in r1["data"])
    assert co.desk.requests()[0]["status"] == "declined" and "d_slowmom" in co.desk.derived()
    r2 = co.one_round()
    row = pl.rows[0]
    assert row["status"] == "ok", row.get("errors")
    assert "d_slowmom" not in json.dumps(row["strategy"]) and "mom(bars=12)" in row["strategy"]["signal"]["expr"]
    assert r2["proposals"] == [1]
    assert any("d_slowmom(): slow momentum" in p for p in Fake.prompts)                # the members see the named formula


def test_universe_limits_keep_books_tradable_on_the_smaller_exchange(idea_cfg):
    c = LP.load_config(dict(idea_cfg, universe_limits={"max_top_n_by_adv": 80, "max_min_names": 30}))
    pl = LP.Pilot(c, None, log=lambda m: None)
    s = strat("-mom(bars=6)", name="u"); s["universe"].pop("top_n_by_adv", None)
    assert "top_n_by_adv of at most 80" in pl.check(copy.deepcopy(s), dry=True)
    s["universe"]["top_n_by_adv"] = 60; s["portfolio"]["min_names"] = 40
    assert "min_names must be at most 30" in pl.check(copy.deepcopy(s), dry=True)
    s["portfolio"]["min_names"] = 6
    assert pl.check(copy.deepcopy(s), dry=True) is None
