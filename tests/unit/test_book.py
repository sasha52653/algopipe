"""Walk-forward folds on development, and the book: uncorrelated development passers at equal risk, shown to the
council on development, judged once on validation with its figures kept out of every prompt, enrolled as a group."""
import copy, json, os
import numpy as np, pandas as pd, pytest
from pilot import loop as LP, council as CO, book as BK, proposers as PR
from test_pilot import cfg, strat, A, B, C  # noqa: F401
from test_council import Fake, make, ans, lead_fn, SPEC
from bt.util import BAR_NS


def test_fold_check_counts_positive_years():
    t = pd.date_range("2023-01-01", "2026-03-01", freq="4h", tz="UTC").as_unit("ns").asi8
    yr = pd.to_datetime(t, utc=True).year
    net = np.where(yr == 2024, -1e-4, 1e-4).astype(float)
    b = pd.DataFrame({"time": t[1:], "net": net[1:]})
    f = LP.fold_check(b, "4h", {"min_share": 0.67, "min_days": 90, "min_folds": 3})
    assert {k: f[k] for k in ("positive", "of", "need", "ok")} == {"positive": 2, "of": 3, "need": 3, "ok": False} and set(f["years"]) == {"2023", "2024", "2025"}   # 2026: 59 days, no fold
    assert LP.fold_check(b, "4h", {"min_share": 0.6, "min_days": 90})["ok"]
    assert not LP.fold_check(b[yr[1:] == 2025], "4h", {"min_share": 0.5})["ok"]            # one fold, three needed


def test_fold_check_caps_one_year_share():
    t = pd.date_range("2023-01-01", "2026-03-01", freq="4h", tz="UTC").as_unit("ns").asi8
    yr = pd.to_datetime(t, utc=True).year
    spec = {"min_share": 0.67, "min_days": 90, "min_folds": 3, "max_year_share": 0.5}
    even = pd.DataFrame({"time": t[1:], "net": np.full(len(t) - 1, 1e-4)})
    f = LP.fold_check(even, "4h", spec)
    assert f["ok"] and f["top_share"] < 0.5
    hot = pd.DataFrame({"time": t[1:], "net": np.where(yr[1:] == 2025, 1e-3, 1e-5)})       # positive every year, 2025 dominates
    f = LP.fold_check(hot, "4h", spec)
    assert f["positive"] == f["of"] == 3 and f["top_year"] == "2025" and f["top_share"] > 0.9 and not f["ok"]
    assert LP.fold_check(hot, "4h", {k: v for k, v in spec.items() if k != "max_year_share"})["ok"]   # off unless set


def test_book_selection_weights_and_verdict():
    rng = np.random.default_rng(0); d = pd.date_range("2025-01-01", periods=400, freq="D")
    a = rng.normal(0.001, 0.01, 400); b = a + rng.normal(0, 0.002, 400); c = rng.normal(0.001, 0.02, 400); e = rng.normal(0.001, 0.01, 400)
    daily = pd.DataFrame({"1": a, "2": b, "3": c, "4": e}, index=d)
    spec = BK.spec_of({})
    m = BK.select([{"n": 1, "t": 2.5}, {"n": 2, "t": 3.0}, {"n": 3, "t": 2.1}, {"n": 4, "t": 2.2}, {"n": 9, "t": 5.0}], daily, spec)
    assert [x["n"] for x in m] == [2, 4, 3]                                 # 1 is the same idea as 2; 9 has no returns
    w = {x["n"]: x["weight"] for x in m}
    assert abs(sum(w.values()) - 1) < 1e-3 and w[3] < w[2] and abs(w[3] / w[4] - 0.5) < 0.1    # twice the volatility, half the weight
    x = BK.combine(daily, m); st = BK.stats(x)
    assert st["days"] == 400 and st["t"] > 0 and "2025" in st["by_year"]
    by_day = BK.stats(pd.Series(x.to_numpy(), index=(d - pd.Timestamp("1970-01-01")).days))          # day numbers, as pilot.loop.daily gives
    assert set(by_day["by_year"]) == {"2025", "2026"}
    v = BK.verdict(daily, m, spec)
    assert v["pass"] == (st["t"] >= 1.0 and max(v["member_shares"].values()) <= 0.5)
    bad = BK.verdict(-daily.abs(), m, spec)
    assert not bad["pass"] and "needs > 0" in " ".join(bad["reasons"])
    assert "3 members" not in " ".join(BK.verdict(daily, m[:2], spec)["reasons"]) and "2 members" in " ".join(BK.verdict(daily, m[:2], spec)["reasons"])
    assert "no members yet" in BK.dev_text([], {}, spec, {})


@pytest.fixture()
def wf_cfg(cfg):
    """Validation is the final judgement (no holdout), folds and a book."""
    Fake.prompts = []
    c = copy.deepcopy(cfg)
    c["holdout"] = {"windows": []}; c["pass"] = "all(confirm, net > -1000) and robust(delay_bars=1).net > -1000"
    c.update(folds={"min_days": 5, "min_folds": 1, "min_share": 0.5}, book={"min_members": 1, "min_t": -100, "max_member_share": 1.0, "min_overlap_days": 5},
             probation=True, paper_enroll=os.path.join(c["out"], "enroll"), budget={"proposals": 6, "usd": 5.0})
    return LP.load_config(c)


def test_the_council_builds_a_book_and_judges_it_once(wf_cfg, monkeypatch):
    c = wf_cfg
    models = {"gpt": lambda s, u: ans(A), "sonnet": lambda s, u: ans(B), "qwen": lambda s, u: ans(C), "haiku": lambda s, u: "x",
              "lead": lead_fn([{"notes": "n", "next": {"explorer": "e", "refiner": "r", "contrarian": "c"}}])}
    monkeypatch.setattr(CO, "Client", make(models))
    pl = LP.Pilot(c, None, log=lambda m: None)
    co = CO.Council(pl, SPEC, "brief", None)
    out = co.run(max_rounds=1)
    rows = pl.rows
    assert all("folds" in r and r["folds"]["of"] >= 1 for r in rows if r["status"] == "ok")
    sent = [r["n"] for r in rows if r.get("validation")]
    assert sent and out["book"]["members"] and set(out["book"]["members"]) <= set(sent)
    j = json.load(open(os.path.join(c["out"], "book.json")))["judgements"]
    assert len(j) == 1 and j[0]["validation"]["days"] > 5 and abs(sum(m["weight"] for m in j[0]["members"]) - 1) < 1e-3
    assert j[0]["pass"] == out["book"]["passed"]
    if j[0]["pass"]:                                                         # every member enrolled as one group, on probation
        for m in j[0]["members"]:
            e = json.load(open(os.path.join(c["paper_enroll"], f"dd-{m['n']}.json".replace("dd", c["campaign"]))))
            assert e["group"] == {"name": f"{c['campaign']}-book", "weight": m["weight"]} and e["probation"] is True
    assert pl.judge_book()["time"] == j[0]["time"]                           # the same membership is not judged again
    assert any("THE BOOK (development" in p for p in Fake.prompts)
    v = j[0]["validation"]
    assert all(f"net {v['net']}" not in p and f"t {v['t']}," not in p for p in Fake.prompts)   # validation figures stay out of prompts


def test_a_strategy_failing_the_folds_is_not_validated(wf_cfg, monkeypatch):
    c = dict(wf_cfg, folds={"min_days": 5, "min_folds": 9, "min_share": 0.5})    # nine folds needed: nothing has them
    c["budget"] = {"proposals": 1, "usd": 1.0}
    pl = LP.Pilot(LP.load_config(c), PR.ScriptedProposer([A]), log=lambda m: None)
    pl.run()
    r = pl.rows[0]
    assert not r.get("validation") and "walk-forward rule" in r["stage"] and "of at least 9" in r["stage"]
    assert pl.book_members() == [] and "no members yet" in pl.book_text()


def test_the_screen_measures_every_input_and_controls_false_discoveries(wf_cfg):
    from pilot import screen as SC
    assert SC.bh([0.001, 0.2, 0.04, 0.9], 0.1) == [True, False, True, False] and SC.bh([0.01, 0.02, 0.03], 0.1) == [True, True, True]
    assert "mom(bars=6)" in SC.candidates("4h") and "liq(bars=3, side='long')" in SC.candidates("4h") and "mom(bars=30)" in SC.candidates("1d")
    c = dict(wf_cfg, screen={"q": 0.9, "top": 5, "universe": {"min_adv_usd": 0, "min_history_days": 5}})
    pl = LP.Pilot(LP.load_config(c), None, log=lambda m: None)
    sc = pl.screen("4h")
    assert sc["tests"] > 50 and sc["candidates"] > 20 and all(r["net"] > 0 and 0 <= r["years_held"] <= r["years"] for r in sc["survivors"])
    assert any("liq(" in k for k in sc["skipped"])                           # inputs this data does not have are skipped, not fatal
    t = pl.screens()
    assert t.startswith("THE SCREEN on 4h") and "false-discovery rate" in t and os.path.exists(os.path.join(c["out"], "screen_4h.json"))
    assert pl.screen("4h") == json.load(open(os.path.join(c["out"], "screen_4h.json")))          # cached


def test_the_training_row_cache_is_capped(tmp_path):
    from bt import train
    for k in range(5):
        p = tmp_path / f"{k}.npz"; p.write_bytes(b"x" * 1000); os.utime(p, (1000 + k, 1000 + k))
    (tmp_path / "a.123.tmp.npz").write_bytes(b"x" * 1000)                    # a file being written is left alone
    assert train.prune_rows(str(tmp_path), cap_gb=2500 / 1e9) == 3
    assert sorted(f for f in os.listdir(tmp_path)) == ["3.npz", "4.npz", "a.123.tmp.npz"]     # the oldest went first


def test_fold_check_half_year_folds():
    t = pd.date_range("2024-01-01", "2026-06-01", freq="4h", tz="UTC").as_unit("ns").asi8
    dt = pd.to_datetime(t[1:] - 1, utc=True)
    net = np.where((dt.year == 2025) & (dt.month <= 6), -1e-4, 1e-4)                       # one losing half of five
    f = LP.fold_check(pd.DataFrame({"time": t[1:], "net": net}), "4h", {"period": "half", "min_share": 0.7, "min_days": 60, "min_folds": 4, "max_year_share": 0.5})
    assert set(f["years"]) == {"2024H1", "2024H2", "2025H1", "2025H2", "2026H1"} and f["positive"] == 4 and f["need"] == 4 and f["ok"]
    assert f["top_year"] in f["years"] and f["top_share"] < 0.5
    assert not LP.fold_check(pd.DataFrame({"time": t[1:], "net": net}), "4h", {"period": "half", "min_share": 0.9, "min_days": 60})["ok"]


def test_ic_profile_charges_funding():
    """A score that ranks coins by their funding rate earns nothing once the funding a long pays is charged."""
    rng = np.random.default_rng(1); T, N = 400, 30
    fund = np.tile(np.linspace(-1e-4, 1e-4, N), (T, 1))                              # per bar; coin N-1 pays most
    close = 100 * np.exp(np.cumsum(fund + rng.normal(0, 1e-4, (T, N)), 0))           # price drift exactly compensates the funding
    uni = np.ones((T, N), bool); rows = np.ones(T, bool)
    a = LP.ic_profile(fund, close, uni, rows, horizons=(6,), bars_per_year=2190)[6]
    b = LP.ic_profile(fund, close, uni, rows, horizons=(6,), bars_per_year=2190, funding=fund)[6]
    assert a[2] > 10 and abs(b[2]) < 1.0                                             # gross %/yr: looks profitable; net of funding: nothing
