import os, sys
import pytest
R = os.path.join(os.path.dirname(__file__), "..", "..", "research"); sys.path[:0] = [os.path.join(R, "newsbook"), os.path.join(R, "text")]
G = pytest.importorskip("general_book")
UNI = {"BTC", "ETH", "SOL", "STRK", "AAVE", "NVDA"}; T = 29_968_800; ms = lambda before: (T - before) * 60_000


def post(source, before, text, i="1", **k): return {"source": source, "id": i, "published_ms": ms(before), "first_seen_ms": ms(before) + 5000, "title": "", "text": text} | k


def run(*ps): out, drop = G.entering(sorted(ps, key=lambda p: p["published_ms"]), T, UNI); return [(p["source"], c) for p, c, _ in out], {p["source"]: w for p, w in drop}


def test_new_channels_are_read_and_machine_made_posts_are_not():
    out, drop = run(post("tg:NewListingsFeed", 60, "$STRK listed on Upbit spot (KRW)"), post("tg:CoinnessGL", 50, "[ETH rises above $3,000] Ethereum (ETH) has risen above $3,000."), post("tg:tree_news", 40, "Aave ($AAVE) governance passes a proposal to change fees"))
    assert ("tg:NewListingsFeed", ["STRK"]) in out and ("tg:tree_news", ["AAVE"]) in out and drop == {"tg:CoinnessGL": "machine-made"}


def test_a_headline_of_the_present_sources_makes_the_new_one_a_repeat_but_not_the_other_way():
    a = "Aave ($AAVE) governance passes a proposal to change its fees"
    assert run(post("tg:tree_news", 90, a), post("tg:CoinnessGL", 60, a)) == ([("tg:tree_news", ["AAVE"])], {"tg:CoinnessGL": "repeat"})
    assert [s for s, _ in run(post("tg:CoinnessGL", 90, a), post("tg:tree_news", 60, a))[0]] == ["tg:CoinnessGL", "tg:tree_news"]


def test_only_posts_of_the_last_four_hours_enter_and_older_ones_count_as_seen():
    a = "Aave ($AAVE) governance passes a proposal to change its fees"; assert run(post("tg:CoinnessGL", 600, a, "1"), post("tg:CoinnessGL", 60, a, "2")) == ([], {"tg:CoinnessGL": "repeat"}) and run(post("tg:CoinnessGL", 600, a))[0] == []


def test_edited_new_posts_are_left_out(): assert run(post("tg:lookonchainchannel", 60, "A whale bought 12,000 $ETH and sent it to Aave", edited=True)) == ([], {"tg:lookonchainchannel": "edited"})


def test_a_stock_is_never_traded(monkeypatch):
    monkeypatch.setattr(G, "_score", lambda *a, **k: [{"coin": "NVDA", "score": 5.0, "z": 3.0}, {"coin": "ETH", "score": 4.0, "z": 3.0}]); monkeypatch.setattr(G, "STOCKS", {"NVDA"}); o = G.score_posts("d", T, []); assert "z" not in o[0] and o[0]["drop"] == "tokenised stock" and o[1]["z"] == 3.0


def test_breakdown_by_part(tmp_path):
    import json, time; d = str(tmp_path); now = int(time.time() * 1000); w = lambda f, rows: open(f"{d}/{f}", "w").write("".join(json.dumps(r) + "\n" for r in rows)); p = lambda i, c, z, t, T0=T: {"source": "tg:x", "id": i, "published_ms": now, "coin": c, "entry": T0, "score": z, "z": z, "text": t}
    w("posts.jsonl", [p("1", "ETH", 2.0, "this coin funds see inflows"), p("2", "STRK", -2.0, "this coin listed on Upbit spot (KRW)"), p("3", "AAVE", 1.5, "this coin passes a vote"), {"source": "tg:x", "id": "4", "published_ms": now, "coin": "SOL", "entry": T, "score": .2, "text": "nothing"}])
    w("decisions.jsonl", [{"T": T, "news": {"ETH": .1, "STRK": -.2, "AAVE": .1}}, {"T": T + 240, "news": {"ETH": .1}}, {"T": T + 480, "news": {}}]); w("closes.jsonl", [{"t": T, "mid": {"ETH": 100, "STRK": 1.0, "AAVE": 10}}, {"t": T + 240, "mid": {"ETH": 101, "STRK": .9, "AAVE": 9}}, {"t": T + 480, "mid": {"ETH": 100.495}}]); json.dump({"tg:x:3": True}, open(f"{d}/edited.json", "w"))
    o = G.breakdown(d, now); r = o["result by part, % of the book, before hedge, funding and costs (coin periods, sum)"]; assert r["ETH"] == [2, pytest.approx(.05, abs=1e-3)] and r["Korean listings"] == [1, pytest.approx(2.0)] and r["other coins"] == [1, pytest.approx(-1.0)] and r["shorts"] == [1, pytest.approx(2.0)] and r["longs"][0] == 3 and r["posts edited later"] == [1, pytest.approx(-1.0)]
    assert o["traded posts"] == {"Korean listings": 1, "ETH": 1, "other coins": 1, "longs": 2, "shorts": 1, "edited later": 1, "checked for edits": 1} and o["scored"] == 4 and o["share"] == .75 and o["warning"] is None
