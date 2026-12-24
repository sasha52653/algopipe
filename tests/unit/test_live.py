import json, os, sys, time
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "live"))
import core, venue, run

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "live", "modelc.json")))
COINS = [f"C{i}" for i in range(10)]; META = {c: (1, False) for c in COINS} | {"OLD": (0, True)}; MID = {c: 2.0 for c in COINS}
W = {c: (.06 if i < 5 else -.06) for i, c in enumerate(COINS)}


def test_plan_reaches_targets_and_then_rests():
    o, _ = core.plan(W, {}, 2500, MID, META, CFG); assert len(o) == 10 and all(abs(x["usd"] - 150) < 1 for x in o)
    pos = {x["coin"]: x["sz"] * (1 if x["buy"] else -1) for x in o}; assert core.plan(W, pos, 2500, MID, META, CFG)[0] == []


def test_small_changes_wait_or_go_at_the_minimum():
    p = lambda usd: core.plan({"C0": usd / 2500}, {}, 2500, MID, META, CFG)[0]
    assert p(6.2) == [] and p(6.4)[0]["usd"] >= 10.5 and p(9.44)[0]["usd"] >= 10 and abs(p(40)[0]["usd"] - 40) < .2


def test_no_ping_pong_after_a_minimum_order():
    for usd in (6.4, 7.5, 9.44, 10.4):
        o = core.plan({"C0": usd / 2500}, {}, 2500, MID, META, CFG)[0][0]; assert core.plan({"C0": usd / 2500}, {"C0": o["sz"]}, 2500, MID, META, CFG)[0] == []


def test_closing_is_reduce_only_first_and_complete():
    o, _ = core.plan({"C1": .06}, {"C0": 1.3}, 2500, MID, META, CFG); assert o[0] == {"coin": "C0", "buy": False, "sz": 1.3, "reduce": True, "usd": 2.6} and not o[1]["reduce"]


def test_reducing_never_crosses_zero_and_flipping_does():
    o = core.plan({"C0": .002}, {"C0": 5.4}, 2500, MID, META, CFG)[0]; assert o == [] or o[0]["sz"] <= 5.4
    o = core.plan({"C0": -.06}, {"C0": 75.0}, 2500, MID, META, CFG)[0][0]; assert not o["buy"] and not o["reduce"] and abs(o["sz"] - 150) < .11


def test_size_is_capped_at_the_capital():
    big = {c: w * 4 for c, w in W.items()}; o, n = core.plan(big, {}, 2500, MID, META, CFG); assert abs(sum(x["usd"] for x in o) - 2500) < 5 and "scaled" in n[0]


def test_delisted_or_unknown_coins_are_left_alone():
    o, n = core.plan({"OLD": .1, "NEW": .1}, {}, 2500, MID | {"OLD": 1.0}, META, CFG); assert o == [] and len(n) == 2


def test_bad_decisions_are_refused():
    ok = lambda w, c=CFG["code"]: core.check_decision(w, c, CFG); assert ok(W) is None and "code" in ok(W, "other") and ok(dict(list(W.items())[:4])) and ok({c: abs(w) for c, w in W.items()}) and ok({c: w * 5 for c, w in W.items()}) and ok(W | {"C0": float("nan")})


def test_walk_and_prices():
    b = [[{"px": "1.99", "sz": "10"}, {"px": "1.98", "sz": "10"}], [{"px": "2.01", "sz": "5"}, {"px": "2.02", "sz": "5"}, {"px": "2.5", "sz": "99"}]]
    assert core.walk(b, True, 8, 2.05) == (8, pytest.approx((5 * 2.01 + 3 * 2.02) / 8)) and core.walk(b, True, 50, 2.05)[0] == 10 and core.walk(b, False, 5, 1.995)[0] == 0; assert core.round_px(0.0155237, 0) == 0.015524 and core.round_px(95123.4, 5) == 95123


def test_loss_limits():
    assert core.breach(2300, 2500, 2500, CFG) is None and "today" in core.breach(2249, 2500, 2600, CFG) and "since the start" in core.breach(1999, 2050, 2500, CFG)


@pytest.fixture
def world(tmp_path, monkeypatch):
    d = str(tmp_path); T0 = 1_798_099_200; w = {"mids": dict(MID), "depth": 1e6, "spread": .001, "rate": 0.0, "decisions": [], "sent": 0}      # 2026-12-24 08:00 UTC
    cfg = CFG | {"decisions": f"{d}/dec.jsonl", "ledger": f"{d}/led.csv"}; json.dump(cfg, open(f"{d}/config.json", "w")); open(f"{d}/dec.jsonl", "w").close()
    def info(b, tries=3):
        k = b["type"]
        if k == "allMids": return {c: str(p) for c, p in w["mids"].items()}
        if k == "meta": return {"universe": [{"name": c, "szDecimals": v[0], "isDelisted": v[1]} for c, v in META.items()]}
        if k == "l2Book": w["sent"] += 1; p = w["mids"][b["coin"]]; return {"levels": [[{"px": str(p * (1 - w["spread"] / 2)), "sz": str(w["depth"])}], [{"px": str(p * (1 + w["spread"] / 2)), "sz": str(w["depth"])}]]}
        if k == "metaAndAssetCtxs": return [{"universe": [{"name": c} for c in w["mids"]]}, [{"oraclePx": str(p)} for p in w["mids"].values()]]
        if k == "fundingHistory": return [{"fundingRate": str(w["rate"])}]
        raise AssertionError(k)
    monkeypatch.setattr(venue, "info", info)
    def decide(h, weights, code=CFG["code"]): open(f"{d}/dec.jsonl", "a").write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M", time.gmtime(T0 + h * 3600)), "book": "top5_combined", "weights": {f"hl:perp:{c}": x for c, x in weights.items()}, "code": code}) + "\n")
    w.update(d=d, T0=T0, decide=decide, tick=lambda h, m=10: run.tick(d, T0 + h * 3600 + m * 60), state=lambda: json.load(open(f"{d}/state.json")), alerts=lambda: [a["msg"] for a in run.lines(f"{d}/alerts.jsonl")]); return w


def test_smallest_orders_pass_the_exchange_minimum_at_their_limit_price(world):
    small = {c: (.0042 if i < 5 else -.0042) for i, c in enumerate(COINS)}; world["decide"](0, small); world["tick"](0); s = world["state"](); assert len(s["pos"]) == 10 and not s["open"] and all(f["sz"] * f["limit"] >= 10 for f in run.lines(world["d"] + "/fills.jsonl"))


def test_a_decision_is_traded_once(world):
    world["decide"](0, W); world["tick"](0); s = world["state"](); assert len(s["pos"]) == 10 and not s["open"]; n = world["sent"]; world["tick"](0, 11); world["tick"](1); assert world["sent"] == n and world["alerts"]() == []


def test_thin_book_is_finished_over_several_minutes(world):
    world["depth"] = 30; world["decide"](0, W); world["tick"](0); assert world["state"]()["open"]; [world["tick"](0, m) for m in (11, 12, 13)]; s = world["state"](); assert not s["open"] and all(abs(abs(v) - 75) < 1 for v in s["pos"].values())


def test_wide_spread_is_not_paid(world):
    world["spread"] = .03; world["decide"](0, W); [world["tick"](0, m) for m in range(10, 21)]; s = world["state"](); assert s["pos"] == {} and not s["open"] and "not filled" in world["alerts"]()[0]


def test_loss_limit_closes_everything_and_stays_off(world):
    world["decide"](0, W); world["tick"](0); [world["mids"].__setitem__(c, 1.0 if i < 5 else 2.4) for i, c in enumerate(COINS)]; world["tick"](1); s = world["state"](); assert s["pos"] == {} and os.path.exists(world["d"] + "/HALT"); world["decide"](4, W); world["tick"](4); assert world["state"]()["pos"] == {}


def test_refused_late_and_missing_decisions(world):
    world["decide"](0, W); world["tick"](0); p = world["state"]()["pos"]; world["decide"](4, W, "changed"); world["tick"](4); assert world["state"]()["pos"] == p and "code changed" in world["alerts"]()[0]
    world["tick"](14); assert any("has not decided" in a for a in world["alerts"]()) and world["state"]()["pos"] == p; world["tick"](29); assert world["state"]()["pos"] == {} and any("no new decision" in a for a in world["alerts"]())


def test_funding_is_booked_once_an_hour(world):
    world["decide"](0, W | {"C0": .08}); world["rate"] = .001; world["tick"](0); c = world["state"]()["cash"]; world["tick"](1); a = world["state"]()["cash"]; world["tick"](1, 20); s = world["state"](); q = sum(v * 2 for v in s["pos"].values()); assert a - c == pytest.approx(-q * .001) and s["cash"] == a


def test_one_failing_order_does_not_stop_the_rest_or_lose_track(world, monkeypatch):
    real = venue.info
    def shaky(b, tries=3):
        if b["type"] == "l2Book" and b["coin"] == "C3" and not world.get("healed"): raise TimeoutError("no answer")
        return real(b)
    monkeypatch.setattr(venue, "info", shaky); world["decide"](0, W); world["tick"](0); s = world["state"](); assert len(s["pos"]) == 9 and s["open"]; world["healed"] = True; world["tick"](0, 11); s = world["state"](); assert len(s["pos"]) == 10 and not s["open"]


def test_a_vanished_coin_keeps_its_last_price(world):
    world["decide"](0, W); world["tick"](0); world["mids"].pop("C0"); world["tick"](1); s = world["state"](); assert s["fails"] == 0 and "C0" in s["pos"] and s["last"]["C0"] == 2.0


def test_a_dry_folder_never_turns_live(world):
    world["decide"](0, W); world["tick"](0); c = json.load(open(world["d"] + "/config.json")); json.dump(c | {"mode": "live"}, open(world["d"] + "/config.json", "w")); n = world["sent"]; world["decide"](4, {}); world["tick"](4); assert world["state"]()["fails"] == 1 and world["sent"] == n


def test_flatten_and_resume(world, monkeypatch):
    world["decide"](0, W); world["tick"](0); open(world["d"] + "/FLATTEN", "w").close(); world["tick"](1); assert world["state"]()["pos"] == {} and os.path.exists(world["d"] + "/HALT")


def test_verify_rebuilds_the_account(world, monkeypatch):
    world["decide"](0, W); world["tick"](0); world["tick"](1); st, ledger = world["state"](), run.lines(world["d"] + "/fills.jsonl"); cash = 2500 + sum(x["usd"] for x in run.lines(world["d"] + "/funding.jsonl"))
    for x in ledger: cash -= (1 if x["buy"] else -1) * x["filled"] * x["px"] + x["fee"]
    assert cash == pytest.approx(st["cash"])


def test_live_mode_refuses_without_the_user(world):
    pytest.importorskip("hyperliquid"); from eth_account import Account; d = world["d"]; k = Account.create(); main = Account.create().address; key = f"{d}/key"; open(key, "w").write(k.key.hex()); cfg = json.load(open(f"{d}/config.json")) | {"mode": "live", "key_file": key}
    for change, word in (({}, "no account address"), ({"address": main}, "not armed")):
        with pytest.raises(RuntimeError, match=word): venue.Live({}, cfg | change, d)
    open(f"{d}/ARMED", "w").write(main); os.chmod(key, 0o644)
    with pytest.raises(RuntimeError, match="read by others"): venue.Live({}, cfg | {"address": main}, d)
    os.chmod(key, 0o600); open(f"{d}/ARMED", "w").write(k.address)
    with pytest.raises(RuntimeError, match="main wallet"): venue.Live({}, cfg | {"address": k.address}, d)


def test_orders_are_signed_as_hyperliquid_expects():
    pytest.importorskip("hyperliquid"); from eth_account import Account; from hyperliquid.utils import signing as s; k = Account.create()
    a = s.order_wires_to_order_action([s.order_request_to_order_wire({"coin": "X", "is_buy": True, "sz": 10.5, "limit_px": core.round_px(0.0155237, 0), "order_type": {"limit": {"tif": "Ioc"}}, "reduce_only": False}, 7)]); g = s.sign_l1_action(k, a, None, 1, None, True); assert s.recover_agent_or_user_from_l1_action(a, g, None, 1, None, True) == k.address and a["orders"][0]["p"] == "0.015524"


class Exchange:
    """A small stand-in for Hyperliquid: one unified account, immediate fills at the book's price."""
    def __init__(self, w): self.w, self.pos, self.fills, self.funding, self.usdc, self.lose, self.t = w, {}, [], [], 4864.0, set(), int(time.time() * 1000)
    def update_leverage(self, *a): pass
    def trade(self, c, buy, sz, px, cloid=None, **k):
        s, e = self.pos.get(c, (0.0, 0.0)); q = sz if buy else -sz; gain = 0.0
        if s * q < 0: x = min(abs(q), abs(s)) * (1 if s > 0 else -1); gain = x * (px - e); n = s + q; self.pos[c] = (n, e if n * s > 0 else px)
        else: self.pos[c] = (s + q, (s * e + q * px) / (s + q))
        if abs(self.pos[c][0]) < 1e-9: del self.pos[c]
        self.t += 1; fee = sz * px * .00045; self.usdc += gain - fee; self.fills.append({"coin": c, "px": str(px), "sz": str(sz), "time": self.t, "tid": self.t, "closedPnl": str(gain), "fee": str(fee), "dir": "x", **({"cloid": cloid} if cloid else {}), **k})
    def order(self, c, buy, sz, px, kind, reduce_only=False, cloid=None):
        p = self.w["mids"][c]; self.trade(c, buy, sz, p, cloid.to_raw())
        if c in self.lose: self.lose.discard(c); raise TimeoutError("answer lost")
        return {"response": {"data": {"statuses": [{"filled": {"totalSz": str(sz), "avgPx": str(p), "oid": 1}}]}}}


@pytest.fixture
def live(world, monkeypatch):
    pytest.importorskip("hyperliquid"); x = Exchange(world); real = venue.info; d = world["d"]
    def info(b, tries=3):
        k = b["type"]
        if k == "userAbstraction": return "unifiedAccount"
        if k == "spotClearinghouseState": return {"balances": [{"coin": "USDC", "total": str(x.usdc + sum(s * (world["mids"][c] - e) for c, (s, e) in x.pos.items()))}]}
        if k == "clearinghouseState": return {"marginSummary": {"accountValue": "0.0"}, "assetPositions": [{"position": {"coin": c, "szi": str(s), "entryPx": str(e)}} for c, (s, e) in x.pos.items()]}
        if k == "userFillsByTime": return [f for f in x.fills if f["time"] >= b["startTime"]]
        if k == "userFunding": return [f for f in x.funding if f["time"] >= b["startTime"]]
        return real(b)
    monkeypatch.setattr(venue, "info", info); monkeypatch.setattr(venue.Live, "__init__", lambda self, st, cfg, d: self.begin(st, cfg, d, x)); c = json.load(open(f"{d}/config.json")); json.dump(c | {"mode": "live", "address": "0xabc"}, open(f"{d}/config.json", "w")); world["x"] = x; return world


def test_live_trades_its_capital_only_in_a_unified_account(live):
    live["decide"](0, W); live["tick"](0); x = live["x"]; assert len(x.pos) == 1; live["tick"](0, 11); assert len(x.pos) == 10 and all(abs(abs(s) * 2 - 150) < 1 for s, _ in x.pos.values()) and live["alerts"]() == [] and all(f["cloid"].startswith(venue.OURS) and len(f["cloid"]) == 34 for f in x.fills)


def test_live_result_ignores_deposits_and_matches_the_account(live):
    live["decide"](0, W); live["tick"](0); live["tick"](0, 11); x = live["x"]; live["mids"]["C0"] = 2.2; x.funding.append({"time": x.t + 5, "delta": {"usdc": "-1.5"}}); x.usdc -= 1.5; live["tick"](4, 5); s = live["state"](); mine = s["live"]["real"] + 75 * .2; real = x.usdc + 75 * .2 - 4864; assert mine == pytest.approx(real, abs=.01); x.usdc += 1000; live["decide"](4, W); live["tick"](4, 10); assert not os.path.exists(live["d"] + "/HALT") and sum(abs(q) * live["mids"][c] for c, (q, _) in x.pos.items()) < 1520


def test_a_lost_answer_does_not_buy_twice(live):
    x = live["x"]; live["decide"](0, W); live["tick"](0); x.lose = {"C2"}; live["tick"](0, 11); live["tick"](0, 12); s = live["state"](); assert abs(x.pos["C2"][0]) == pytest.approx(75, abs=1) and not s["open"] and sum(f["coin"] == "C2" for f in x.fills) == 1


def test_another_bot_on_the_account_switches_it_off(live):
    live["decide"](0, W); live["tick"](0); live["tick"](0, 11); x = live["x"]; n = len(x.fills); x.trade("C1", True, 5, 2.0); live["decide"](4, {c: -w for c, w in W.items()}); live["tick"](4); assert "something else trades" in open(live["d"] + "/HALT").read() and len(x.fills) == n + 1 and any("switched off" in a for a in live["alerts"]())


def test_live_starts_only_on_an_empty_account_with_enough_money(live):
    x = live["x"]; x.trade("C1", True, 5, 2.0); live["decide"](0, W); live["tick"](0); assert live["state"]()["fails"] == 1 and len(x.fills) == 1; x.pos.clear(); x.usdc = 2000; live["tick"](0, 11); assert live["state"]()["fails"] == 2 and len(x.fills) == 1


def test_live_loss_limit_counts_against_its_capital(live):
    live["decide"](0, W); live["tick"](0); live["tick"](0, 11); [live["mids"].__setitem__(c, 1.0 if i < 5 else 2.4) for i, c in enumerate(COINS)]; live["tick"](1); assert live["x"].pos == {} and os.path.exists(live["d"] + "/HALT")


def test_a_failing_first_order_stops_before_the_rest(live, monkeypatch):
    x = live["x"]; monkeypatch.setattr(x, "order", lambda *a, **k: {"status": "err", "response": "Must deposit before performing actions"}); live["decide"](0, W); [live["tick"](0, m) for m in range(10, 16)]; assert x.fills == [] and "first test order" in open(live["d"] + "/HALT").read()


def test_arming_needs_the_word_and_a_safe_account(live, monkeypatch, capsys):
    class A: address = "0xAgent"
    monkeypatch.setattr(venue, "agent", lambda cfg: A); monkeypatch.setattr(venue, "preflight", lambda a: {"open positions": 0, "open orders": 0, "account value": 4864.0}); d = live["d"]
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    with pytest.raises(SystemExit): run.arm(d)
    assert not os.path.exists(f"{d}/ARMED"); monkeypatch.setattr("builtins.input", lambda _: "START"); run.arm(d); assert open(f"{d}/ARMED").read().strip() == "0xabc"
    os.remove(f"{d}/ARMED"); monkeypatch.setattr(venue, "preflight", lambda a: {"open positions": 1, "open orders": 0, "account value": 4864.0})
    with pytest.raises(SystemExit): run.arm(d)
