import json, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "research", "listingbook"))
import upbit as U
T0 = 1_800_000_000_000 - 1_800_000_000_000 % 60_000 + 7_000


class Exchange:
    """Two coins and bitcoin with a one-cent-wide deep book; prices can be moved."""
    def __init__(self): self.px = {"AAA": 2.0, "kBBB": .5, "BTC": 100_000.0, "THIN": 1.0}; self.vol = {"AAA": 5e6, "kBBB": 1e5, "BTC": 1e9, "THIN": 1e6}; self.rate = {"AAA": 1e-4, "BTC": 1e-5}; self.depth = {"THIN": 10.0}
    def __call__(self, q, tries=3):
        k = q["type"]
        if k == "metaAndAssetCtxs": n = list(self.px); return [{"universe": [{"name": c, "szDecimals": 2 if c != "BTC" else 5} for c in n]}, [{"dayNtlVlm": str(self.vol[c])} for c in n]]
        if k == "l2Book": p = self.px[q["coin"]]; z = str(self.depth.get(q["coin"], 1e9)); return {"levels": [[{"px": str(p * .999), "sz": z}], [{"px": str(p * 1.001), "sz": z}]]}
        if k == "allMids": return {c: str(p) for c, p in self.px.items()}
        if k == "fundingHistory": return [{"fundingRate": str(self.rate.get(q["coin"], 0))}] * 4
        raise AssertionError(k)


@pytest.fixture
def world(tmp_path, monkeypatch):
    x = Exchange(); monkeypatch.setattr(U.V, "info", x); raw = tmp_path / "raw.jsonl"; raw.write_text(""); d = tmp_path / "book"; d.mkdir(); U.tick(str(d), T0 - 60_000, str(raw))
    def notice(title, t=T0, i="1"): raw.open("a").write(json.dumps({"id": i, "published_ms": t, "title": title, "text": ""}) + "\n")
    return x, str(d), str(raw), notice


def test_titles():
    assert U.coins("비앤비(BNB), 로렌조프로토콜(BANK), 제스트프로토콜(ZEST) 신규 거래지원 안내") == ["BNB", "BANK", "ZEST"]
    assert U.coins("스타크넷(STRK) KRW 마켓 디지털 자산 추가") == ["STRK"] and U.coins("밈코인(MEME2) 신규 거래지원 안내 (KRW, USDT 마켓)") == ["MEME2"]
    for t in ("이니시아(INIT) 거래지원 종료 안내 (1/25 15:00)", "아하토큰(AHT) 거래 유의 종목 지정 안내", "오닉스코인(XCN) 유의 촉구 안내", "에이(AAA) 신규 거래지원 취소 안내"): assert U.coins(t) == []


def test_one_trade_from_notice_to_result(world):
    x, d, raw, notice = world; notice("에이(AAA) 신규 거래지원 안내"); U.tick(d, T0 + 120_000, raw); assert not json.load(open(f"{d}/state.json"))["open"]
    due = U.full(T0) + 60 * U.MIN; U.tick(d, due - 1, raw); assert not U.rows(f"{d}/fills.jsonl"); U.tick(d, due + 1000, raw); a = U.rows(f"{d}/fills.jsonl"); assert len(a) == 1 and a[0]["px"] == pytest.approx(1.998) and a[0]["size"] == 500 and a[0]["btc_px"] == pytest.approx(100_100)
    U.tick(d, due + 61_000, raw); assert len(U.rows(f"{d}/fills.jsonl")) == 1
    x.px["AAA"], x.px["BTC"] = 1.8, 101_000.0; U.tick(d, due + 240 * U.MIN - 1, raw); assert not U.rows(f"{d}/trades.jsonl"); U.tick(d, due + 240 * U.MIN + 500, raw); t = U.rows(f"{d}/trades.jsonl"); assert len(t) == 1
    coin = 500 * (1.998 - 1.8018) / 1000; btc = .01 * (100_899 - 100_100) / 1000; assert t[0]["coin"] == pytest.approx(coin, abs=1e-5) and t[0]["btc"] == pytest.approx(btc, abs=1e-5) and t[0]["funding"] == pytest.approx(4e-4 * .999 - 4e-5 * 1.001, abs=1e-5) and t[0]["net"] == pytest.approx(coin + btc + t[0]["funding"] + t[0]["fees"], abs=2e-6)
    U.tick(d, due + 300 * U.MIN, raw); assert len(U.rows(f"{d}/trades.jsonl")) == 1


def test_reasons_not_to_trade(world):
    x, d, raw, notice = world; notice("비(BBB), 씨(CCC) 신규 거래지원 안내"); due = U.full(T0) + 60 * U.MIN; U.tick(d, due, raw); e = {r["coin"]: r["skipped"] for r in U.rows(f"{d}/events.jsonl") if "skipped" in r}; assert e == {"BBB": "volume $100,000", "CCC": "not on Hyperliquid"}
    notice("에이(AAA) 신규 거래지원 안내", T0 + 1, "2"); U.tick(d, due + 7 * U.MIN, raw); assert [r["skipped"] for r in U.rows(f"{d}/events.jsonl") if r["coin"] == "AAA" and "skipped" in r] == ["seen too late"] and not U.rows(f"{d}/fills.jsonl")


def test_a_second_notice_within_three_days_and_older_ones_do_not_count(world):
    x, d, raw, notice = world; notice("에이(AAA) 신규 거래지원 안내", T0 - 86_400_000, "0"); notice("에이(AAA) KRW 마켓 디지털 자산 추가", T0, "1"); U.tick(d, U.full(T0) + 60 * U.MIN, raw); assert not U.rows(f"{d}/fills.jsonl")


def test_thin_book_is_not_filled_and_is_tried_again_and_does_not_disturb_the_other_coin(world):
    x, d, raw, notice = world; notice("에이(AAA), 틴(THIN) 신규 거래지원 안내"); due = U.full(T0) + 60 * U.MIN; U.tick(d, due, raw); assert [r["coin"] for r in U.rows(f"{d}/fills.jsonl")] == ["AAA"] and "too thin" in U.rows(f"{d}/alerts.jsonl")[0]["msg"]
    x.depth = {}; U.tick(d, due + 60_000, raw); assert [r["coin"] for r in U.rows(f"{d}/fills.jsonl")] == ["AAA", "THIN"]; U.tick(d, due + 120_000, raw); assert len(U.rows(f"{d}/fills.jsonl")) == 2


def test_probation():
    assert "on probation" in U.probation([.05] * 5) and "DROPPED" in U.probation([-.13, -.13]) and "DROPPED" in U.probation([.02, -.03] * 6) and "PROMOTED" in U.probation([.03, .05] * 6) and "DROPPED: 24" in U.probation([.1, -.08] * 12)
