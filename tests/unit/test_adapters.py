"""Adapters against recorded API responses (tests/fixtures, re-recorded with tests/fixtures/record.py). No network."""
import json, os
import numpy as np, pandas as pd, pytest
from bt.data.adapters import hyperliquid_api as hl, binance_archive as ba
from bt.data.store import Store

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures")
REC = json.load(open(os.path.join(F, "hyperliquid.json")))


def fake_post(url, body, **_):
    t = body["type"]
    if t == "metaAndAssetCtxs":
        return REC[f"metaAndAssetCtxs:{body.get('dex', '')}"]
    if t == "candleSnapshot":
        return REC[f"candleSnapshot:{body['req']['coin']}:{body['req']['interval']}"]
    if t == "fundingHistory":
        rows = REC[f"fundingHistory:{body['coin']}"]
        return [r for r in rows if r["time"] >= body["startTime"]]
    if t == "l2Book":
        return REC[f"l2Book:{body['coin']}"]
    return REC[t]


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(hl, "post_json", fake_post)
    monkeypatch.setattr(hl.time, "sleep", lambda s: None)


def test_hl_universe_covers_main_builder_and_spot(offline):
    inst, ctx = hl.universe(1764460800 * 10**9)
    kinds = set(inst["kind"])
    assert kinds == {"perp", "hip3", "spot"} and "hl:perp:BTC" in set(inst["instrument"])
    assert all(i.startswith("hl:hip3:") for i in inst.loc[inst["kind"] == "hip3", "instrument"])
    assert set(ctx["instrument"]) <= set(inst["instrument"]) and ctx.loc[ctx["instrument"] == "hl:perp:BTC", "open_interest"].iloc[0] > 0


def test_hl_bars_are_stamped_at_close_and_drop_open_bar(offline):
    rows = REC["candleSnapshot:BTC:4h"]
    now = (rows[-1]["t"] + 3600 * 1000) * 10**6                                   # inside the last bar: it has not closed
    b = hl.bars("BTC", "4h", 0, now)
    assert len(b) == len(rows) - 1 and (b["time"] % (4 * 3600 * 10**9) == 0).all()
    assert b["time"].iloc[0] == (rows[0]["t"] + 4 * 3600 * 1000) * 10**6 and b["close"].iloc[0] == float(rows[0]["c"])


def test_hl_funding_on_the_hour_and_book(offline):
    f = hl.funding("BTC", 0, 1764460800 * 10**9)
    assert len(f) and (f["time"] % (3600 * 10**9) == 0).all()
    bk = hl.book("BTC", 0)
    assert set(bk["side"]) == {"bid", "ask"} and bk[bk.side == "bid"]["price"].max() < bk[bk.side == "ask"]["price"].min()


def test_hl_sync_writes_store(offline, tmp_path):
    st = Store(str(tmp_path)); now = (REC["candleSnapshot:BTC:4h"][-1]["t"] + 4 * 3600 * 1000) * 10**6
    r = hl.sync(st, ["instruments", "bars", "funding"], "4h", now, coins=["BTC"], kinds=("perp",), log=lambda m: None)
    assert r["bars"]["added"] == len(REC["candleSnapshot:BTC:4h"]) and r["bars"]["failed"] == 0 and r["funding"]["added"] > 0
    again = hl.sync(st, ["bars"], "4h", now, coins=["BTC"], kinds=("perp",), log=lambda m: None)
    assert again["bars"]["added"] == 0 and again["bars"]["conflicts"] == 0


def test_binance_klines_and_funding(monkeypatch):
    files = {"klines": "binance_klines_BTCUSDT_4h_2025-10.zip", "fundingRate": "binance_funding_BTCUSDT_2025-10.zip"}
    monkeypatch.setattr(ba, "get_bytes", lambda url, **_: open(os.path.join(F, files["fundingRate" if "fundingRate" in url else "klines"]), "rb").read())
    k = ba.klines("perp", "BTCUSDT", "4h", "2025-10")
    assert len(k) == 31 * 6 and (k["time"] % (4 * 3600 * 10**9) == 0).all()
    assert pd.Timestamp(k["time"].iloc[0], tz="UTC") == pd.Timestamp("2025-10-01 04:00", tz="UTC") and (k["high"] >= k["low"]).all()
    f = ba.funding("BTCUSDT", "2025-10")
    assert len(f) == 31 * 3 and np.abs(f["rate"]).max() < 0.01


def test_funding_backfill_resumes(offline, tmp_path, monkeypatch):
    st = Store(str(tmp_path)); asked = []
    rows = REC["fundingHistory:BTC"]; since = rows[0]["time"] * 10**6; now = (rows[-1]["time"] + 3600 * 1000) * 10**6
    real = hl.funding
    monkeypatch.setattr(hl, "funding", lambda coin, s, n, pause=0.25: (asked.append((coin, s)), real(coin, s, n, 0))[1])
    hl.sync(st, ["funding"], None, now, coins=["BTC"], kinds=("perp",), since_ns=since, log=lambda m: None)
    assert asked[-1] == ("BTC", since)                                          # nothing stored: from the start
    hl.sync(st, ["funding"], None, now, coins=["BTC"], kinds=("perp",), since_ns=since, log=lambda m: None)
    last = st.last_times("hyperliquid_api", "funding", None)["hl:perp:BTC"]
    assert asked[-1] == ("BTC", last + 1)                                       # already back to `since`: resume after the last payment
