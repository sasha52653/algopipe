"""Hyperliquid asset contexts: the S3 archive importer picks the same hour's snapshot the live collector takes, panels
read the newest snapshot at least 30 minutes before each bar (and no staler than 3.5 hours), the features need the
table on Hyperliquid and are missing on other exchanges' panels, and the pilot knows which strategies use them."""
import io, os
import numpy as np, pandas as pd, pytest
from bt.util import BAR_NS
from bt.data.store import Store
from bt.data import snapshot as snap, panel as P, importers as IM
from bt.features import Context
from bt.features import library as LIB
from test_data import bars, T0, H4
from pilot import loop as LP

HOUR = 3600 * 10**9; MIN = 60 * 10**9


def ctx_rows(inst, times, oi):
    return pd.DataFrame({"time": times, "instrument": inst, "mark": 100.0, "oracle": 100.0, "mid": 100.0, "premium": 0.001,
                         "funding": 1e-5, "open_interest": oi, "day_volume_usd": 1e6, "impact_bid": 99.9, "impact_ask": 100.1})


def mk(tmp_path, n=12, ctx=True):
    st = Store(str(tmp_path / "store"))
    st.write("hyperliquid_api", "bars", "4h", pd.concat([bars("hl:perp:AAA", n), bars("hl:perp:BBB", n, price=50)], ignore_index=True))
    if ctx:
        hours = T0 + HOUR * np.arange(0, 4 * n + 4)
        st.write("hyperliquid_s3", "asset_ctx", None, ctx_rows("hl:perp:AAA", hours + 10 * MIN, 1000.0 + np.arange(len(hours))))
        late = hours[hours >= T0 + 6 * H4]                           # BBB: snapshots only from bar 6 on
        st.write("hyperliquid_api", "asset_ctx", None, ctx_rows("hl:perp:BBB", late + 7 * MIN, 500.0))
    snap.create(st, "s1")
    return st


def spec(n, tables=("bars", "funding", "asset_ctx"), venue="hyperliquid"):
    return {"schema": "data/1", "snapshot": "s1", "venue": venue, "bar": "4h", "tables": list(tables),
            "from": str(pd.Timestamp(T0 + H4, tz="UTC")), "to": str(pd.Timestamp(T0 + H4 * n, tz="UTC"))}


def test_a_bar_reads_the_snapshot_taken_at_least_half_an_hour_before_it(tmp_path):
    st = mk(tmp_path); pn = P.build(st, spec(12))
    a = pn.instruments.index("hl:perp:AAA"); b = pn.instruments.index("hl:perp:BBB")
    for i, T in enumerate(pn.times):
        k = (T - 30 * MIN - 10 * MIN - T0) // HOUR                    # the hour whose :10 snapshot is the newest at or before T - 30 min
        assert pn["ctx.oi"][i, a] == 1000.0 + k
    assert abs(pn["ctx.spread_bps"][0, a] - 20.0) < 1e-9 and abs(pn["ctx.oi_usd"][0, a] - 100.0 * pn["ctx.oi"][0, a]) < 1e-9
    first = int(np.flatnonzero(np.isfinite(pn["ctx.oi"][:, b]))[0])
    assert pn.times[first] - 30 * MIN >= T0 + 6 * H4 + 7 * MIN and np.isnan(pn["ctx.oi"][:first, b]).all()


def test_a_snapshot_older_than_three_and_a_half_hours_is_missing(tmp_path):
    st = Store(str(tmp_path / "store"))
    st.write("hyperliquid_api", "bars", "4h", bars("hl:perp:AAA", 6))
    st.write("hyperliquid_api", "asset_ctx", None, ctx_rows("hl:perp:AAA", np.array([T0 + 2 * H4 - 4 * HOUR]), 7.0))
    snap.create(st, "s1")
    pn = P.build(st, spec(6))
    i = list(pn.times).index(T0 + 2 * H4)
    assert pn["ctx.oi"][i - 1, 0] != 7.0 or np.isnan(pn["ctx.oi"][i - 1, 0])
    assert np.isnan(pn["ctx.oi"][i, 0])                                # 4h - 30 min > 3h: too stale


def test_the_table_is_hyperliquid_only(tmp_path):
    st = mk(tmp_path)
    with pytest.raises(ValueError, match="Hyperliquid only"):
        P.build(st, spec(12, venue="binance"))


def test_features_on_hyperliquid_and_missing_elsewhere(tmp_path):
    st = mk(tmp_path); pn = P.build(st, spec(12))
    cx = Context(pn, np.ones(pn.shape, bool), "hl:perp:AAA")
    a = pn.instruments.index("hl:perp:AAA")
    oc = cx.get("oi_chg", bars=2)
    assert abs(oc[5, a] - np.log(pn["ctx.oi"][5, a] / pn["ctx.oi"][3, a])) < 1e-12
    assert abs(cx.get("spread", bars=2)[5, a] - np.log(20.0)) < 1e-9 and abs(cx.get("spread_chg", bars=2, long=4)[8, a]) < 1e-9
    assert abs(cx.get("oi_turn")[5, a] - np.log(pn["ctx.oi_usd"][5, a] / 1e6)) < 1e-12 and abs(cx.get("prem", bars=3)[5, a] - 0.001) < 1e-12
    m = LIB.matrix(cx, LIB.portable64_ctx())
    assert len(LIB.portable64_ctx()) == 76 and np.isfinite(m["xr_oi_chg_1d"][8]).any()
    nb = P.build(st, spec(12, tables=("bars", "funding")))                  # Hyperliquid without the table: a setup error
    with pytest.raises(ValueError, match="asset_ctx"):
        Context(nb, np.ones(nb.shape, bool), "hl:perp:AAA").get("oi_chg", bars=2)
    other = P.Panel(nb.times, ("binance:perp:AAAUSDT",), "4h", {"close": nb["close"][:, :1]})   # another exchange: missing inputs
    assert np.isnan(Context(other, np.ones(other.shape, bool), "binance:perp:AAAUSDT").get("oi_chg", bars=2)).all()


def test_the_archive_importer_keeps_the_first_snapshot_from_minute_ten(tmp_path):
    lz4 = pytest.importorskip("lz4.frame")
    d = tmp_path / "arch"; d.mkdir()
    ts = pd.date_range("2025-01-01 00:00", periods=180, freq="1min", tz="UTC")
    rows = pd.DataFrame({"time": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts for _ in (0, 1)], "coin": ["ETH", "kPEPE"] * len(ts),
                         "funding": 1e-5, "open_interest": np.repeat(np.arange(len(ts), dtype=float), 2), "prev_day_px": 1.0, "day_ntl_vlm": 5e6,
                         "premium": 0.0, "oracle_px": 2.0, "mark_px": 2.0, "mid_px": 2.0, "impact_bid_px": 1.99, "impact_ask_px": 2.01})
    (d / "20250101.csv.lz4").write_bytes(lz4.compress(rows.to_csv(index=False).encode()))
    st = Store(str(tmp_path / "store"))
    r = IM.import_hl_ctx_archive(st, str(d), log=lambda m: None)
    assert r["files"] == 1 and r["added"] == 6
    got = st.read(st.files("hyperliquid_s3", "asset_ctx"))
    assert sorted(set(got["instrument"])) == ["hl:perp:ETH", "hl:perp:kPEPE"]
    e = got[got["instrument"] == "hl:perp:ETH"].sort_values("time")
    assert list((e["time"] - pd.Timestamp("2025-01-01", tz="UTC").value) // MIN) == [10, 70, 130] and list(e["open_interest"]) == [10.0, 70.0, 130.0]


def test_the_pilot_knows_which_strategies_use_the_inputs():
    s = {"signal": {"type": "expression", "expr": "-rank(oi_chg(bars=6)) + rank(mom(bars=18))"}, "portfolio": {}}
    assert LP.uses_ctx(s)
    assert LP.uses_ctx({"signal": {"type": "model", "model_spec": {"features": {"set": "portable64_ctx"}}}, "portfolio": {}})
    assert not LP.uses_ctx({"signal": {"type": "expression", "expr": "rank(mom(bars=18))"}, "portfolio": {"when": "spreadsheet"}})


def test_paper_takes_one_snapshot_an_hour_from_minute_ten(tmp_path, monkeypatch):
    from paper import sync as SY
    st = Store(str(tmp_path / "store")); calls = []

    def fake(store, tables, bar, now_ns, **kw):
        calls.append(now_ns)
        return {"asset_ctx": store.write("hyperliquid_api", "asset_ctx", None, ctx_rows("hl:perp:AAA", np.array([now_ns]), 1.0))}
    monkeypatch.setattr(SY.HL, "sync", fake)
    h = T0 + 5 * HOUR
    assert SY.asset_ctx_hourly(st, h + 5 * MIN, log=lambda m: None) == 0 and not calls        # too early
    assert SY.asset_ctx_hourly(st, h + 10 * MIN, log=lambda m: None) == 1
    assert SY.asset_ctx_hourly(st, h + 15 * MIN, log=lambda m: None) == 0                     # this hour's is stored
    assert SY.asset_ctx_hourly(st, h + HOUR + 12 * MIN, log=lambda m: None) == 1 and len(calls) == 2


def test_rebuilt_bars_from_the_archive(tmp_path):
    lz4 = pytest.importorskip("lz4.frame")
    d = tmp_path / "arch"; d.mkdir()
    for day, start in (("20250101", "2025-01-01 00:00"), ("20250102", "2025-01-02 00:00")):
        ts = pd.date_range(start, periods=1440, freq="1min", tz="UTC")
        px = 100 + np.arange(1440) / 100.0
        rows = pd.DataFrame({"time": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts], "coin": "ETH", "funding": 0.0, "open_interest": 1.0,
                             "prev_day_px": 1.0, "day_ntl_vlm": 6e6, "premium": 0.0, "oracle_px": px, "mark_px": px, "mid_px": px,
                             "impact_bid_px": px, "impact_ask_px": px})
        if day == "20250101":                                               # an hour missing in the 04:00-08:00 bar (180 of 240 minutes, kept);
            rows = rows[((ts.hour < 7) | (ts.hour >= 8)) & ~((ts.hour >= 12) & (ts.hour < 16))]   # the 16:00 bar has no minutes
        (d / f"{day}.csv.lz4").write_bytes(lz4.compress(rows.to_csv(index=False).encode()))
    st = Store(str(tmp_path / "store"))
    r = IM.import_hl_bars_archive(st, str(d), log=lambda m: None)
    b = st.read(st.files("hyperliquid_s3", "bars", "4h")).sort_values("time")
    T = (b["time"] - pd.Timestamp("2025-01-01", tz="UTC").value) // HOUR
    assert list(T[:6]) == [4, 8, 12, 20, 24, 28] and r["added"] == len(b)
    first = b.iloc[0]
    assert abs(first["open"] - 100.01) < 1e-9 and abs(first["close"] - (100 + 240 / 100.0)) < 1e-9 and first["high"] == first["close"]
    at24 = b[T == 24].iloc[0]                                               # closed by the next day's first snapshot
    assert abs(at24["close"] - 100.0) < 1e-9 and abs(at24["volume"] - 6e6 / 6 / 100.0) < 1e-9 and at24["avail_time"] == at24["time"]


def test_unlocks_import_panel_and_features(tmp_path):
    """DefiLlama schedules -> the unlocks table by asset -> panel meta -> unlock_days / unlock_since / unlock_size."""
    import json, os
    from bt.data import importers as IM, snapshot as snap, panel as P
    from bt.data.store import Store
    from bt.features import Context
    from test_data import bars, T0, H4
    D = 86400
    src = tmp_path / "unl"; src.mkdir()
    d0 = T0 // 10**9 // D                                                   # T0's day
    json.dump({"data": [{"gecko_id": "aaa-coin", "protocolSlug": "aaa", "events": [
        {"timestamp": (d0 + 3) * D, "unlockType": "cliff", "kind": "scheduled", "category": "insiders", "noOfTokens": [50]},
        {"timestamp": (d0 + 3) * D, "unlockType": "cliff", "kind": "scheduled", "category": "airdrop", "noOfTokens": [10]},
        {"timestamp": (d0 + 6) * D, "unlockType": "cliff", "kind": "scheduled", "category": "ecosystem", "noOfTokens": [2]},
        {"timestamp": (d0 + 4) * D, "unlockType": "linear", "kind": "scheduled", "category": "insiders", "noOfTokens": [99]}]},
        {"gecko_id": "dup1", "protocolSlug": "d1", "events": [{"timestamp": (d0 + 3) * D, "unlockType": "cliff", "category": "insiders", "noOfTokens": [1]}]},
        {"gecko_id": "dup2", "protocolSlug": "d2", "events": []}]}, open(src / "index.json", "w"))
    json.dump([{"id": "aaa-coin", "symbol": "aaa"}, {"id": "dup1", "symbol": "dd"}, {"id": "dup2", "symbol": "dd"}], open(src / "cglist.json", "w"))
    json.dump({"documentedData": {"data": [{"label": "x", "data": [{"timestamp": (d0 + k) * D, "unlocked": 1000.0} for k in range(10)]}]}},
              open(src / "sched_aaa.json", "w"))
    st = Store(str(tmp_path / "s"))
    r = IM.import_unlocks(st, str(src), log=lambda m: None)
    assert r["rows"] == 3 and r["skipped"]["symbol shared"] == 2           # the DD symbol belongs to two projects: left out
    st.write("binance_archive", "bars", "4h", pd.concat([bars("binance:perp:AAAUSDT", 60), bars("binance:perp:BBBUSDT", 60)], ignore_index=True))
    snap.create(st, "u", "test")
    spec = {"schema": "data/1", "snapshot": "u", "venue": "binance", "bar": "4h", "tables": ["bars", "unlocks"],
            "from": pd.Timestamp(T0 + H4, unit="ns", tz="UTC").isoformat(), "to": pd.Timestamp(T0 + 60 * H4, unit="ns", tz="UTC").isoformat()}
    pn = P.build(st, spec)
    assert set(pn.meta["unlocks"]) == {"binance:perp:AAAUSDT"}
    cx = Context(pn, np.ones(pn.shape, bool), "binance:perp:AAAUSDT")
    a = list(pn.instruments).index("binance:perp:AAAUSDT"); b = 1 - a
    t = pn.times; day3, day6 = (d0 + 3) * D * 10**9, (d0 + 6) * D * 10**9
    ud = cx.get("unlock_days", min_size=0.01, kind="any")
    i = int(np.searchsorted(t, day3 - 24 * 3600 * 10**9))                   # a day before the cliff
    assert abs(ud[i, a] - (day3 - t[i]) / 86400e9) < 1e-9 and np.isnan(ud[:, b]).all()
    j = int(np.searchsorted(t, day3, side="right"))                         # after day 3: the next is day 6 (size 0.002 < 1% -> none)
    assert np.isnan(ud[j, a]) and abs(cx.get("unlock_days", min_size=0.001, kind="any")[j, a] - (day6 - t[j]) / 86400e9) < 1e-9
    us = cx.get("unlock_size", days=2, kind="insider")
    assert abs(us[i, a] - 0.05) < 1e-12 and us[j, a] == 0 and np.isnan(us[i, b])
    assert abs(cx.get("unlock_size", days=2, kind="any")[i, a] - 0.06) < 1e-12   # insider and other rows of one day add up
    ss = cx.get("unlock_since", min_size=0.01, kind="insider")
    assert np.isnan(ss[i, a]) and abs(ss[j, a] - (t[j] - day3) / 86400e9) < 1e-9


def test_minute_statistics_and_1h_bars_from_the_archive(tmp_path):
    """The archive's snapshots -> 1h bars (cadence-aware completeness) and the ext:hl_minute table (hourly, additive),
    read on a 1h and on a 4h grid."""
    lz4 = pytest.importorskip("lz4.frame")
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import import_hl_minute as HM
    from bt.data import snapshot as snap, panel as P
    from bt.features import Context
    d = tmp_path / "arch"; d.mkdir(); rng = np.random.default_rng(0); allr = []
    for day, start, freq, n in (("20250101", "2025-01-01 00:00", "1min", 1440), ("20250102", "2025-01-02 00:00", "4min", 360)):
        ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
        px = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))) * (1.0 if day == "20250101" else 1.01)
        oi = 1000 + np.cumsum(rng.normal(0, 1.0, n))
        rows = pd.DataFrame({"time": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts], "coin": "ETH", "funding": 0.0, "open_interest": oi,
                             "prev_day_px": 1.0, "day_ntl_vlm": 6e6, "premium": 0.0, "oracle_px": px, "mark_px": px, "mid_px": px,
                             "impact_bid_px": px, "impact_ask_px": px})
        allr.append(rows)
        (d / f"{day}.csv.lz4").write_bytes(lz4.compress(rows.to_csv(index=False).encode()))
    st = Store(str(tmp_path / "store"))
    IM.import_hl_bars_archive(st, str(d), bar="1h", log=lambda m: None)
    b = st.read(st.files("hyperliquid_s3", "bars", "1h")).sort_values("time")
    assert len(b) == 48                                                     # both cadences give complete hours
    HM.main(st.root, str(d))
    snap.create(st, "m", "t")
    a = pd.concat(allr, ignore_index=True); a["time_ns"] = pd.to_datetime(a["time"], utc=True).dt.as_unit("ns").astype("int64")
    r = np.diff(np.log(a["mark_px"].to_numpy())); do = np.diff(np.log(a["open_interest"].to_numpy())); t = a["time_ns"].to_numpy()[1:]
    T0 = pd.Timestamp("2025-01-01", tz="UTC").value

    def want(lo, hi):                                                       # steps ending in (lo, hi]
        k = (t > lo) & (t <= hi)
        return (r[k] ** 2).sum(), (r[k][r[k] < 0] ** 2).sum(), np.minimum(do[k], 0).sum(), np.maximum(do[k], 0).sum()
    for bar, B in (("1h", HOUR), ("4h", 4 * HOUR)):
        if bar == "4h":
            IM.import_hl_bars_archive(st, str(d), bar="4h", log=lambda m: None); snap.create(st, "m4", "t")
        pn = P.build(st, {"schema": "data/1", "snapshot": "m" if bar == "1h" else "m4", "venue": "hyperliquid", "bar": bar, "tables": ["bars", f"ext:{HM.NAME}"],
                          "from": "2025-01-01 00:00", "to": "2025-01-02 20:00", "sources": ["hyperliquid_s3"]})
        cx = Context(pn, np.ones(pn.shape, bool), None)
        for T in (T0 + 2 * B, T0 + 24 * HOUR, T0 + 24 * HOUR + 2 * B):       # day 1, the bar that ends at midnight, day 2 (sparser snapshots)
            i = int(np.searchsorted(pn.times, T)); w = want(T - B, T)
            got = [cx.get("ext", name=HM.NAME, field=f)[i, 0] for f in ("rv2", "rv2_down", "oi_down", "oi_up")]
            assert np.allclose(got, w, rtol=1e-9, atol=1e-15), (bar, T, got, w)
        jump = cx.get("ext", name=HM.NAME, field="rv2")[int(np.searchsorted(pn.times, T0 + 24 * HOUR)), 0]
        assert jump > (np.log(1.01) ** 2) * 0.5                             # the step across midnight (a 1% jump, in the next file) is in the bar it closes
