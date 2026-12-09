"""Vetted connectors: Binance positioning metrics and Hyperliquid fills -> store tables -> panel fields -> features."""
import io, json, zipfile
import numpy as np, pandas as pd, pytest
from bt.data import connectors as CN, snapshot as snap, panel as P
from bt.data.store import Store
from bt.features import Context
from test_data import bars, T0, H4

H = 3600 * 10**9


def metrics_zip(sym, day):
    t = pd.date_range(day, periods=288, freq="5min", tz="UTC")
    d = pd.DataFrame({"create_time": t.strftime("%Y-%m-%d %H:%M:%S"), "symbol": sym, "sum_open_interest": np.arange(288) + 100.0,
                      "sum_open_interest_value": 1e6, "count_toptrader_long_short_ratio": 1.5, "sum_toptrader_long_short_ratio": 1.2,
                      "count_long_short_ratio": np.linspace(1, 2, 288), "sum_taker_long_short_vol_ratio": 0.8})
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w"); z.writestr(f"{sym}-metrics-{day}.csv", d.to_csv(index=False)); z.close()
    return b.getvalue()


def test_positioning_keeps_minute_55_and_the_panel_reads_it_five_minutes_late(tmp_path):
    day = pd.Timestamp(T0, unit="ns", tz="UTC").strftime("%Y-%m-%d")
    df = CN.BinancePositioning.parse(metrics_zip("AAAUSDT", day), "AAAUSDT")
    assert len(df) == 24 and ((df["time"] % H) == 55 * 60 * 10**9).all() and df["instrument"].iloc[0] == "binance:perp:AAAUSDT"
    st = Store(str(tmp_path / "s")); st.write("binance_vision", "positioning", None, df)
    st.write("binance_archive", "bars", "4h", bars("binance:perp:AAAUSDT", 12))
    snap.create(st, "p", "t")
    spec = {"schema": "data/1", "snapshot": "p", "venue": "binance", "bar": "4h", "tables": ["bars", "positioning"],
            "from": pd.Timestamp(T0 + H4, unit="ns", tz="UTC").isoformat(), "to": pd.Timestamp(T0 + 12 * H4, unit="ns", tz="UTC").isoformat()}
    pn = P.build(st, spec)
    i = 1; T = pn.times[i]                                                   # bar at T0 + 8h reads the 07:55 snapshot
    row = df[df["time"] == T - 5 * 60 * 10**9]
    assert pn["pos.ls_accounts"][i, 0] == row["ls_accounts"].iloc[0]
    assert np.isnan(pn["pos.ls_accounts"][-1, 0])                            # day 2 not in the table: missing after 3 hours
    cx = Context(pn, np.ones(pn.shape, bool), "binance:perp:AAAUSDT")
    assert abs(cx.get("ls_ratio", kind="accounts")[i, 0] - np.log(row["ls_accounts"].iloc[0])) < 1e-12
    assert cx.get("ls_chg", bars=1, kind="accounts")[i, 0] > 0 and abs(cx.get("taker_ls", bars=1)[i, 0] - np.log(0.8)) < 1e-12
    with pytest.raises(ValueError, match="Binance only"):
        P.build(st, dict(spec, venue="hyperliquid"))
    oi = cx.get("oi_chg", bars=1)                                            # open interest from the snapshots on Binance data
    assert abs(oi[2, 0] - np.log(pn["pos.oi"][2, 0] / pn["pos.oi"][1, 0])) < 1e-12 and pn["pos.oi"][2, 0] > pn["pos.oi"][1, 0]
    turn = cx.get("oi_turn")
    k = 5                                                                    # the first bar with a full day of volume behind it
    assert np.isnan(turn[k - 1, 0]) and abs(turn[k, 0] - np.log(pn["pos.oi_usd"][k, 0] / pn["quote_volume"][:k + 1, 0].sum())) < 1e-9


def test_a_binance_join_brings_its_positioning_to_another_venue(tmp_path):
    day = pd.Timestamp(T0, unit="ns", tz="UTC").strftime("%Y-%m-%d")
    df = CN.BinancePositioning.parse(metrics_zip("AAAUSDT", day), "AAAUSDT")
    st = Store(str(tmp_path / "s")); st.write("binance_vision", "positioning", None, df)
    st.write("binance_archive", "bars", "4h", bars("binance:perp:AAAUSDT", 12))
    st.write("hyperliquid_api", "bars", "4h", pd.concat([bars("hl:perp:AAA", 12), bars("hl:perp:ZZZ", 12)]))
    import os; os.makedirs(os.path.join(st.root, "meta"), exist_ok=True)
    pd.DataFrame({"asset": ["AAA", "AAA", "ZZZ"], "instrument": ["hl:perp:AAA", "binance:perp:AAAUSDT", "hl:perp:ZZZ"],
                  "multiplier": 1.0}).to_csv(os.path.join(st.root, "meta", "symbols.csv"), index=False)
    snap.create(st, "j", "t")
    rng = {"from": pd.Timestamp(T0 + H4, unit="ns", tz="UTC").isoformat(), "to": pd.Timestamp(T0 + 12 * H4, unit="ns", tz="UTC").isoformat()}
    bn = P.build(st, dict(rng, schema="data/1", snapshot="j", venue="binance", bar="4h", tables=["bars", "positioning"]))
    hl = P.build(st, dict(rng, schema="data/1", snapshot="j", venue="hyperliquid", bar="4h", tables=["bars"],
                          extra=[{"venue": "binance", "kind": "perp", "tables": ["bars", "positioning"], "as": "bn"}]))
    a, z = hl.instruments.index("hl:perp:AAA"), hl.instruments.index("hl:perp:ZZZ")
    assert np.array_equal(hl["pos.ls_accounts"][:, a], bn["pos.ls_accounts"][:, 0], equal_nan=True) and np.isnan(hl["pos.ls_accounts"][:, z]).all()
    assert hl.meta["pos_from"] == "bn"
    cx = Context(hl, np.ones(hl.shape, bool), "hl:perp:AAA")
    assert np.isfinite(cx.get("ls_ratio")[1, a]) and np.isnan(cx.get("ls_ratio")[1, z])
    turn = cx.get("oi_turn"); k = 5                                          # Binance's open interest over Binance's volume
    assert abs(turn[k, a] - np.log(hl["pos.oi_usd"][k, a] / hl["bn.quote_volume"][:k + 1, a].sum())) < 1e-9


def fill(user, coin, dir_, px, sz, t_ms, crossed=True, liq=None):
    f = {"coin": coin, "px": str(px), "sz": str(sz), "time": t_ms, "dir": dir_, "crossed": crossed}
    if liq:
        f["liquidation"] = {"liquidatedUser": liq, "markPx": str(px), "method": "market"}
    return [user, f]


def test_fills_are_aggregated_by_direction_and_liquidated_side():
    t = T0 // 10**6 + 10
    old = [json.dumps(fill("u1", "AAA", "Open Long", 10, 2, t)), json.dumps(fill("u2", "AAA", "Open Short", 10, 2, t, crossed=False)),
           json.dumps(fill("u3", "AAA", "Close Long", 10, 5, t, liq="u3")), json.dumps(fill("u4", "AAA", "Close Short", 10, 5, t, crossed=False, liq="u3")),
           json.dumps(fill("u5", "@107", "Buy", 1, 1, t)), json.dumps(fill("u6", "xyz:NVDA", "Open Long", 1, 1, t))]
    a = CN.aggregate_fills(old)
    assert len(a) == 1 and a["instrument"].iloc[0] == "hl:perp:AAA" and a["time"].iloc[0] == T0 + H
    r = a.iloc[0]
    assert r["tk_open_long"] == 20 and r["tk_open_short"] == 0 and r["tk_close_long"] == 50     # the liquidated taker's close counts as taker flow
    assert r["liq_long"] == 50 and r["liq_short"] == 0 and r["n_liq"] == 1 and r["fills"] == 4  # u4 is the counterparty, not liquidated
    blk = [json.dumps({"block_time": "x", "events": [fill("u1", "BBB", "Close Short", 2, 3, t, liq="u1"), fill("u2", "BBB", "Open Long", 2, 3, t)]})]
    b = CN.aggregate_fills(blk, hour_end_ns=T0 + 5 * H)
    assert b.set_index("instrument").loc["hl:perp:BBB", "liq_short"] == 6 and (b["time"] == T0 + 5 * H).all()


def test_flow_sums_hours_into_bars_and_is_missing_outside_coverage(tmp_path):
    st = Store(str(tmp_path / "s"))
    st.write("hyperliquid_api", "bars", "4h", bars("hl:perp:AAA", 12))
    hrs = T0 + H * np.arange(5, 13)                                           # hours ending 05:00 .. 12:00
    st.write("hyperliquid_node", "hl_flow", None, pd.DataFrame({"time": hrs, "instrument": "hl:perp:AAA", "liq_long": 1.0, "tk_open_long": 2.0}))
    snap.create(st, "f", "t")
    spec = {"schema": "data/1", "snapshot": "f", "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "hl_flow"],
            "from": pd.Timestamp(T0 + H4, unit="ns", tz="UTC").isoformat(), "to": pd.Timestamp(T0 + 12 * H4, unit="ns", tz="UTC").isoformat()}
    pn = P.build(st, spec)
    t = list(pn.times)
    assert pn["flow.liq_long"][t.index(T0 + 2 * H4), 0] == 4.0 and pn["flow.liq_long"][t.index(T0 + 3 * H4), 0] == 4.0   # (4h, 8h], (8h, 12h]
    assert np.isnan(pn["flow.liq_long"][t.index(T0 + 5 * H4), 0])           # after the last hour: not covered
    cx = Context(pn, np.ones(pn.shape, bool), "hl:perp:AAA")
    assert np.isfinite(cx.get("liq", bars=1, side="long")[t.index(T0 + 2 * H4), 0]) and cx.get("open_flow", bars=1)[t.index(T0 + 2 * H4), 0] > 0
    with pytest.raises(ValueError, match="Hyperliquid only"):
        P.build(st, dict(spec, venue="binance"))


def test_features_of_a_missing_table():
    from bt.data.panel import Panel
    n = 10; f = {k: np.ones((n, 1)) for k in ("close", "volume")}
    hl = Context(Panel(T0 + H4 * np.arange(n), ("hl:perp:AAA",), "4h", f), np.ones((n, 1), bool), "hl:perp:AAA")
    assert np.isnan(hl.get("ls_ratio")).all()                                 # Binance positioning on a Hyperliquid panel: missing
    with pytest.raises(ValueError, match="hl_flow"):
        hl.get("liq", bars=2)
    assert set(CN.CONNECTORS) == {"binance_positioning", "hl_fills"} and all(c.describe() for c in CN.CONNECTORS.values())


def test_research_only_tables_are_named_for_enrollment():
    from pilot.loop import tables_used
    s = {"signal": {"type": "expression", "expr": "rank(liq(bars=6, side='long'))"}, "portfolio": {"when": "unlock_days(min_size=0.01) < 5"}}
    assert tables_used(s) == {"hl_flow", "unlocks"}
    assert tables_used({"signal": {"expr": "rank(mom(bars=6)) + liquidity(bars=3)"}}) == set()
