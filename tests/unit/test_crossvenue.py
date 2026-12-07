"""Daily bars built from 4h bars; two-exchange pairs: a traded partner pays its own venue's funding, by_sign sets each
asset's direction from the signal, and fund_gap / px_gap read the joined exchange."""
import os
import numpy as np, pandas as pd, pytest
from bt.util import BAR_NS
from bt.data.store import Store
from bt.data import snapshot as snap, panel as P, derive as DV
from bt.features import Context
from bt.strategy import portfolio as PF
from test_data import bars, T0, H4

D1 = BAR_NS["1d"]


def test_daily_bars_from_4h_need_all_but_one_part(tmp_path):
    st = Store(str(tmp_path / "s"))
    b = bars("binance:perp:AAAUSDT", 6 * 4)                         # 4 days of 4h bars from T0 + 4h
    b = b[b["time"] != T0 + 6 * H4 + 2 * H4]                         # day 2 misses one bar: kept
    b = b[~b["time"].isin([T0 + 12 * H4 + k * H4 for k in (1, 2)])]  # day 3 misses two: left out
    st.write("binance_archive", "bars", "4h", b)
    r = DV.derive_from_bars(st, "binance", ["binance_repair", "binance_archive"])
    d = st.read(st.files("binance_from_4h", "bars", "1d")).sort_values("time")
    assert list((d["time"] - T0) // D1) == [1, 2, 4] and r["added"] == 3
    day1 = b[(b["time"] > T0) & (b["time"] <= T0 + D1)]
    x = d.iloc[0]
    assert x["open"] == day1["open"].iloc[0] and x["close"] == day1["close"].iloc[-1] and x["high"] == day1["high"].max()
    assert abs(x["volume"] - day1["volume"].sum()) < 1e-9 and x["avail_time"] == x["time"]
    # a day in progress (five parts, its closing bar not there yet) is not written short
    st2 = Store(str(tmp_path / "s2")); st2.write("binance_archive", "bars", "4h", bars("binance:perp:AAAUSDT", 11))
    DV.derive_from_bars(st2, "binance", ["binance_archive"])
    assert list((st2.read(st2.files("binance_from_4h", "bars", "1d"))["time"] - T0) // D1) == [1]


def mk(tmp_path, n=40):
    st = Store(str(tmp_path / "store"))
    st.write("hyperliquid_api", "bars", "4h", pd.concat([bars("hl:perp:AAA", n), bars("hl:perp:BBB", n, price=50)], ignore_index=True))
    st.write("binance_archive", "bars", "4h", pd.concat([bars("binance:perp:AAAUSDT", n, price=100 * 1.01), bars("binance:perp:BBBUSDT", n, price=50)], ignore_index=True))
    hours = T0 + 3600 * 10**9 * np.arange(1, 4 * n + 1)
    f = lambda ins, r: pd.DataFrame({"time": hours, "instrument": ins, "rate": r})
    st.write("hyperliquid_api", "funding", None, pd.concat([f("hl:perp:AAA", 2e-5), f("hl:perp:BBB", -1e-5)], ignore_index=True))
    st.write("binance_archive", "funding", None, pd.concat([f("binance:perp:AAAUSDT", 5e-6), f("binance:perp:BBBUSDT", 5e-6)], ignore_index=True))
    os.makedirs(os.path.join(st.root, "meta"), exist_ok=True)
    pd.DataFrame({"asset": ["AAA", "AAA", "BBB", "BBB"], "instrument": ["hl:perp:AAA", "binance:perp:AAAUSDT", "hl:perp:BBB", "binance:perp:BBBUSDT"],
                  "multiplier": 1.0}).to_csv(os.path.join(st.root, "meta", "symbols.csv"), index=False)
    snap.create(st, "s1")
    spec = {"schema": "data/1", "snapshot": "s1", "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"],
            "from": str(pd.Timestamp(T0 + 30 * H4, tz="UTC")), "to": str(pd.Timestamp(T0 + n * H4, tz="UTC")), "funding_time_round": "none", "factor": "hl:perp:BBB",
            "extra": [{"venue": "binance", "kind": "perp", "tables": ["bars", "funding"], "join": "asset", "as": "bn", "trade": True}]}
    return st, spec


def test_a_traded_partner_pays_its_own_funding_and_the_gaps_read_the_join(tmp_path):
    st, spec = mk(tmp_path); pn = P.build(st, spec)
    j = pn.instruments.index("binance:perp:AAAUSDT"); i = pn.instruments.index("hl:perp:AAA")
    assert np.allclose(pn["funding"][2:, j], 4 * 5e-6) and np.allclose(pn["funding"][2:, i], 4 * 2e-5)
    mv = pn.main_view(); cx = Context(mv, np.isfinite(mv["close"]), "hl:perp:BBB")
    a = mv.instruments.index("hl:perp:AAA"); b = mv.instruments.index("hl:perp:BBB")
    fg = cx.get("fund_gap", bars=3)
    assert abs(fg[5, a] - 3 * 4 * (2e-5 - 5e-6)) < 1e-12 and abs(fg[5, b] - 3 * 4 * (-1e-5 - 5e-6)) < 1e-12
    assert abs(cx.get("px_gap")[5, a] - np.log(1 / 1.01)) < 1e-9


def test_by_sign_sets_each_assets_direction():
    T, ins = 3, ["hl:perp:AAA", "hl:perp:BBB", "binance:perp:AAAUSDT", "binance:perp:BBBUSDT"]
    act = np.zeros((T, 4), bool); act[:, :2] = True
    sign = np.zeros((T, 4)); sign[:, 0] = 1.0; sign[:, 1] = -1.0
    W = PF.pair(act, {"hl:perp:AAA": "binance:perp:AAAUSDT", "hl:perp:BBB": "binance:perp:BBBUSDT"}, ins, sign=sign)
    assert np.allclose(W[0], [-0.5, 0.5, 0.5, -0.5]) and np.allclose(W.sum(1), 0)


def test_a_funding_pair_backtests_and_earns_the_funding_gap(tmp_path):
    from bt import api
    st, spec = mk(tmp_path)
    s = {"schema": "strategy/1", "name": "gap", "bar": "4h", "universe": {"venue": "hyperliquid", "kind": "perp"},
         "signal": {"type": "expression", "expr": "fund_gap(bars=3)"}, "portfolio": {"type": "pair", "join": "bn", "by_sign": True, "size": 1.0, "hold_bars": 1}}
    ex = {"schema": "execution/1", "name": "x", "fill": {"type": "taker_flat", "slippage_bps": 0.0, "delay_bars": 0},
          "fees": {"default": {"taker_bps": 0.0, "maker_bps": 0.0}}, "funding": {"enabled": True}}
    o = api.backtest(s, spec, ex, st, str(pd.Timestamp(T0 + 34 * H4, tz="UTC")), spec["to"])
    assert o["metrics"]["funding"] > 0                               # short where funding is higher, long where lower


def test_gap_features_are_missing_on_another_exchanges_rows(tmp_path):
    st, spec = mk(tmp_path)
    bn = dict(spec, venue="binance", factor="binance:perp:BBBUSDT"); bn.pop("extra")
    pn = P.build(st, bn); cx = Context(pn, np.isfinite(pn["close"]), "binance:perp:BBBUSDT")
    assert np.isnan(cx.get("fund_gap", bars=3)).all() and np.isnan(cx.get("px_gap")).all()
    hl = dict(spec); hl.pop("extra"); ph = P.build(st, hl)
    with pytest.raises(ValueError, match="join"):
        Context(ph, np.isfinite(ph["close"]), "hl:perp:BBB").get("fund_gap", bars=3)
