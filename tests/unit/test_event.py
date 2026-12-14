"""Event engine: equivalence with the vectorized engine, stops and cool-offs, intrabar stops, maker fills and fallback,
margin, kill switch, vol target, impact costs, routing, and the poison test against a lookahead fallback."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt.data import panel as P, scores as SC
from bt.features import Context
from bt import api, strategy as ST, execution as EX
from bt.strategy.build import universe_mask
from bt.engine.event import simulate_event, parse_rules, vol_scale
from bt.engine.checks import poison, first_difference

COLS = ["gross", "fees", "slippage", "funding", "net", "gross_exposure", "net_exposure", "turnover"]


@pytest.fixture(scope="module")
def gstore(tmp_path_factory):
    root = tmp_path_factory.mktemp("g") / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("scores"))
    return Store(str(root))


@pytest.fixture(scope="module")
def sid(gstore):
    return SC.put(gstore, MG.reversal_scores(gstore))


def test_event_engine_equals_vectorized_without_path_rules(gstore, sid):
    for k, (s, e) in MG.strategies(sid).items():
        v = api.backtest(s, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, engine="vector")
        ev = api.backtest(s, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, engine="event")
        assert ev["engine"]["engine"] == "event" and v["engine"] == {"engine": "vector"}
        a, b = v["ledger"].bars, ev["ledger"].bars
        assert list(a["time"]) == list(b["time"]) and list(a["phase"]) == list(b["phase"])
        assert np.max(np.abs(a[COLS].to_numpy() - b[COLS].to_numpy())) < 1e-12, k
        pa, pb = v["ledger"].positions, ev["ledger"].positions
        pa = pa[pa["weight"].abs() > 1e-12].reset_index(drop=True)
        assert pa[["time", "instrument"]].equals(pb[["time", "instrument"]]) and np.allclose(pa["weight"], pb["weight"], atol=1e-12, rtol=0)
        assert abs(v["metrics"]["net"] - ev["metrics"]["net"]) < 1e-6


# --------------------------------------------------------------------------------------------- hand-made paths
def _run(Wt, close, hold, risk=None, execution=None, high=None, low=None, sigma=0.01, start=None, end=None, margin=None, **kw):
    T, N = close.shape
    times = (np.arange(T) * 4 * 3600 * 10**9).astype(np.int64)
    ret = pd.DataFrame(close).pct_change(fill_method=None).to_numpy()
    sig = np.full((T, N), sigma)
    return simulate_event(np.asarray(Wt, float), hold, times, [f"x:perp:I{i}" for i in range(N)], close, close if high is None else high,
                          close if low is None else low, ret, None, sig, np.zeros(N), np.zeros(N), hold + 2 if start is None else start,
                          T if end is None else end, rules=parse_rules(risk, hold), execution=execution, margin=margin, **kw)


def _held(led, T):
    """Position held over (t-1, t] per bar, instrument 0."""
    q = np.zeros(T)
    p = led.positions[led.positions["instrument"] == "x:perp:I0"]
    q[(p["time"].to_numpy() // (4 * 3600 * 10**9)).astype(int)] = p["weight"].to_numpy()
    return q


def test_sigma_stop_closes_the_lot_at_the_close_that_crosses():
    T = 20; close = np.full((T, 2), 100.0)
    close[6:, 1] = 103.0; close[7:, 1] = 105.0                  # the short leg moves 3% then 5% against us
    Wt = np.zeros((T, 2)); Wt[3] = [5.0, -5.0]                    # one sub-book at bar 3, held 5 bars: lots of +1 / -1
    led, x = _run(Wt, close, 5, [{"rule": "stop", "side": "short", "sigma": 2.0, "horizon_bars": 4}], start=1)   # limit 2 x 1% x 2 = 4%
    ev = x["events"]
    assert list(ev["kind"]) == ["stop"] and ev["instrument"].iloc[0] == "x:perp:I1" and ev["time"].iloc[0] == 7 * 4 * 3600 * 10**9
    held = led.positions.pivot(index="time", columns="instrument", values="weight").fillna(0.0)
    assert held["x:perp:I1"].loc[7 * 14400 * 10**9] == -1.0 and 8 * 14400 * 10**9 not in held.index[held["x:perp:I1"] != 0]
    assert held["x:perp:I0"].loc[8 * 14400 * 10**9] == 1.0          # the long lot keeps its expiry (bar 8)
    led2, x2 = _run(Wt, close, 5, [{"rule": "stop", "side": "long", "sigma": 2.0, "horizon_bars": 4}], start=1)
    assert len(x2["events"]) == 0


def test_cooloff_bans_the_side_from_the_next_bar_and_lots_expiring_now_are_not_stopped():
    T = 24; close = np.full((T, 1), 100.0); close[10:] = 106.0
    Wt = np.zeros((T, 1)); Wt[1:] = -3.0                          # a short sub-book every bar, hold 3: lots of -1
    led, x = _run(Wt, close, 3, [{"rule": "stop", "side": "short", "pct": 0.05, "cooloff_bars": 4}], start=4)
    assert (x["events"]["kind"] == "stop").sum() == 2               # lots from bars 8 and 9; the bar-7 lot expires at 10
    q = _held(led, T)
    assert q[10] == -3                                              # held into bar 10: lots 7, 8, 9
    assert list(q[11:17]) == [-1, -1, -1, 0, 0, -1]                 # bar 10's decision is allowed, 11-14 banned, 15 trades again


def test_intrabar_stop_exits_at_the_stop_level():
    T = 12; close = np.full((T, 1), 100.0); close[6] = 98.0; close[7:] = 98.0
    low = close.copy(); low[6] = 93.0                               # trades 7% down inside bar 6, closes 2% down
    Wt = np.zeros((T, 1)); Wt[3] = 4.0                              # long lot of 1, bars 3..7
    rule = {"rule": "stop", "side": "long", "pct": 0.05}
    _, xc = _run(Wt, close, 4, [dict(rule, check="close")], low=low, start=1)
    led, xi = _run(Wt, close, 4, [dict(rule, check="intrabar")], low=low, start=1)
    assert len(xc["events"]) == 0 and len(xi["events"]) == 1
    row = led.bars[led.bars["time"] == 6 * 14400 * 10**9].iloc[0]
    assert abs(row["gross"] - (-0.05)) < 1e-15                      # exit at 95: 1 x (95 / 100 - 1)
    assert _held(led, T)[7] == 0


def test_maker_fills_only_when_the_next_bar_trades_through_and_fallback_uses_past_bars_only():
    T = 12; close = np.full((T, 1), 100.0); low = close.copy(); high = close.copy()
    low[5] = 99.2                                                   # not through the 99 limit (c=1, sigma 1%)
    low[6] = 98.9                                                   # through by more than 5 bps: fills at 99
    Wt = np.zeros((T, 1)); Wt[4] = 8.0                              # long lot of 1 decided at bar 4
    ex = {"type": "maker", "offset_sigma": 1.0, "through_bps": 5, "fallback_after_bars": None}
    led, x = _run(Wt, close, 8, None, execution=ex, high=high, low=low, start=1, maker_fee=np.array([2e-4]))
    f = led.fills
    assert list(f["kind"]) == ["maker"] and f["time"].iloc[0] == 6 * 14400 * 10**9 and f["price"].iloc[0] == 99.0
    row = led.bars[led.bars["time"] == 6 * 14400 * 10**9].iloc[0]
    assert abs(row["gross"] - (100 / 99 - 1)) < 1e-15 and abs(row["fees"] + 2e-4) < 1e-18
    led2, _ = _run(Wt, close, 8, None, execution=dict(ex, fallback_after_bars=1), high=high, low=low, start=1, maker_fee=np.array([2e-4]))
    f2 = led2.fills                                                 # unfilled in bar 5 -> taker at the close of bar 5
    assert list(f2["kind"]) == ["taker"] and f2["time"].iloc[0] == 5 * 14400 * 10**9


def test_margin_liquidates_and_stays_flat():
    T = 15; close = np.full((T, 1), 100.0); close[8:] = 30.0       # a 70% crash on a 3x long
    Wt = np.zeros((T, 1)); Wt[2:] = 3.0
    led, x = _run(Wt, close, 1, None, start=3, margin={"maintenance": 0.1, "liquidation_cost_bps": 100})
    assert x["liquidated_at"] == 8 * 14400 * 10**9 and list(x["events"]["kind"]) == ["liquidation"]
    q = _held(led, T)
    assert q[8] == 3 and (q[9:] == 0).all()
    assert led.bars[led.bars["time"] == 9 * 14400 * 10**9]["slippage"].iloc[0] == pytest.approx(-0.03)   # 100 bps on 3
    led, x = _run(Wt, close, 1, None, start=3, margin={"leverage": 2.0, "maintenance": 0.01})
    assert x["leverage_capped_bars"] > 0 and _held(led, T)[5] == 2.0


def test_kill_switch_goes_flat_and_resumes():
    T = 40; close = np.full((T, 1), 100.0); close[10:] = 80.0      # -20% on a long of 1
    Wt = np.zeros((T, 1)); Wt[2:] = 1.0
    led, x = _run(Wt, close, 1, [{"rule": "kill_switch", "drawdown_pct": 0.15, "resume_after_bars": 6}], start=3)
    q = _held(led, T)
    assert x["kill_switch_trips"] == 1 and (q[11:17] == 0).all() and q[17] == 1          # flat for exactly resume_after_bars bars
    led, x = _run(Wt, close, 1, [{"rule": "kill_switch", "drawdown_pct": 0.15}], start=3)
    assert (_held(led, T)[11:] == 0).all()


def test_intrabar_stop_order_expiring_lots_held_share_and_margin():
    # a lot expiring at this close is still held during the bar: an intrabar stop applies to it
    T = 12; close = np.full((T, 1), 100.0); low = close.copy(); low[7] = 90.0
    Wt = np.zeros((T, 1)); Wt[3] = 4.0                              # one long lot of 1, held over bars 4..7, expires at close 7
    led, x = _run(Wt, close, 4, [{"rule": "stop", "side": "long", "pct": 0.05, "check": "intrabar"}], low=low, start=1)
    assert len(x["events"]) == 1 and abs(led.bars.set_index("time")["gross"].loc[7 * 14400 * 10**9] - (-0.05)) < 1e-15
    # under a leverage cap the position is a share of the lot: only that share is re-priced to the stop level
    Wt = np.zeros((T, 1)); Wt[3] = 8.0; low = close.copy(); low[6] = 90.0     # lot of 2, capped to 1 x equity
    led, x = _run(Wt, close, 4, [{"rule": "stop", "side": "long", "pct": 0.05, "check": "intrabar"}], low=low, start=1, margin={"leverage": 1.0, "maintenance": 0.0})
    held = x["events"]["held"].iloc[0]; row = led.bars.set_index("time").loc[6 * 14400 * 10**9]
    assert 0.9 < held < 1.0001 and abs(row["gross"] - held * (-0.05)) < 1e-12
    # an intrabar stop happens before the close's margin check: the account it saves is not liquidated
    T = 10; close = np.full((T, 1), 100.0); close[5:] = 60.0; low = close.copy(); low[5] = 60.0
    Wt = np.zeros((T, 1)); Wt[2] = 6.0                              # long lot of 2 (2x leverage), from close 2
    led, x = _run(Wt, close, 3, [{"rule": "stop", "side": "long", "pct": 0.1, "check": "intrabar"}], low=low, start=1, margin={"maintenance": 0.3})
    assert x["liquidated_at"] is None and x["stops"] >= 1           # exits at 90: equity 0.8 > 0.3 x 2; on the close (60, equity 0.2) it is liquidated
    _, x2 = _run(Wt, close, 3, [{"rule": "stop", "side": "long", "pct": 0.1, "check": "close"}], low=low, start=1, margin={"maintenance": 0.3})
    assert x2["liquidated_at"] == 5 * 14400 * 10**9


def test_final_state_times_past_the_panel_and_rule_bounds():
    T = 10; close = np.full((T, 1), 100.0); close[8:] = 90.0
    Wt = np.zeros((T, 1)); Wt[7:] = 3.0
    _, x = _run(Wt, close, 3, [{"rule": "stop", "side": "long", "pct": 0.05, "cooloff_bars": 5}], start=4)
    st = x["state"]
    assert all(l.expires is not None and l.expires > (T - 1) * 14400 * 10**9 for l in st.lots)          # expiries after the last bar are real times
    assert all(v > (T - 1) * 14400 * 10**9 for v in st.banned.values())
    for bad in ({"rule": "stop", "pct": 0.1, "horizon_bars": 0}, {"rule": "stop", "pct": 0.1, "cooloff_bars": -1}, {"rule": "stop", "pct": 0.1, "check": "open"},
                {"rule": "kill_switch", "drawdown_pct": 0.1, "resume_after_bars": 1.5}, {"rule": "vol_target", "annual_vol": 0.2, "lookback_days": 0}):
        with pytest.raises(ValueError):
            parse_rules([bad], 4)


def test_vol_target_scale():
    T = 2000; rng = np.random.default_rng(1)
    ret = rng.normal(0, 0.01, (T, 1)); Wt = np.ones((T, 1))
    sc = vol_scale(Wt, 1, ret, None, {"annual_vol": 0.2, "lookback_days": 60, "max_scale": 5.0}, 6)
    want = 0.2 / (0.01 * np.sqrt(365 * 6))
    assert abs(np.median(sc[500:]) / want - 1) < 0.05 and sc[:150].max() == 1.0
    assert vol_scale(Wt, 1, ret, None, {"annual_vol": 5.0, "lookback_days": 60, "max_scale": 2.0}, 6).max() == 2.0


# --------------------------------------------------------------------------------------------- golden data
def test_routing_and_specs(gstore, sid):
    s, e = MG.strategies(sid)["top"]
    stop = dict(s, risk=[{"rule": "stop", "side": "short", "sigma": 2.5}])
    r = api.backtest(stop, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None)
    assert r["engine"]["engine"] == "event" and "stops" in r["engine"]
    with pytest.raises(ValueError, match="needs the event engine"):
        api.backtest(stop, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, engine="vector")
    mk = dict(MG.EXEC[e], fill={"type": "maker", "offset_sigma": 0.25, "through_bps": 5, "fallback_after_bars": 2})
    r = api.backtest(s, MG.DATA, mk, gstore, "2026-03-17 00:00", None)
    assert r["engine"]["engine"] == "event" and 0 < r["engine"]["maker_fill_share"] < 1
    for bad, words in ((dict(mk, fees={"default": {"taker_bps": 4.5}}), "maker_bps"),
                       (dict(MG.EXEC[e], fill={"type": "taker_impact", "curve": {"type": "sqrt", "coef": 1.0}}), "capital_usd"),
                       (dict(MG.EXEC[e], constraints={"min_order_usd": 10}), "constraints"),
                       (dict(MG.EXEC[e], margin={"maintenance": "venue_table"}), "venue table")):
        with pytest.raises(ValueError, match=words):
            EX.load(bad)


def test_impact_costs_equal_in_both_engines_and_follow_the_curve(gstore, sid):
    s, e = MG.strategies(sid)["top"]
    ex = dict(MG.EXEC[e], fill={"type": "taker_impact", "slippage_bps": 0.0, "curve": {"type": "sqrt", "spread_bps": 1.0, "coef": 0.5}}, capital_usd=1e6)
    v = api.backtest(s, MG.DATA, ex, gstore, "2026-03-17 00:00", None, engine="vector")
    ev = api.backtest(s, MG.DATA, ex, gstore, "2026-03-17 00:00", None, engine="event")
    assert np.max(np.abs(v["ledger"].bars[COLS].to_numpy() - ev["ledger"].bars[COLS].to_numpy())) < 1e-12
    flat = api.backtest(s, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None)
    assert v["metrics"]["slippage"] < flat["metrics"]["slippage"] < 0
    imp = EX.impact_model(dict(ex, fill=dict(ex["fill"], curve={"type": "table", "points": [[0.0, 2.0], [0.01, 12.0]]})), np.array([[1e8]]), np.array([[0.01]]), 6)
    assert imp(0, np.array([0.5]))[0] == pytest.approx(0.5 * 7e-4)    # $0.5m of $100m ADV = 0.5% -> 7 bps


def test_poison_passes_for_the_engine_and_catches_a_lookahead_fallback(gstore, sid):
    pn = P.build(gstore, MG.DATA)
    s = ST.load(dict(MG.strategies(sid)["top"][0], risk=[{"rule": "stop", "side": "both", "sigma": 1.5, "cooloff_bars": 6, "check": "intrabar"}]))
    cx = Context(pn, universe_mask(s, pn), "hl:perp:BTC"); Wt, rebook = ST.decisions(s, cx, gstore, with_rebook=True)
    A = {"close": pn["close"], "high": pn["high"], "low": pn["low"], "ret": cx.get("ret"), "funding": pn["funding"], "sigma": cx.get("sigma"), "Wt": Wt}
    ex = {"type": "maker", "offset_sigma": 0.5, "through_bps": 5, "fallback_after_bars": 1}; n = len(pn.instruments)

    def lookahead(t, d, want, age, bars):                         # knows whether the next bar misses the limit
        nx = min(t + 1, len(bars["close"]) - 1); c, sg = bars["close"][t], bars["sigma"][t]
        with np.errstate(invalid="ignore"):
            miss = np.where(d > 0, ~(bars["low"][nx] <= c * (1 - 0.5 * sg) * (1 - 5e-4)), ~(bars["high"][nx] >= c * (1 + 0.5 * sg) * (1 + 5e-4)))
        return want & (age + miss >= 1)

    def run(a, fb):
        return simulate_event(a["Wt"], 6, pn.times, pn.instruments, a["close"], a["high"], a["low"], a["ret"], a["funding"], a["sigma"], np.full(n, 4.5e-4),
                              np.full(n, 3e-4), 200, len(pn.times), rules=parse_rules(s["risk"], 6), rebook=rebook, execution=ex,
                              maker_fee=np.full(n, 1.5e-4), fallback=fb)[0]
    caught = 0
    for cut in (260, 300, 330, 370, 400):
        Z = poison(A, cut, np.random.default_rng(cut)); t = int(pn.times[cut])
        assert first_difference(run(A, None), run(Z, None), t) is None
        assert first_difference(run(A, None), run(Z, None), int(pn.times[-1])) is not None
        caught += first_difference(run(A, lookahead), run(Z, lookahead), t) is not None
    assert caught >= 4                     # a cut where the poisoned bar happens to give the same fills cannot show it


def test_maker_position_is_closed_when_the_price_ends():
    T = 14; close = np.full((T, 1), 100.0); close[8:] = np.nan       # delisted after bar 7
    low = close.copy(); low[5] = 98.0                                # the entry order fills in bar 5
    Wt = np.zeros((T, 1)); Wt[4:7] = 3.0                             # long lots of 1 at bars 4, 5, 6 (hold 3); the last expires at 9
    ex = {"type": "maker", "offset_sigma": 1.0, "through_bps": 5, "fallback_after_bars": None}
    led, _ = _run(Wt, close, 3, None, execution=ex, low=low, start=1)
    q = _held(led, T)
    assert q[9] > 0 and (q[10:] == 0).all()                          # the last lot expires at 9: its exit trades as taker, at the last price
    assert list(led.fills["kind"])[-1] == "taker"
    led, _ = _run(Wt, close, 3, None, execution=ex, low=low, start=1, close_missing=False)
    assert (_held(led, T)[10:] > 0).all()                            # the research simulation's behaviour: it stays for ever


def test_sigma_for_partner_columns_of_a_join():
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(0); T = 200
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, 3)), axis=0))
    main_sigma = np.full((T, 2), 0.02)
    pn = {"close": close}
    class Pn:                                                        # the two attributes the helper reads
        shape = (T, 3)
        def __getitem__(self, k): return pn[k]
    mv = NS(meta={"full_index": np.array([0, 2])}); cx = NS(get=lambda name: main_sigma, bpd=6)
    out = api._sigma_full(cx, Pn(), mv)
    assert (out[:, [0, 2]] == 0.02).all() and np.isnan(out[:41, 1]).all() and abs(out[-1, 1] / 0.01 - 1) < 0.2


def test_report_renders_for_both_engines(gstore, sid, tmp_path):
    from bt.report import render
    s, e = MG.strategies(sid)["top"]
    for strat in (s, dict(s, risk=[{"rule": "stop", "side": "short", "sigma": 2.0}])):
        r = api.run(strat, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, runs=str(tmp_path / "runs"))
        page = open(render(r["run_dir"])["report"]).read()
        assert "<svg" in page and ("Event engine" in page) == (r["engine"]["engine"] == "event")
        assert os.path.exists(os.path.join(r["run_dir"], "ledger", "events.parquet")) == (r["engine"]["engine"] == "event")


def test_price_and_trades_chart_for_a_single_instrument_run(gstore, tmp_path):
    from bt.report import render_chart, _trips
    one = {"schema": "strategy/1", "name": "ETH above its 5-day average", "bar": "4h", "universe": {"venue": "hyperliquid", "kind": "perp", "include": ["hl:perp:ETH"]},
           "signal": {"type": "none"}, "portfolio": {"type": "basket", "side": "long", "gross": 1.0, "hold_bars": 1, "when": "field('close') > mean(field('close'), 30)"}}
    runs = str(tmp_path / "runs")
    r = api.run(one, MG.DATA, MG.EXEC["research"], gstore, "2026-03-17 00:00", None, runs=runs)
    out = render_chart(r["run_dir"], gstore)
    page = open(out["chart"]).read()
    assert out["instrument"] == "hl:perp:ETH" and '"bars":30' in page and "__DATA__" not in page and out["trades"] > 3
    tr = pd.read_csv(os.path.join(r["run_dir"], "report", "trades.csv")); bars = pd.read_csv(os.path.join(r["run_dir"], "report", "bars.csv"))
    assert len(tr) == out["trades"] and (tr["side"] == "long").all()
    inpos = bars["position"] > 0                                   # the position follows the rule decided one bar earlier
    assert (inpos.iloc[1:].to_numpy() == (bars["price"] > bars["avg_30"]).iloc[:-1].to_numpy()).mean() > 0.99
    many = api.run(MG.strategies(SC.put(gstore, MG.reversal_scores(gstore)))["top"][0], MG.DATA, MG.EXEC["research"], gstore, "2026-03-17 00:00", None, runs=runs)
    assert render_chart(many["run_dir"], gstore)["chart"] is None
    f = pd.DataFrame({"time": [1, 2, 3, 4], "qty": [1.0, -1.0, -2.0, 2.0], "price": [100.0, 110.0, 100.0, 90.0]})
    trips, still = _trips(f)
    assert [round(x[4], 6) for x in trips] == [10.0, 10.0] and [x[5] for x in trips] == [1.0, -1.0] and still is None


def test_take_profit_and_trailing_stop_exits():
    T = 12; flat = np.full((T, 1), 100.0); Wt = np.zeros((T, 1)); Wt[3] = 4.0          # a long lot of 1, bars 3..7
    bar = lambda led, t: led.bars[led.bars["time"] == t * 14400 * 10**9].iloc[0]
    close = flat.copy(); close[6:] = 101.0; high = close.copy(); high[6] = 108.0       # trades 8% up inside bar 6, closes 1% up
    tp = {"rule": "take_profit", "side": "long", "pct": 0.05}
    _, xc = _run(Wt, close, 4, [dict(tp, check="close")], high=high, start=1)
    led, xi = _run(Wt, close, 4, [dict(tp, check="intrabar")], high=high, start=1)
    assert len(xc["events"]) == 0 and len(xi["events"]) == 1 and xi["events"]["kind"].iloc[0] == "take_profit"
    assert abs(bar(led, 6)["gross"] - 0.05) < 1e-15 and _held(led, T)[7] == 0          # filled at the target, 105
    op = close.copy(); op[6] = 107.0                                                    # the bar opens beyond the target: filled at the open
    led, _ = _run(Wt, close, 4, [dict(tp, check="intrabar")], high=high, start=1, open_=op)
    assert abs(bar(led, 6)["gross"] - 0.07) < 1e-15
    low = close.copy(); low[6] = 93.0                                                   # the same bar also trades 7% down: the order inside the bar is unknown, the loss is taken
    led, x = _run(Wt, close, 4, [dict(tp, check="intrabar"), {"rule": "stop", "side": "long", "pct": 0.05, "check": "intrabar"}], high=high, low=low, start=1)
    assert list(x["events"]["kind"]) == ["stop"] and abs(bar(led, 6)["gross"] - (-0.05)) < 1e-15
    up = flat.copy(); up[4] = 105.0; up[5:] = 110.0; lo = up.copy(); lo[6] = 103.0      # up 10%, then 6.4% off the best price inside bar 6
    tr = {"rule": "trailing_stop", "side": "long", "pct": 0.05, "check": "intrabar"}
    led, x = _run(Wt, up, 4, [tr, {"rule": "stop", "side": "long", "pct": 0.05, "check": "intrabar"}], low=lo, start=1)
    assert list(x["events"]["kind"]) == ["trailing_stop"]                               # 5% below the entry (95) was never reached
    assert abs(bar(led, 6)["gross"] - (104.5 / 110 - 1) * 1.0) < 1e-12 and _held(led, T)[7] == 0    # out at 110 x 0.95
    led, x = _run(-Wt, 200 - up, 4, [dict(tr, side="short")], high=200 - lo, start=1)   # the mirror image for a short: best price 90, out at 94.5
    assert list(x["events"]["kind"]) == ["trailing_stop"] and abs(bar(led, 6)["gross"] - (-(94.5 / 90 - 1))) < 1e-12
    _, x = _run(Wt, up, 4, [dict(tr, check="close")], low=lo, start=1)                   # on closes it never fell 5% from its best
    assert len(x["events"]) == 0
    for bad in ({"rule": "take_profit", "pct": 0.05, "sigma": 2}, {"rule": "trailing_stop"}, {"rule": "trailing_stop", "pct": 1.5}, {"rule": "take_profit", "pct": 0.05, "check": "x"}):
        with pytest.raises(ValueError):
            parse_rules([bad], 4)


def test_rebalance_charge_and_no_funding_is_no_coverage():
    """Audit findings 14, 15: holding a fixed notional through a move trades the move back, and that can be charged; a
    run with no funding applied does not report full funding coverage."""
    from bt.engine.vector import simulate
    T = 8; close = np.array([100, 100, 150, 100, 100, 100, 100, 100.0])[:, None]; ret = np.vstack([[np.nan], close[1:] / close[:-1] - 1])
    Wt = np.zeros((T, 1)); Wt[0:6] = 1.0; fee = np.array([0.001]); slip = np.array([0.0]); times = np.arange(T, dtype=np.int64) * 14400 * 10**9
    a = simulate(Wt, 1, times, ["x"], close, ret, None, fee, slip, 1, T).bars
    b = simulate(Wt, 1, times, ["x"], close, ret, None, fee, slip, 1, T, rebalance=True).bars
    assert abs(a["gross"].sum() - (0.5 - 1 / 3)) < 1e-12                       # the fixed-notional policy earns on a round trip of the price
    assert abs((a["fees"].sum() - b["fees"].sum()) - 0.001 * (0.5 + 1 / 3)) < 1e-12   # and trades 0.5 and 0.333 of notional to do it
    assert (a["funding_cov"].dropna() == 0).all()


def test_both_engines_charge_the_same_for_holding_fixed_notionals():
    from bt.engine.vector import simulate
    rng = np.random.default_rng(5); T, N, H = 80, 4, 3
    close = 100 * np.cumprod(1 + rng.normal(0, 0.02, (T, N)), 0); ret = np.vstack([np.full((1, N), np.nan), close[1:] / close[:-1] - 1])
    Wt = rng.normal(0, 0.2, (T, N)); fee = np.full(N, 0.0005); slip = np.full(N, 0.0003); times = np.arange(T, dtype=np.int64) * 14400 * 10**9
    fund = rng.normal(0, 1e-4, (T, N)); sig = np.full((T, N), 0.02)
    v = simulate(Wt, H, times, list("abcd"), close, ret, fund, fee, slip, 10, T, rebalance=True).bars
    e, _ = simulate_event(Wt, H, times, list("abcd"), close, close, close, ret, fund, sig, fee, slip, 10, T, rebalance=True)
    v0 = simulate(Wt, H, times, list("abcd"), close, ret, fund, fee, slip, 10, T).bars
    m = v["phase"] == "measure"
    for c in ("gross", "fees", "slippage", "funding", "net", "turnover"):
        assert np.abs(v.loc[m, c].to_numpy() - e.bars.loc[e.bars["phase"] == "measure", c].to_numpy()).max() < 1e-12, c
    assert v.loc[m, "fees"].sum() < v0.loc[m, "fees"].sum() and abs(v.loc[m, "gross"].sum() - v0.loc[m, "gross"].sum()) < 1e-12
