import json, os, shutil
import numpy as np, pandas as pd, pytest
from bt.engine import overlap, simulate
from bt.strategy import portfolio as PF
from bt import metrics as M, execution as EX, registry as R

T0 = pd.Timestamp("2026-01-01 04:00", tz="UTC").value; B4 = 4 * 3600 * 10**9


def test_overlap_is_mean_of_last_h_books():
    Wt = np.array([[1.0], [0.0], [2.0], [0.0]])
    assert np.allclose(overlap(Wt, 2)[:, 0], [0.5, 0.5, 1.0, 1.0])


def test_top_bottom_picks_and_weights():
    s = np.array([[1, 5, 3, 2, np.nan, 4.0]])
    w = PF.top_bottom(s, n_long=2, n_short=1, gross=1.0, min_names=5)[0]
    assert np.allclose(w, [-0.5, 0.25, 0, 0, 0, 0.25])
    assert not PF.top_bottom(s, n_long=2, n_short=1, min_names=6).any()          # too few scored names: no book


def test_bucket_neutral_is_neutral_and_scaled():
    rng = np.random.default_rng(1); T, N = 3, 30
    s = rng.normal(size=(T, N)); bk = np.tile(np.arange(N) % 3, (T, 1)).astype(float); sig = rng.uniform(0.01, 0.05, (T, N))
    bf, ba = rng.uniform(0.5, 1.5, (T, N)), rng.uniform(-0.5, 1.0, (T, N))
    w = PF.bucket_neutral(s, bk, sig, {"btc": bf, "alt": ba}, share_per_side=0.2)
    for t in range(T):
        assert abs(np.abs(w[t]).sum() - 1) < 1e-12
        for e in (np.ones(N), bf[t], ba[t]):
            assert abs(w[t] @ e) < 1e-12


def test_simulate_timing_costs_funding_and_delay():
    times = T0 + B4 * np.arange(6); close = np.array([[100.0], [110.0], [99.0], [99.0], [99.0], [99.0]])
    ret = pd.DataFrame(close).pct_change().to_numpy(); fund = np.full((6, 1), 0.001)
    Wt = np.zeros((6, 1)); Wt[0, 0] = 1.0                                         # decide long at the close of bar 0
    L = simulate(Wt, 1, times, ["x"], close, ret, fund, np.array([5e-4]), np.array([0.0]), 1, 6)
    b = L.bars
    assert np.isclose(b["gross"][1], 0.10) and np.isclose(b["fees"][1], -5e-4) and np.isclose(b["funding"][1], -0.001)   # held over (0, 1]
    assert np.isclose(b["gross"][2], 0.0) and np.isclose(b["fees"][2], -5e-4)    # book expired after 1 bar: sold at close 1
    assert list(b["phase"]) == ["build"] + ["measure"] * 5                        # measured from bar 1, decisions from bar 0
    assert list(L.fills["qty"]) == [1.0, -1.0] and list(L.fills["price"]) == [100.0, 110.0]
    Ld = simulate(Wt, 1, times, ["x"], close, ret, fund, np.array([5e-4]), np.array([0.0]), 2, 6, delay=1)
    assert np.isclose(Ld.bars.set_index("time")["gross"][times[2]], -0.1) and list(Ld.fills["price"]) == [110.0, 99.0]     # filled one bar later


def test_metrics_and_alarms():
    n = 6 * 400; rng = np.random.default_rng(0)
    bars = pd.DataFrame({"time": T0 + B4 * np.arange(n), "gross": rng.normal(0.001, 0.01, n), "fees": -1e-4, "slippage": 0.0, "funding": 0.0,
                         "turnover": 0.1, "funding_cov": 1.0, "gross_exposure": 1.0})
    bars["net"] = bars["gross"] + bars["fees"]
    m = M.compute(bars, "4h")
    assert np.isclose(m["net"], bars["net"].sum() / (n / 2190) * 100, atol=1e-5) and np.isclose(m["turn_day"], 0.6)
    bi = pd.DataFrame({"instrument": ["a", "b"], "net": [bars["net"].sum() * 0.9, bars["net"].sum() * 0.1]})
    assert any("made 90%" in a for a in M.alarms(m, bi, bars))


def test_cost_rates_by_venue_and_multiplier():
    spec = {"schema": "execution/1", "fill": {"type": "taker_flat", "slippage_bps": 3}, "fees": {"hl:perp": {"taker_bps": 4.5}, "default": {"taker_bps": 5.0}},
            "cost_multiplier": 2}
    f, s = EX.cost_rates(EX.load(spec), ["hl:perp:BTC", "binance:perp:X"])
    assert np.allclose(f, [9e-4, 1e-3]) and np.allclose(s, [6e-4, 6e-4])
    with pytest.raises(ValueError):
        EX.load(dict(spec, fill={"type": "maker"}))


def test_execution_checks_rebates_and_missing_volatility():
    base = {"schema": "execution/1", "capital_usd": 1e6, "fees": {"default": {"taker_bps": 5.0, "maker_bps": -1.0}}}
    with pytest.raises(ValueError, match="coef"):
        EX.load(dict(base, fill={"type": "taker_impact", "curve": {"type": "sqrt", "spread_bps": 1}}))
    with pytest.raises(ValueError, match="increasing"):
        EX.load(dict(base, fill={"type": "taker_impact", "curve": {"type": "table", "points": [[0.01, 10], [0.0, 1]]}}))
    mk = EX.load(dict(base, fill={"type": "maker", "offset_sigma": 0.2}, cost_multiplier=2.0))
    assert np.isclose(EX.maker_rates(mk, ["x:perp:A"])[0], -0.5e-4)          # a stressed rebate shrinks, it does not double
    ex = EX.load(dict(base, fill={"type": "taker_impact", "curve": {"type": "sqrt", "spread_bps": 0, "coef": 1.0}}))
    sigma = np.array([[0.01, np.nan, 0.03]]); adv = np.array([[1e8, 1e8, 1e8]])
    imp = EX.impact_model(ex, adv, sigma, 6)(0, np.array([0.1, 0.1, 0.1]))
    assert imp[1] > imp[0] > 0                                     # a missing sigma is costed high, not at zero


def test_spread_by_adv_charges_illiquid_instruments_more():
    base = {"schema": "execution/1", "capital_usd": 1.0, "fees": {"default": {"taker_bps": 5.0}}}
    curve = {"type": "sqrt", "coef": 0.0, "spread_by_adv": [[1e5, 20.0], [1e7, 4.0]]}
    ex = EX.load(dict(base, fill={"type": "taker_impact", "curve": curve}))
    adv = np.array([[1e4, 1e5, 1e6, 1e7, 1e9, np.nan]]); sigma = np.full((1, 6), 0.01)
    bps = EX.impact_model(ex, adv, sigma, 6)(0, np.ones(6)) * 1e4
    assert np.allclose(bps, [20.0, 20.0, 12.0, 4.0, 4.0, 20.0])     # log interpolation, flat ends, missing ADV = least liquid
    assert np.allclose(EX.impact_model(dict(ex, cost_multiplier=2.0), adv, sigma, 6)(0, np.ones(6)) * 1e4, 2 * bps)
    with pytest.raises(ValueError, match="spread_by_adv"):
        EX.load(dict(base, fill={"type": "taker_impact", "curve": dict(curve, spread_by_adv=[[1e7, 4.0], [1e5, 20.0]])}))


def test_alpha_regression_with_the_factor_as_the_whole_universe():
    n = 6 * 300; rng = np.random.default_rng(3); f = rng.normal(0, 0.01, n)
    bars = pd.DataFrame({"time": T0 + B4 * np.arange(n), "gross": 0.8 * f + 1e-4, "fees": 0.0, "slippage": 0.0, "funding": 0.0,
                         "turnover": 0.0, "funding_cov": 1.0, "gross_exposure": 1.0})
    bars["net"] = bars["gross"]
    m = M.compute(bars, "4h", f, f.copy())                         # alt index = the factor (a BTC-only universe)
    assert np.isclose(m["beta_btc"], 0.8, atol=1e-6) and m["beta_alt"] is None


def test_trips_are_volume_weighted():
    from bt.report import _trips
    f = pd.DataFrame({"time": [1, 2, 3, 4, 5, 6], "qty": [0.5, 0.5, -0.5, -0.5, -1.0, 1.0], "price": [100, 110, 120, 130, 140, 150]})
    trips, still = _trips(f)
    assert trips[0][:4] == [1, 105.0, 4, 125.0] and np.isclose(trips[0][4], (125 / 105 - 1) * 100) and trips[1][1] == 140.0 and still is None


def test_family_and_run_id():
    a = {"schema": "strategy/1", "name": "a", "portfolio": {"type": "top_bottom", "n_long": 5}}
    b = {"schema": "strategy/1", "name": "b", "portfolio": {"type": "top_bottom", "n_long": 7}}
    c = {"schema": "strategy/1", "name": "a", "portfolio": {"type": "bucket_neutral", "n_long": 5}}
    assert R.family_id(a) == R.family_id(b) != R.family_id(c)
    assert R.run_id({"s": a}, "h", "c1") == R.run_id({"s": dict(a)}, "h", "c1") != R.run_id({"s": a}, "h", "c2")


def test_registry_counts_distinct_runs(tmp_path):
    reg = R.Registry(str(tmp_path))
    for rid, trial in (("r1", True), ("r1", True), ("r2", True), (None, False)):
        reg.append({"run_id": rid, "family": "f", "trial": trial})
    assert reg.trials("f") == {"this_strategy_family": 2, "registry_total": 2}


def test_alarm_when_funding_is_missing_for_a_month_with_positions():
    import numpy as np, pandas as pd
    from bt import metrics as M
    t = (pd.Timestamp("2026-10-01").value + np.arange(1, 6 * 61 + 1) * 4 * 3600 * 10**9).astype("int64")
    cov = np.where(pd.to_datetime(t - 1, unit="ns").month == 11, 0.0, 1.0)
    bars = pd.DataFrame({"time": t, "net": 0.001, "gross_exposure": 1.0, "funding_cov": cov})
    al = M.alarms({"sharpe": 1.0}, pd.DataFrame(columns=["instrument", "net"]), bars)
    assert any("funding data missing for 2026-11 (0% covered)" in a for a in al)
    assert not any("funding data missing" in a for a in M.alarms({"sharpe": 1.0}, pd.DataFrame(columns=["instrument", "net"]), bars.assign(funding_cov=1.0)))


def test_drawdown_counts_a_loss_in_the_first_bar():
    import numpy as np, pandas as pd
    from bt import metrics as M
    t = (np.arange(1, 13) * 4 * 3600 * 10**9).astype("int64")
    net = np.array([-0.05, 0.01, 0.01, -0.02] + [0.0] * 8)
    bars = pd.DataFrame({"time": t, "net": net, "gross": net, "fees": 0.0, "slippage": 0.0, "funding": 0.0, "turnover": 0.0, "gross_exposure": 1.0, "funding_cov": 1.0})
    assert abs(M.compute(bars, "4h")["maxdd"] - 5.0) < 1e-9          # 5% below starting capital after the first bar


def test_shuffled_labels_keep_each_bar_s_values_and_break_the_link():
    import numpy as np
    from types import SimpleNamespace as NS
    from bt import labels as LB
    rng = np.random.default_rng(0); base = rng.normal(size=(50, 12)); base[:, 0] = np.nan
    LB.LABELS["_test"] = lambda cx, **p: base
    try:
        y = LB.compute(NS(), {"name": "_test", "shuffle_seed": 3})
    finally:
        del LB.LABELS["_test"]
    assert np.isnan(y[:, 0]).all() and np.allclose(np.sort(y[:, 1:], axis=1), np.sort(base[:, 1:], axis=1))
    assert abs(np.corrcoef(y[:, 1:].ravel(), base[:, 1:].ravel())[0, 1]) < 0.2
