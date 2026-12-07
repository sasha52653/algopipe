"""Thesis event studies: events with a cooldown inside the window, simple market-adjusted signed returns net of funding
and costs, clustered t, side predictions and the mechanical verdict with a rising t bar."""
import numpy as np, pandas as pd, pytest
from bt.data.panel import Panel
from bt.util import BAR_NS
from pilot import thesis as TH

H4 = BAR_NS["4h"]; T0 = int(pd.Timestamp("2024-01-01", tz="UTC").value)


def panel(n=3000, k=30, effect=-0.02, seed=0, funding=0.0, conc=None):
    """k coins of random-walk prices; volume spikes on random bars (more often for coins listed in conc) and the coin
    then moves by `effect` relative to the market over the next 6 bars."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, (n, k)) + rng.normal(0, 0.01, (n, 1))
    vol = np.full((n, k), 1000.0)
    spike = rng.uniform(size=(n, k)) < 0.004
    big = np.zeros((n, k))
    for i, j in zip(*np.nonzero(spike)):
        if i + 7 < n:
            vol[i, j] = 9000.0
            e = effect * (10 if conc is not None and j in conc else (0 if conc is not None else 1))
            ret[i + 2:i + 8, j] += e / 6                                     # entry at i + 1 (delay 1), the move in the next 6 bars
            big[i, j] = 1
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    fields = {"close": close, "open": close, "high": close, "low": close, "volume": vol, "quote_volume": vol * close,
              "funding": np.full((n, k), funding)}
    ins = tuple(f"binance:perp:C{j:02d}USDT" for j in range(k))
    return Panel(T0 + H4 * np.arange(1, n + 1), ins, "4h", fields)


TH0 = {"name": "volume spike selling", "mechanism": "m", "losers": "l", "persistence": "p", "class": "behavioural", "bar": "4h",
       "universe": {}, "event": "field('volume') > 5000", "direction": "down", "horizon": 6, "horizons": [3, 6, 12],
       "predictions": [{"kind": "stable"}, {"kind": "control", "event": "field('volume') < 1500", "expect": "none"}]}
BARS = {"4h": {"max_horizon": 60}}


def study(pn, cost=0.0005):
    return TH.Study(pn, pn.instruments[0], cost)


def test_check_fills_defaults_and_rejects_bad_theses():
    t = TH.check(TH0, BARS)
    assert t["delay"] == 1 and t["cooldown"] == 6 and t["horizons"] == [3, 6, 12]
    for bad, msg in [({"direction": "sideways"}, "direction"), ({"class": "astrology"}, "class"), ({"event": "nosuch(bars=3)"}, "event"),
                     ({"horizon": 500}, "horizon"), ({"predictions": []}, "missing"), ({"bar": "1m"}, "bar"),
                     ({"predictions": [{"kind": "dose"}]}, "needs 'by'"), ({"predictions": [{"kind": "subset", "when": "x(", "expect": "holds"}]}, "prediction 1")]:
        with pytest.raises(TH.ThesisError, match=msg):
            TH.check({**TH0, **bad}, BARS)


def test_t_required_rises_slowly():
    assert TH.t_required(0) == 2.0 and TH.t_required(10) == 2.5 and TH.t_required(30) == 3.0 and TH.t_required(50) > TH.t_required(30)


def test_a_real_effect_passes_and_no_effect_fails():
    th = TH.check(TH0, BARS)
    r = study(panel()).run(th, "2024-01-05", "2025-04-01")
    P = r["primary"]
    assert r["events"] > 200 and P["mean"] > 0.012 and P["t"] > 5 and r["verdict"]["pass"], r["verdict"]
    assert r["horizons"]["3"]["mean"] < P["mean"]                            # half of the move by 3 bars
    r0 = study(panel(effect=0.0)).run(th, "2024-01-05", "2025-04-01")
    assert not r0["verdict"]["pass"] and abs(r0["primary"]["t"]) < 3
    assert "primary net mean" in " ".join(r0["verdict"]["reasons"])
    # the wrong direction loses
    rw = study(panel()).run(TH.check({**TH0, "direction": "up"}, BARS), "2024-01-05", "2025-04-01")
    assert rw["primary"]["mean"] < 0 and not rw["verdict"]["pass"]


def test_events_stay_inside_the_window_and_respect_the_cooldown():
    pn = panel(); s = study(pn); th = TH.check({**TH0, "cooldown": 30}, BARS)
    cx = s.cx({})
    ii, jj = s.events(th["event"], cx, "2024-03-01", "2024-09-01", 30, 1, 12)
    t = pn.times
    assert t[ii].min() >= pd.Timestamp("2024-03-01", tz="UTC").value
    assert t[ii + 1 + 12].max() < pd.Timestamp("2024-09-01", tz="UTC").value  # exits before the window ends
    for j in set(jj.tolist()):
        d = np.diff(ii[jj == j])
        assert (d >= 30).all()


def test_funding_and_costs_are_charged_to_the_traded_side():
    th = TH.check(TH0, BARS)
    a = study(panel(), cost=0.0).run(th, "2024-01-05", "2025-04-01")["primary"]
    b = study(panel(), cost=0.001).run(th, "2024-01-05", "2025-04-01")["primary"]
    assert abs((a["mean"] - b["mean"]) - 0.0015) < 1e-6                      # a round trip for the coin, half one for the hedge
    c = study(panel(funding=0.0002), cost=0.0).run(th, "2024-01-05", "2025-04-01")["primary"]
    assert abs((c["mean"] - a["mean"]) - 6 * 0.0002) < 1e-6                  # a short receives positive funding for 6 bars
    assert abs(c["funding_mean"] - 6 * 0.0002) < 1e-6


def test_a_result_carried_by_a_few_coins_fails_the_tail_check():
    th = TH.check({**TH0, "predictions": [{"kind": "stable"}]}, BARS)
    r = study(panel(conc={1, 2, 3})).run(th, "2024-01-05", "2025-04-01")
    assert r["primary"]["top5_share"] > 0.9
    assert not r["verdict"]["pass"] and any("five best coins" in x or "median" in x for x in r["verdict"]["reasons"])


def test_side_predictions():
    th = TH.check({**TH0, "predictions": [
        {"kind": "dose", "by": "field('volume')", "expect": "higher"},                       # constant dose: no split
        {"kind": "subset", "when": "field('close') > 0", "expect": "holds"},
        {"kind": "subset", "when": "field('close') > 0", "expect": "absent"},
        {"kind": "control", "event": "field('volume') < 1500", "expect": "weaker"}]}, BARS)
    r = study(panel()).run(th, "2024-01-05", "2025-04-01")
    p = r["predictions"]
    assert p[1]["holds"] is True and p[2]["holds"] is False and p[3]["holds"] is True
    assert p[0]["holds"] is False                                              # every event has the same volume: no dose effect
    assert r["verdict"]["predictions_held"] == "2/4"
    assert "events on" in TH.summary(r)


def test_the_bar_rises_with_tests():
    th = TH.check(TH0, BARS)
    pn = panel(effect=-0.006, seed=4)
    r = study(pn, 0.0).run(th, "2024-01-05", "2025-04-01", n_tested=0); t = r["primary"]["t"]
    assert 2.0 <= t < 4.0 and r["verdict"]["pass"], (t, r["verdict"])
    hi = study(pn, 0.0).run(th, "2024-01-05", "2025-04-01", n_tested=200)
    assert hi["verdict"]["t_required"] > t and not hi["verdict"]["pass"]


def test_events_without_a_market_return_are_dropped_not_fatal():
    pn = panel(); pn.fields["close"][100:140, :] = np.nan                  # bars where no coin has a price
    th = TH.check({**TH0, "predictions": [{"kind": "stable"}]}, BARS)
    r = study(pn).run(th, "2024-01-05", "2025-04-01")
    assert r["predictions"][0]["holds"] is not None and r["primary"]["n"] > 0


def test_sources_and_near_misses():
    assert TH.sources(TH0) == ["base"]
    assert TH.sources({**TH0, "event": "liq(bars=6, side='long') > 0.01", "predictions": [{"kind": "dose", "by": "ls_ratio()"}]}) == ["hl_flow", "positioning"]
    assert TH.sources({**TH0, "event": "ext(name='etf_flows', field='flows') > 0"}) == ["ext:etf_flows"]
    P = {"mean": 0.03, "t": 2.8}
    v = {"pass": False, "reasons": ["primary net mean +3.00% with t 2.80 (needs > 0 with t >= 3.4)"]}
    assert TH.near_miss(v, P) and not TH.near_miss(v, {"mean": 0.03, "t": 1.9})
    assert not TH.near_miss(dict(v, reasons=v["reasons"] + ["the median event loses"]), P)
    pn = panel(effect=-0.006, seed=4)
    r = study(pn, 0.0).run(TH.check(TH0, BARS), "2024-01-05", "2025-04-01", n_tested=200)
    assert not r["verdict"]["pass"] and r["verdict"]["near_miss"] and "NEAR MISS" in TH.summary(r)
