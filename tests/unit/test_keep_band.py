"""The no-trade band of a top/bottom book: held names stay while they rank within n + keep; keep 0 is the plain book."""
import numpy as np, pytest
from bt.strategy import portfolio as PF
from bt import api
from test_pilot import cfg, strat  # noqa: F401
from pilot import loop as LP


def test_held_names_stay_inside_the_band_and_leave_outside_it():
    #            a  b  c  d  e  f  g  h
    x = np.array([[8, 7, 6, 5, 4, 3, 2, 1],
                  [6, 8, 7, 5, 4, 1, 3, 2],        # a slips to rank 3 (inside top 2+1): stays; h rises to rank 7 from the bottom: g,h -> f is new lowest
                  [1, 8, 7, 6, 5, 4, 3, 2],        # a falls to the bottom: leaves the longs
                  [np.nan] * 6 + [1, 2],           # too few names: no book, memory emptied
                  [8, 7, 6, 5, 4, 3, 2, 1]], float)
    W0 = PF.top_bottom(x, n_long=2, n_short=2, min_names=4)
    W1 = PF.top_bottom(x, n_long=2, n_short=2, min_names=4, keep=1)
    assert np.array_equal(W0[0], W1[0]) and (W1[0] > 0).nonzero()[0].tolist() == [0, 1]
    assert (W0[1] > 0).nonzero()[0].tolist() == [1, 2] and (W1[1] > 0).nonzero()[0].tolist() == [0, 1]       # the plain book trades a for c; the band keeps a
    assert (W1[1] < 0).nonzero()[0].tolist() == [6, 7]                         # g (rank 3 from the bottom) and h stay short; the plain book would take f
    assert (W0[1] < 0).nonzero()[0].tolist() == [5, 7]
    assert (W1[2] > 0).nonzero()[0].tolist() == [1, 2] and (W1[2] < 0).nonzero()[0].tolist() == [6, 7]       # a left the longs; g and h are still within the bottom 3, so they stay short
    assert not W1[3].any() and np.array_equal(W1[4], W0[4])
    for W in (W0, W1):
        assert np.allclose(np.abs(W[[0, 1, 2, 4]]).sum(1), 1.0) and np.allclose(W.sum(1), 0.0)
    with pytest.raises(ValueError):
        PF.top_bottom(x, n_long=2, n_short=2, keep=-1)
    one = PF.top_bottom(x[:2], n_long=2, n_short=0, min_names=4, keep=1)
    assert (one[1] > 0).nonzero()[0].tolist() == [0, 1] and np.allclose(one.sum(1), 1.0)


def test_a_band_cuts_turnover_in_a_backtest(cfg):
    P = LP.Pilot(LP.load_config(cfg), None, log=lambda m: None)
    s0 = strat("-mom(bars=3)", hold=1, name="plain"); s1 = strat("-mom(bars=3)", hold=1, name="band"); s1["portfolio"]["keep"] = 2
    assert P.check(s0) is None and P.check(s1) is None                       # the schema and the strategy checks accept the key
    P.use("4h"); d = LP.dev_window(P.tcfg)
    r0 = api.backtest(s0, P.datas[P.dk], P.ex, P.store, d["from"], d["to"])
    r1 = api.backtest(s1, P.datas[P.dk], P.ex, P.store, d["from"], d["to"])
    t0, t1 = r0["metrics"]["turn_day"], r1["metrics"]["turn_day"]
    assert t1 < 0.8 * t0 and abs(r1["metrics"]["cost"]) < abs(r0["metrics"]["cost"])
