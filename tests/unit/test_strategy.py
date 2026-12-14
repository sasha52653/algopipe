"""Phase 3: expression language, feature library, portfolio types, universe rules, model bundles."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt.data import panel as P, universe as U
from bt.features import Context
from bt.features.library import portable64, matrix
from bt.strategy import expr as E, portfolio as PF
from bt.strategy.build import universe_mask, load, InvalidSpec


@pytest.fixture(scope="module")
def gx(tmp_path_factory):
    root = tmp_path_factory.mktemp("s") / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("scores", "models"))
    st = Store(str(root)); pn = P.build(st, MG.DATA)
    return st, pn, Context(pn, universe_mask({"universe": MG.UNI}, pn), "hl:perp:BTC")


@pytest.mark.parametrize("bad, why", [("__import__('os')", "unknown"), ("mom(6)", "keyword"), ("mean(sigma, 2000)", "limit"),
                                      ("a.b", "cannot read"), ("rank(rank(rank(rank(rank(rank(sigma))))))", "nests"),
                                      ("clip(sigma, 1)", "arguments"), ("sum(sigma, n)", "unknown")])
def test_expression_rejects(bad, why):
    with pytest.raises(E.ExprError, match=why):
        E.parse(bad)


def test_expression_node_limit():
    with pytest.raises(E.ExprError, match="nodes"):
        E.parse(" + ".join(["sigma"] * 21))


def test_expression_values_equal_pandas(gx):
    _, pn, cx = gx
    c = pd.DataFrame(pn["close"])
    np.testing.assert_array_equal(E.evaluate(E.parse("mean(field('close'), 3)"), cx), c.rolling(3).mean().to_numpy())
    np.testing.assert_array_equal(E.evaluate(E.parse("delta(log(field('close')), 6)"), cx), np.log(c).diff(6).to_numpy())
    r = E.evaluate(E.parse("rank(mom(bars=6))"), cx)
    assert np.isnan(r[~cx.universe]).all() and np.nanmax(np.abs(r)) <= 0.5               # ranks only universe members
    w = E.evaluate(E.parse("where(mom(bars=6) > 0, 1, -1)"), cx)
    assert set(np.unique(w)) <= {-1.0, 1.0}
    s = E.evaluate(E.parse("-sum(lret, 3) / (sigma * sqrt(3))"), cx)
    ref = -(pd.DataFrame(cx.get("lret")).rolling(3, min_periods=3).sum() / (pd.DataFrame(cx.get("sigma")) * np.sqrt(3)))
    np.testing.assert_array_equal(s, ref.to_numpy())


def test_strategy_file_with_bad_formula_is_invalid():
    s = {"schema": "strategy/1", "name": "x", "universe": MG.UNI, "bar": "4h", "signal": {"type": "expression", "expr": "mom(bars=6) +"},
         "portfolio": {"type": "top_bottom", "n_long": 1, "n_short": 1}}
    with pytest.raises(InvalidSpec):
        load(s)
    ok = dict(s, signal={"type": "expression", "expr": "mom(bars=6)"})
    held = dict(ok, portfolio=dict(ok["portfolio"], hold_bars=6))
    load(dict(held, risk=[{"rule": "stop", "pct": 0.4}]))                     # path rules load; bt run routes them to the event engine
    with pytest.raises(InvalidSpec, match="hold_bars 1"):                     # a stop that could never act is refused, not ignored
        load(dict(ok, risk=[{"rule": "stop", "pct": 0.4}]))
    with pytest.raises(InvalidSpec, match="neutralize"):
        load(dict(ok, signal=dict(ok["signal"], post=[{"op": "neutralize"}])))
    with pytest.raises(InvalidSpec, match="only weight"):
        load(dict(ok, portfolio=dict(ok["portfolio"], weight="signal")))
    with pytest.raises(InvalidSpec, match="fraction"):
        load(dict(ok, risk=[{"rule": "kill_switch", "drawdown_pct": 20}]))


def test_portable64_truncation(gx):
    _, pn, cx = gx
    full = matrix(cx, portable64())
    for t in (150, len(pn.times) - 1):
        tr = pn.truncated(t); c2 = Context(tr, universe_mask({"universe": MG.UNI}, tr), "hl:perp:BTC")
        part = matrix(c2, portable64())
        for n in full:
            np.testing.assert_array_equal(part[n][t], full[n][t], err_msg=f"{n} at {t}")


def test_basket_members_rise_guard_and_hedge():
    close = np.array([[10, 10, 50.0], [10, 15, 50], [10, 15, 50], [10, 15, 50]]); mem = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 0]], bool)
    W = PF.basket(mem, close, side="short", gross=0.5, exclude_after_rise={"pct": 0.4, "bars": 1}, hedge={"instrument": "factor"}, factor_index=2)
    assert np.allclose(W[0], [-0.25, -0.25, 0.5])
    assert np.allclose(W[1], [-0.5, 0, 0.5]) and np.allclose(W[2], [-0.5, 0, 0.5])        # +50% in one bar: dropped for good
    assert np.allclose(W[3], 0)                                                             # no members: no hedge either


def test_pair_legs():
    act = np.array([[True, False, False, False], [True, False, True, False]])
    W = PF.pair(act, {"hl:perp:A": "bn:spot:A", "hl:perp:B": "bn:spot:B"}, ["hl:perp:A", "bn:spot:A", "hl:perp:B", "bn:spot:B"], -1, 1, 1.0, 2)
    assert np.allclose(W, [[-0.5, 0.5, 0, 0], [-0.5, 0.5, -0.5, 0.5]])


def test_pair_size_without_a_list_counts_assets_active_so_far():
    act = np.array([[True, False, False, False], [True, False, True, False]])     # B becomes active only at bar 1
    W = PF.pair(act, {"hl:perp:A": "bn:spot:A", "hl:perp:B": "bn:spot:B"}, ["hl:perp:A", "bn:spot:A", "hl:perp:B", "bn:spot:B"], -1, 1, 1.0, None)
    assert np.allclose(W[0], [-1.0, 1.0, 0, 0])                    # bar 0 does not know B will join


def test_portfolio_edge_cases():
    sc = np.array([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0]])
    long_only = PF.top_bottom(sc, n_long=2, n_short=0, gross=1.0, min_names=2)
    assert np.isclose(long_only.sum(), 1.0) and (long_only >= 0).all()           # a one-sided book holds the whole gross
    T, N = 1, 7; score = np.arange(N, dtype=float)[None, :]; bucket = np.zeros((T, N)); sigma = np.full((T, N), 0.02)
    W = PF.bucket_neutral(score, bucket, sigma, {}, share_per_side=0.5, neutral_to=(), min_names=4, min_per_bucket=4, min_held=2)
    assert (np.sign(W[0]) != 0).sum() == 6 and np.isclose(np.abs(W).sum(), 1.0)  # 3 + 3 names, the middle one in neither leg
    sigma[0, 6] = np.nan
    assert np.isfinite(PF.bucket_neutral(score, bucket, sigma, {}, share_per_side=0.5, neutral_to=("dollar",), min_names=4, min_per_bucket=4, min_held=2)).all()
    mem = np.ones((3, 2), bool); close = np.full((3, 2), 100.0)
    assert PF.basket(mem, close, exclude_after_rise={"pct": 0.5, "bars": 10}).shape == (3, 2)        # panel shorter than the look-back
    adv = np.array([[3.0, 2.0, 1.0]] * 2); uni = np.ones((2, 3), bool)
    Wh = PF.basket(np.array([[True, False, False]] * 2), np.full((2, 3), 1.0), hedge={"instrument": "majors", "ratio": 1.0}, adv=adv, universe=uni)
    assert np.isclose(Wh[0, 1:].sum() + Wh[0, 0] - (-0.5), 0.5)      # 3 majors (fewer than 10) carry the whole hedge


def test_conditions_and_expression_limits(gx):
    st, pn, cx = gx
    assert not E.truth(np.array([np.nan, 0.0, 2.0]))[0] and E.truth(np.array([np.nan, 0.0, 2.0])).tolist() == [False, False, True]
    v = E.evaluate(E.parse("not(where(sigma > 0, field('volume') * 0 + 0 / 0, 1))", cx.bpd), cx)
    assert not np.asarray(v).any()                                  # not(NaN) is false, never true
    f = E.evaluate(E.parse("factor_ret + sigma * 0", cx.bpd), cx)
    assert f.shape == pn.shape                                      # per-bar features broadcast across instruments
    z = E.evaluate(E.parse("demean(where(rank(sigma) >= 0.5, 1 / 0, sigma))", cx.bpd), cx)      # the top-ranked member is infinite
    t = int(np.argmax(np.isfinite(cx.get("sigma")).sum(1) * cx.universe.sum(1) > 0) + 100)
    n = int((cx.universe[t] & np.isfinite(cx.get("sigma")[t])).sum())
    assert n >= 3 and np.isfinite(z[t]).sum() == n - 1             # the other members keep their values
    for bad in ("mean(sigma, 6, 0)", "mean(sigma, 6, 7)", "mean(sigma, 6, 2.5)", "funding_ann(bars=0)"):
        with pytest.raises(E.ExprError):
            E.parse(bad, cx.bpd)
    with pytest.raises(InvalidSpec, match="every_bars"):
        load(dict(json.loads(json.dumps(MG.strategies("x")["top"][0])), schedule={"every_bars": 6}))


def test_listing_age_is_nan_before_listing(gx):
    st, pn, cx = gx
    a = cx.get("listing_age_days"); ft = pn.meta["first_time"]
    for j in np.flatnonzero(ft >= 0)[:3]:
        assert np.isnan(a[pn.times < ft[j], j]).all() and (a[pn.times >= ft[j], j] >= 0).all()
    raw = pn.fields["taker_buy_volume_raw"]; tbi = cx.get("tbi", bars=6, flow="own")
    none = ~np.maximum.accumulate(np.isfinite(raw), axis=0)       # taker-buy volume not reported (yet): tbi unknown, not -1
    assert none.any() and np.isnan(tbi[none]).all()


def test_universe_age_and_24h_volume(gx):
    _, pn, _ = gx
    ft = pn.meta["first_time"].copy(); ft[1] = pn.times[10]                                 # pretend instrument 1 listed at bar 10
    q = P.Panel(pn.times, pn.instruments, pn.bar, pn.fields, pn.snapshot_id, pn.spec_hash, dict(pn.meta, first_time=ft))
    m = U.eligible(q, {"min_age_days": 1, "max_age_days": 2})
    assert not m[:, 0].any() and m[16:22, 1].all() and not m[22:, 1].any() and not m[:16, 1].any()
    v = U.eligible(pn, {"min_dollar_volume_24h": 1e12})
    assert not v.any()


def test_model_bundle_roundtrip(gx, tmp_path):
    lgb = pytest.importorskip("lightgbm")
    from bt import models
    st, pn, cx = gx
    cols = [("mom_1d", "mom", {"bars": 6}), ("volr", "volr", {}), ("xr_mom_1d", "xr", {"name": "mom", "bars": 6})]
    F = [cx.get(f, **p) for _, f, p in cols]; ti, ii = np.nonzero(cx.universe)
    X = np.column_stack([a[ti, ii] for a in F]); y = np.nan_to_num(np.roll(cx.get("lret"), -6, axis=0)[ti, ii])
    paths = []
    for seed in (0, 1):
        b = lgb.train({"objective": "regression", "num_leaves": 4, "verbose": -1, "seed": seed, "deterministic": True, "num_threads": 1}, lgb.Dataset(X, y), 5)
        p = tmp_path / f"m{seed}.txt"; b.save_model(str(p)); paths.append(str(p))
    mid = models.put(st, paths, {"columns": [list(c) for c in cols]})
    pred = models.predict(st, mid, cx)
    ref = np.mean([lgb.Booster(model_file=p).predict(np.where(np.isfinite(X), X, np.nan), num_threads=1) for p in paths], axis=0)
    np.testing.assert_array_equal(pred[ti, ii], ref)
    assert np.isnan(pred[~cx.universe]).all()
    with open(os.path.join(st.root, "models", mid, "booster0.txt"), "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="changed"):
        models.load(st, mid)


def test_label_net_of_funding_and_the_funding_penalty():
    import numpy as np
    from bt import labels as LB
    from bt.strategy import build as B
    class P:
        def __init__(s, f): s.fields = {"funding": f}; s.f = f
        def __getitem__(s, k): return s.f
    class Cx:
        bpd = 6
        def __init__(s, f, sig): s.panel = P(f); s._sig = sig
        def get(s, k, **p): return s._sig
    f = np.zeros((40, 2)); f[:, 1] = 0.001                                    # coin 1: longs pay 10 bps a bar
    cx = Cx(f, np.full((40, 2), 0.01))
    x = B._post_steps(np.zeros((40, 2)), [{"op": "minus_funding", "bars": 18, "lookback_days": 3}], cx)
    assert np.isnan(x[:17]).all() and abs(x[30, 1] - (-0.001 * 18 / (0.01 * np.sqrt(18)))) < 1e-12 and x[30, 0] == 0
    import inspect
    assert "net_of_funding" in inspect.signature(LB.resid2_fwd).parameters


def test_training_only_on_coins_listed_before_each_refit():
    import numpy as np
    from bt import train as TR
    H = 4 * 3600 * 10**9; t = np.repeat(np.arange(200), 2).astype(np.int64) * H
    ins = np.array(["binance:perp:AAAUSDT", "binance:perp:BBBUSDT"] * 200)
    rng = np.random.default_rng(0); X = rng.normal(size=(400, 3)).astype(np.float32); y = rng.normal(size=400).astype(np.float32)
    train = {"X": X, "y": y, "t": t, "ins": ins}; test = {"X": X[300:], "t": t[300:]}
    blk = [(150 * H, 175 * H), (175 * H, 200 * H)]
    model = {"type": "ridge", "params": {}}
    _, a = TR.walk_forward(None, model, train, test, blk, H, None, H, seeds=(0,), min_train_rows=10, save_fits=False)
    _, b = TR.walk_forward(None, model, train, test, blk, H, None, H, seeds=(0,), min_train_rows=10, save_fits=False, listed={"AAA": 0, "BBB": 160 * H})
    assert b[0]["train_rows"] == a[0]["train_rows"] // 2 and b[1]["train_rows"] == a[1]["train_rows"]   # BBB counts only from the fit after its listing, with all its history
