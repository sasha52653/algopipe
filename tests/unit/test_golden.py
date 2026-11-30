"""Golden, determinism, lookahead (poison) and truncation tests on the fixed 12-instrument, 90-day dataset."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt.data import snapshot as snap, panel as P, scores as SC
from bt.features import Context
from bt.strategy.build import universe_mask
from bt import api


@pytest.fixture(scope="module")
def gstore(tmp_path_factory):
    root = tmp_path_factory.mktemp("g") / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("scores"))
    return Store(str(root))


def frames(r):
    return {k: getattr(r["ledger"], k) for k in ("bars", "positions", "fills", "by_instrument")}


def same(a: pd.DataFrame, b: pd.DataFrame):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)


def test_golden_ledgers(gstore):
    _, res = MG.run_all(gstore)
    for k, r in res.items():
        for name, df in frames(r).items():
            same(df, pd.read_parquet(os.path.join(G, "expected", k, f"{name}.parquet")))
        assert r["metrics"] == json.load(open(os.path.join(G, "expected", k, "metrics.json")))


def test_determinism_rerun_and_shuffled_load(gstore, tmp_path):
    _, a = MG.run_all(gstore)
    _, b = MG.run_all(gstore)
    src = snap.load(gstore, "golden")
    rows = gstore.read(snap.select(src, "hyperliquid_api", "bars", "4h")); fund = gstore.read(snap.select(src, "hyperliquid_api", "funding", None))
    st = Store(str(tmp_path / "shuffled")); rng = np.random.default_rng(7)
    rows = rows.iloc[rng.permutation(len(rows))]; fund = fund.iloc[rng.permutation(len(fund))]
    h = len(rows) // 2
    st.write("hyperliquid_api", "bars", "4h", rows.iloc[h:]); st.write("hyperliquid_api", "bars", "4h", rows.iloc[:h])   # two batches, reversed
    st.write("hyperliquid_api", "funding", None, fund)
    snap.create(st, "golden")
    _, c = MG.run_all(st)
    for k in a:
        for name in ("bars", "positions", "fills", "by_instrument"):
            same(frames(a[k])[name], frames(b[k])[name]); same(frames(a[k])[name], frames(c[k])[name])


def _poison(pn, cut, rng):
    f = {}
    for k, v in pn.fields.items():
        v = v.copy()
        if k in ("close", "open", "high", "low"):
            v[cut + 1:] = v[cut] * np.exp(rng.normal(0, 0.3, v[cut + 1:].shape))
        elif k == "funding":
            v[cut + 1:] = rng.normal(0, 0.01, v[cut + 1:].shape)
        elif k in ("volume", "trades", "quote_volume", "taker_buy_volume"):
            v[cut + 1:] = rng.uniform(0, 1e9, v[cut + 1:].shape)
        f[k] = v
    return P.Panel(pn.times, pn.instruments, pn.bar, f, pn.snapshot_id, pn.spec_hash)


@pytest.mark.parametrize("cut_day", [20, 45, 70])
def test_poison_after_cut_changes_nothing_before(gstore, cut_day):
    rng = np.random.default_rng(cut_day)
    pn = P.build(gstore, MG.DATA); cut = cut_day * 6
    sid = SC.put(gstore, MG.reversal_scores(gstore))
    sc = SC.get(gstore, sid); late = sc["time"] > pn.times[cut]
    sc.loc[late, "score"] = rng.normal(size=late.sum())
    sid_p = SC.put(gstore, sc)
    pp = _poison(pn, cut, rng)
    for k, (s, e) in MG.strategies(sid).items():
        a = api.run(s, MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, runs=None, panel=pn)
        b = api.run(dict(s, signal=dict(s["signal"], scores_id=sid_p)), MG.DATA, MG.EXEC[e], gstore, "2026-03-17 00:00", None, runs=None, panel=pp)
        t = pn.times[cut]
        for name in ("bars", "positions", "fills"):
            x, y = frames(a)[name], frames(b)[name]
            same(x[x["time"] <= t], y[y["time"] <= t])
        assert not frames(a)["fills"].equals(frames(b)["fills"])                 # the poison did change later decisions


def test_features_equal_on_truncated_panel(gstore):
    pn = P.build(gstore, MG.DATA)
    full = Context(pn, universe_mask({"universe": MG.UNI}, pn), "hl:perp:BTC")
    for t in (100, 300, len(pn.times) - 1):
        tr = pn.truncated(t)
        cx = Context(tr, universe_mask({"universe": MG.UNI}, tr), "hl:perp:BTC")
        assert np.array_equal(cx.universe[t], full.universe[t])
        for name, params in (("ret", {}), ("sigma", {}), ("vol_bucket", {"n": 3}), ("beta_factor", {}), ("beta_btc2", {}), ("beta_alt2", {}), ("alt_ret", {})):
            np.testing.assert_array_equal(cx.get(name, **params)[t], full.get(name, **params)[t], err_msg=f"{name} at {t}")
