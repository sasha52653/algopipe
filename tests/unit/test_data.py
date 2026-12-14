import json, os
import numpy as np, pandas as pd, pytest
from bt.util import BAR_NS, norm_epoch_ns, canonical_json, hash_obj, sha256_file
from bt.data.store import Store
from bt.data import snapshot as snap, panel as P, universe as U, quality as Q

H4 = BAR_NS["4h"]; T0 = pd.Timestamp("2025-01-01", tz="UTC").value


def bars(inst, n, start=0, price=100.0, vol=10.0, skip=()):
    t = T0 + H4 * (start + np.arange(1, n + 1)); keep = ~np.isin(np.arange(n), list(skip))
    c = price * (1 + 0.01 * np.arange(n))
    return pd.DataFrame({"time": t, "instrument": inst, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": vol, "quote_volume": vol * c,
                         "taker_buy_volume": vol / 2, "trades": 5.0})[keep]


def make_store(tmp_path, frames, funding=None):
    st = Store(str(tmp_path / "store"))
    st.write("hyperliquid_api", "bars", "4h", pd.concat(frames, ignore_index=True))
    if funding is not None:
        st.write("hyperliquid_api", "funding", None, funding)
    snap.create(st, "s1")
    return st


def spec(n, **kw):
    return {"schema": "data/1", "snapshot": "s1", "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"],
            "from": str(pd.Timestamp(T0 + H4, tz="UTC")), "to": str(pd.Timestamp(T0 + H4 * n, tz="UTC")), **kw}


def test_epoch_units():
    s = 1735689600
    assert (norm_epoch_ns(np.array([s, s * 1e3, s * 1e6, s * 1e9])) == s * 10**9).all()
    assert norm_epoch_ns(np.array([1756684800005.0]))[0] == 1756684800005 * 10**6          # exact, no float rounding


def test_canonical_json_ignores_formatting():
    assert hash_obj({"b": 1, "a": [1.0, 2]}) == hash_obj(json.loads('{ "a": [1.0, 2],\n "b": 1 }'))
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_store_is_deterministic_and_append_only(tmp_path):
    a, b = bars("hl:perp:AAA", 50), bars("hl:perp:BBB", 50, price=5.0)
    s1, s2 = Store(str(tmp_path / "x")), Store(str(tmp_path / "y"))
    s1.write("hyperliquid_api", "bars", "4h", pd.concat([a, b]))
    s2.write("hyperliquid_api", "bars", "4h", pd.concat([b.iloc[::-1], a.sample(frac=1, random_state=1)]))      # other order
    f = s1.files()[0]
    assert sha256_file(os.path.join(s1.root, f)) == sha256_file(os.path.join(s2.root, f))
    changed = a.copy(); changed["close"] *= 2                                                                     # same keys, other values
    r = s1.write("hyperliquid_api", "bars", "4h", changed)
    assert r["added"] == 0 and r["conflicts"] == len(a)
    assert sha256_file(os.path.join(s1.root, f)) == sha256_file(os.path.join(s2.root, f))                         # stored rows untouched
    r = s1.write("hyperliquid_api", "bars", "4h", bars("hl:perp:AAA", 60))
    assert r["added"] == 10 and r["conflicts"] == 0


def test_store_rejects_wrong_time_unit(tmp_path):
    d = bars("hl:perp:AAA", 5); d["time"] = d["time"] // 1000
    with pytest.raises(ValueError):
        Store(str(tmp_path / "s")).write("hyperliquid_api", "bars", "4h", d)


def test_snapshot_survives_new_rows_and_detects_tampering(tmp_path):
    st = make_store(tmp_path, [bars("hl:perp:AAA", 20)])
    before = P.build(st, spec(20))["close"].copy()
    st.write("hyperliquid_api", "bars", "4h", bars("hl:perp:AAA", 30))                 # the collector moves on
    assert st.read(st.files()).shape[0] == 30
    assert np.array_equal(P.build(st, spec(20))["close"], before, equal_nan=True)     # the snapshot still sees its own files
    man = snap.load(st, "s1"); rel = next(iter(man["files"]))
    fz = snap.frozen(st, man, rel); os.chmod(fz, 0o644)
    with open(fz, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        P.build(st, spec(20))


def test_panel_fill_policy_and_grid(tmp_path):
    st = make_store(tmp_path, [bars("hl:perp:AAA", 20, skip=(5, 6)), bars("hl:perp:BBB", 10, start=4)])
    p = P.build(st, spec(20))
    assert p.shape == (20, 2) and p.instruments == ("hl:perp:AAA", "hl:perp:BBB")
    a = p["close"][:, 0]
    assert a[5] == a[4] and a[6] == a[4] and p["volume"][5, 0] == 0 and p["high"][5, 0] == a[4]              # carried over the gap
    assert np.isnan(p["volume_raw"][5, 0])
    b = p["close"][:, 1]
    assert np.isnan(b[:4]).all() and np.isfinite(b[4:14]).all()
    assert (b[14:20] == b[13]).all() and (p["seen"][14:, 1] == 0).all()                                        # carried a day (6 bars) after its last bar
    assert p.truncated(7).shape == (8, 2)


def test_panel_fill_uses_past_bars_only(tmp_path):
    """A panel cut at any bar equals the longer panel on the shared bars: a gap that ends later and one that never ends
    look the same at the gap, and a close is carried for a day at most."""
    a = bars("hl:perp:AAA", 40, skip=(5, 6) + tuple(range(12, 22)))                                           # a short gap, then one of 10 bars
    st = make_store(tmp_path, [a, bars("hl:perp:BBB", 12)])
    full = P.build(st, spec(40))
    c = full["close"][:, 0]
    assert np.isfinite(c[12:18]).all() and np.isnan(c[18:22]).all() and np.isfinite(c[22])                    # stale after 6 bars, live again when it reports
    assert (full["seen"][12:22, 0] == 0).all() and full["live"][18, 0] == 0
    for k in (6, 13, 19, 25):
        cut = P.build(st, {**spec(40), "to": str(pd.Timestamp(int(full.times[k]), tz="UTC"))})
        for f in ("close", "high", "volume", "live", "seen"):
            assert np.array_equal(cut[f], full[f][:k + 1], equal_nan=True), (k, f)


def test_long_grids_keep_every_bar(tmp_path):
    t0, t1 = 1723622400 * 10**9, 1795608000 * 10**9                 # np.arange(t0, t1 + 1, step) returns 4999 here
    assert (t1 - t0) // H4 + 1 == 5000
    df = pd.DataFrame({"time": [t0, t1], "instrument": "hl:perp:AAA", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
                       "quote_volume": 1.0, "taker_buy_volume": 0.5, "trades": 1.0})
    st = Store(str(tmp_path / "store")); st.write("hyperliquid_api", "bars", "4h", df); snap.create(st, "s1")
    p = P.build(st, {"schema": "data/1", "snapshot": "s1", "venue": "hyperliquid", "bar": "4h", "tables": ["bars"],
                     "from": str(pd.Timestamp(t0, tz="UTC")), "to": str(pd.Timestamp(t1, tz="UTC"))})
    assert len(p.times) == 5000 and p.times[0] == t0 and p.times[-1] == t1 and (np.diff(p.times) == H4).all()


def test_epochs_scores_and_ids():
    ns = np.array([1795608000123456789], dtype=np.int64)
    assert norm_epoch_ns(ns)[0] == 1795608000123456789 and norm_epoch_ns(np.array([1795608000123]))[0] == 1795608000123 * 10**6
    from bt.util import to_ns
    with pytest.raises(ValueError):
        to_ns(None)
    from bt.data import scores as SC
    times = T0 + H4 * np.arange(1, 6)
    df = pd.DataFrame({"avail_time": [T0 - 10 * H4, T0 + H4 - 1, T0 + 3 * H4, T0 + 3 * H4 - 5], "instrument": ["a", "a", "a", "a"], "score": [9.0, 1.0, 3.0, 2.0]})
    w = SC.wide(df, times, ["a"])
    assert w[0, 0] == 1.0 and w[2, 0] == 3.0 and np.isnan(w[1, 0])      # a score from long before the panel is dropped; the latest wins a bar
    from bt.registry import safe_id
    for bad in ("../x", "a/b", "", ".."):
        with pytest.raises(ValueError):
            safe_id(bad)
    with pytest.raises(ValueError):
        snap.load(Store("/tmp"), "../../etc/passwd")


def test_funding_window(tmp_path):
    f = pd.DataFrame({"time": T0 + H4 + np.array([0, 1, 2, 3, 4, 5]) * 3600 * 10**9, "instrument": "hl:perp:AAA", "rate": [1e-4] * 6})
    st = make_store(tmp_path, [bars("hl:perp:AAA", 6)], f)
    fd = P.build(st, spec(6))["funding"][:, 0]
    # payment at exactly T1 belongs to bar 1; the next four (T1+1h..T1+4h) to bar 2; T1+5h to bar 3; the bars after it
    # (within a day of that payment) pay nothing, whether or not later data exists (decided from earlier payments only)
    assert np.allclose(fd[:4], [1e-4, 4e-4, 1e-4, 0.0]) and (fd[3:] == 0).all()


def test_universe(tmp_path):
    n = 6 * 40
    st = make_store(tmp_path, [bars("hl:perp:BIG", n, vol=1e5), bars("hl:perp:SMALL", n, vol=1.0), bars("hl:perp:NEW", 6 * 10, start=n - 60, vol=1e5), bars("hl:perp:BTC", n, vol=1e6)])
    p = P.build(st, spec(n))
    el = U.eligible(p, {"min_adv_usd": 1e6, "min_history_days": 30, "min_active_share": 0.95, "exclude": ["hl:perp:BTC"]})
    i = {k: j for j, k in enumerate(p.instruments)}
    assert el[-1, i["hl:perp:BIG"]] and not el[-1, i["hl:perp:SMALL"]] and not el[-1, i["hl:perp:NEW"]] and not el[:, i["hl:perp:BTC"]].any()
    assert not el[: 30 * 6 - 1, i["hl:perp:BIG"]].any()                                                         # needs 30 days of history first
    top = U.eligible(p, {"min_adv_usd": 0, "top_n_by_adv": 1})
    assert top[-1].sum() == 1 and top[-1, i["hl:perp:BTC"]]


def test_universe_uses_no_future_data(tmp_path):
    n = 6 * 40
    st = make_store(tmp_path, [bars("hl:perp:BIG", n, vol=1e5), bars("hl:perp:MID", n, vol=3e3)])
    p = P.build(st, spec(n)); s = {"min_adv_usd": 1e6, "min_history_days": 30, "min_active_share": 0.95}
    full = U.eligible(p, s)
    for t in (190, 200, 239):
        assert (U.eligible(p.truncated(t), s)[t] == full[t]).all()


def test_quality_flags_known_defects():
    g = bars("x:perp:GAP", 100, skip=range(40, 45)); stale = bars("x:perp:STALE", 100); stale.loc[stale.index[50:], "volume"] = 0.0
    f = Q.check_bars(pd.concat([g, stale, bars("x:perp:OK", 100)]), "4h")
    kinds = {(x["check"], x["instrument"]) for x in f}
    assert ("gaps", "x:perp:GAP") in kinds and ("stale_tail", "x:perp:STALE") in kinds and not any(i == "x:perp:OK" for _, i in kinds)
    micro = bars("x:perp:US", 10); micro["time"] = micro["time"] // 1000
    assert any(x["check"] == "timestamp_range" for x in Q.check_bars(micro, "4h"))
    b = bars("x:perp:HALF", 200); fu = pd.DataFrame({"time": b["time"].to_numpy()[100:], "instrument": "x:perp:HALF", "rate": 1e-5})
    assert any(x["check"] == "funding_coverage" for x in Q.check_coverage(b, fu))
    gap = pd.DataFrame({"time": T0 + 3600 * 10**9 * np.r_[np.arange(50), np.arange(300, 350)], "instrument": "x:perp:F", "rate": 1e-5})
    assert any(x["check"] == "funding_gaps" for x in Q.check_funding(gap))
    bad = bars("x:perp:OHLC", 30); bad.loc[bad.index[10], "high"] = bad["close"].iloc[10] * 0.9          # close above the high
    shuffled = pd.concat([bars("x:perp:OK2", 30).sample(frac=1, random_state=1), bad.sample(frac=1, random_state=2)])   # rows out of time order
    f = Q.check_bars(shuffled, "4h"); kinds = {(x["check"], x["instrument"]) for x in f}
    assert ("ohlc_order", "x:perp:OHLC") in kinds and not any(i == "x:perp:OK2" for _, i in kinds)


def test_cli_check(tmp_path):
    from bt.cli import main
    ok = tmp_path / "ok.json"; ok.write_text(json.dumps(spec(10)))
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps(dict(spec(10), bar="7h", surprise=1)))
    assert main(["check", str(ok)]) == 0 and main(["check", str(bad)]) == 2


def test_minute_bars_use_daily_files(tmp_path):
    st = Store(str(tmp_path)); t0 = pd.Timestamp("2026-01-31 23:58").value
    df = pd.DataFrame({"time": [t0 + k * 60 * 10**9 for k in range(4)], "instrument": "hl:perp:A", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    st.write("s", "bars", "1m", df); st.write("s", "bars", "4h", df.assign(time=df["time"] // (14400 * 10**9) * 14400 * 10**9).drop_duplicates("time"))
    assert st.files(bar="1m") == ["raw/s/bars/1m/2026-01-31.parquet", "raw/s/bars/1m/2026-02-01.parquet"]
    assert st.files(bar="4h") == ["raw/s/bars/4h/2026-01.parquet", "raw/s/bars/4h/2026-02.parquet"]
    assert st.last_times("s", "bars", "1m") == {"hl:perp:A": t0 + 3 * 60 * 10**9}


def test_collector_survives_failing_instruments(tmp_path):
    from bt.data.adapters import hyperliquid_api as hl
    st = Store(str(tmp_path)); t0 = pd.Timestamp("2026-01-01 04:00").value
    def fetch(i):
        if i["coin"] == "BAD":
            raise RuntimeError("boom")
        return pd.DataFrame({"time": [t0], "instrument": i["instrument"], "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    items = [{"coin": c, "instrument": f"hl:perp:{c}"} for c in ("A", "BAD", "B")]
    r = hl._collect(items, fetch, lambda d: st.write("s", "bars", "4h", d), "bars", 0.0, lambda m: None)
    assert r["added"] == 2 and r["failed"] == 1
    with pytest.raises(RuntimeError):
        hl._collect(items[1:2], fetch, lambda d: st.write("s", "bars", "4h", d), "bars", 0.0, lambda m: None)


def test_an_untraded_price_is_not_in_the_universe():
    """Flat zero-volume bars (kept by the stores after a delisting) leave the universe once a whole day has no volume."""
    from bt.data.panel import Panel
    from bt.data import universe as U
    T = 30; t = np.arange(1, T + 1) * 4 * 3600 * 10**9
    close = np.full((T, 2), 10.0); vol = np.ones((T, 2)); vol[12:, 1] = 0.0               # the second coin stops trading at bar 12
    p = Panel(t, ("a", "b"), "4h", {"close": close, "volume": vol})
    u = U.eligible(p, {})
    assert u[:, 0].all() and u[:17, 1].all() and not u[18:, 1].any()                      # six zero bars (a day) and it is out


def test_interval_rows_count_when_known_and_not_before_the_grid():
    """Audit finding 7: an interval row published after its interval's end lands in the bar where it became known; rows
    from before the first bar's interval do not pile into the first bar."""
    H = 3600 * 10**9; times = np.arange(10, 15) * 4 * H; bar = 4 * H
    df = pd.DataFrame({"time": [9 * 4 * H - H, 10 * 4 * H, 11 * 4 * H, 12 * 4 * H], "avail_time": [9 * 4 * H - H, 10 * 4 * H, 11 * 4 * H + 60 * 10**9, 12 * 4 * H],
                       "instrument": ["a"] * 4, "v": [100.0, 1.0, 2.0, 4.0]})
    g = P.sum_on_grid(df, times, ["a"], ["v"], "x", bar)["x.v"][:, 0]
    assert g[0] == 1.0 and g[1] == 0.0 and g[2] == 6.0                          # 100 (too early) is out; the late row is in the next bar
    g0 = P.sum_on_grid(df.drop(columns="avail_time"), times, ["a"], ["v"], "x", bar)["x.v"][:, 0]
    assert list(g0[:3]) == [1.0, 2.0, 4.0]
