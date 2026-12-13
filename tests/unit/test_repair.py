import json, os
import numpy as np, pandas as pd, pytest
from bt.data.store import Store
from bt.data import snapshot as snap, panel as P, repair as RP

H4 = 4 * 3600 * 10**9; M1 = 60 * 10**9; DAY = 86400 * 10**9
T0 = 1704067200 * 10**9                                           # 2024-01-01


def bars(ins, times, px):
    px = np.asarray(px, float)
    return pd.DataFrame({"time": np.asarray(times, np.int64), "instrument": ins, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px,
                         "volume": 10.0, "quote_volume": 10.0 * px, "taker_buy_volume": 5.0, "trades": 3.0})


def minutes_of(day_start, px_of_minute, hi=1.01, lo=0.99):
    t = day_start + M1 * np.arange(1, 1441)
    p = np.array([px_of_minute(int(x)) for x in t], float)
    return pd.DataFrame({"time": t, "open": p, "high": p * hi, "low": p * lo, "close": p, "volume": 1.0, "quote_volume": p, "trades": 1.0, "taker_buy_volume": 0.5})


@pytest.fixture
def relisted(tmp_path):
    """OLD trades 20 days at 100, is delisted for 40 days, comes back at 5 (another token); FLAT trades throughout."""
    st = Store(str(tmp_path / "store"))
    a = T0 + H4 * np.arange(1, 121); b = a[-1] + 40 * DAY + H4 * np.arange(1, 121)
    st.write(RP.ARCHIVE, "bars", "4h", pd.concat([bars("binance:perp:OLDUSDT", np.r_[a, b], np.r_[np.full(120, 100.0), np.full(120, 5.0)]),
                                                bars("binance:perp:FLATUSDT", T0 + H4 * np.arange(1, 481), np.full(480, 1.0))]))
    fund_t = np.r_[a[::2], b[::2]]
    st.write(RP.ARCHIVE, "funding", None, pd.DataFrame({"time": fund_t, "instrument": "binance:perp:OLDUSDT", "rate": 1e-4}))
    return st, a, b


def test_apply_relistings_with_two_boundaries():
    rel = pd.DataFrame({"instrument": ["x", "x"], "until": [100, 200], "old_id": ["x@1", "x@2"]})
    df = pd.DataFrame({"time": [50, 100, 150, 199, 200, 300], "instrument": ["x"] * 5 + ["y"]})
    assert P.apply_relistings(df, rel)["instrument"].tolist() == ["x@1", "x@2", "x@2", "x@2", "x", "y"]


def test_find_and_apply_relistings_in_panels(relisted):
    st, a, b = relisted
    traded = lambda sym, day: False                                # no trading in the gap: a real delisting
    rows = RP.find_relistings(st, {"binance:perp:OLDUSDT": int(b[0])}, traded=traded)
    assert len(rows) == 1 and rows[0]["until"] == RP.iso(b[0] - H4) and rows[0]["old_id"] == "binance:perp:OLDUSDT@20240101"
    assert json.loads(rows[0]["evidence"])["exchange_first_bar"] == RP.iso(b[0])
    assert RP.find_relistings(st, traded=lambda s, d: True) == []                      # trading during the gap: an archive hole
    RP.write_relistings(st, rows); RP.write_relistings(st, rows)                       # declared once
    assert len(RP.load_relistings(st)) == 1
    snap.create(st, "s1")
    p = P.build(st, {"schema": "data/1", "snapshot": "s1", "venue": "binance", "bar": "4h", "tables": ["bars", "funding"],
                     "from": str(pd.Timestamp(int(a[0]), tz="UTC")), "to": str(pd.Timestamp(int(b[-1]), tz="UTC"))})
    c = p["close"]; j_old, j_new = p.instruments.index("binance:perp:OLDUSDT@20240101"), p.instruments.index("binance:perp:OLDUSDT")
    r = c[1:] / c[:-1] - 1
    assert np.nanmax(np.abs(r[:, [j_old, j_new]])) < 1e-12              # no false return where trading resumed
    assert np.isnan(c[p.times > a[-1] + 86400 * 10**9, j_old]).all() and np.isnan(c[p.times < b[0], j_new]).all()   # the old id's close is carried a day, then gone
    assert p.meta["first_time"][j_new] == b[0]                          # listing age counts from the relisting
    f = p["funding"]
    assert np.nansum(f[:, j_old]) > 0 and np.nansum(f[:, j_new]) > 0 and np.isnan(f[p.times < b[0], j_new]).all()
    one = P.build(st, {"schema": "data/1", "snapshot": "s1", "venue": "binance", "bar": "4h", "tables": ["bars"], "instruments": ["binance:perp:OLDUSDT@20240101"],
                       "from": str(pd.Timestamp(int(a[0]), tz="UTC")), "to": str(pd.Timestamp(int(b[-1]), tz="UTC"))})
    assert one.instruments == ("binance:perp:OLDUSDT@20240101",)        # an earlier listing can be asked for by its id


def test_repair_bars_from_minutes_and_source_priority(relisted):
    st, a, b = relisted
    flat = "binance:perp:FLATUSDT"; t_bad, t_ok = int(T0 + 6 * H4), int(T0 + 12 * H4)
    gone = int(T0 + 30 * H4)
    p = os.path.join(st.root, "raw", RP.ARCHIVE, "bars", "4h", "2024-01.parquet")
    d = pd.read_parquet(p); d = d[~((d["instrument"] == flat) & (d["time"] == gone))]
    d.loc[(d["instrument"] == flat) & (d["time"] == t_bad), "close"] = 1.7                 # a wrong close, a missing bar
    d.to_parquet(p, index=False)
    assert RP.find_gaps(st, instruments=[flat]) == [(flat, gone)]
    def minutes(sym, day):
        if day == "2024-01-03":
            return None, "none"                                     # no minute data anywhere for that day
        return minutes_of(pd.Timestamp(day, tz="UTC").value, lambda t: 100.0 if sym == "OLDUSDT" else 1.0), "archive_1m"
    out = RP.repair_bars(st, [(flat, t_bad), (flat, t_ok), (flat, gone), (flat, int(T0 + 14 * H4)), ("binance:perp:OLDUSDT@20240101", t_ok)], minutes, reason="test")
    assert (out["corrected"], out["filled"], out["confirmed"], out["unresolved"]) == (1, 1, 2, 1)      # bars that agree with their minutes stay
    snap.create(st, "s2")
    pn = P.build(st, {"schema": "data/1", "snapshot": "s2", "venue": "binance", "bar": "4h", "tables": ["bars"], "instruments": [flat],
                      "from": str(pd.Timestamp(T0, tz="UTC")), "to": str(pd.Timestamp(T0 + 40 * H4, tz="UTC"))})
    k = lambda t: int(np.flatnonzero(pn.times == t)[0])
    assert pn["close"][k(t_bad), 0] == 1.0 and pn["volume"][k(gone), 0] == 240.0           # the repair source wins; the hole is filled
    man = snap.load(st, "s2")
    assert "repairs.jsonl" in man["meta"] and any(f.startswith("raw/binance_repair/") for f in man["files"])
    lines = [json.loads(x) for x in open(snap.meta_path(st, man, "repairs.jsonl"))]
    assert {x["action"] for x in lines if x["op"] == "bar"} == {"corrected", "filled", "unresolved"}


def test_minute_bar_needs_every_minute():
    m = minutes_of(T0, lambda t: 2.0 + (t - T0) / DAY)
    b = RP.minute_bar(m, T0 + H4, H4)
    assert b["open"] == pytest.approx(2.0 + 1 / 1440) and b["close"] == pytest.approx(2.0 + 240 / 1440) and b["volume"] == 240.0
    assert RP.minute_bar(m.drop(index=5), T0 + H4, H4) is None
