"""Bars built from 1-minute data."""
import numpy as np, pandas as pd
from bt.data import derive as DV
from bt.data.store import Store

M = 60 * 10**9


def minutes(n=180, ins=("binance:perp:AUSDT", "binance:perp:BUSDT"), t0=pd.Timestamp("2024-01-01", tz="UTC").value, drop=()):
    rng = np.random.default_rng(0); rows = []
    for i in ins:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
        for k in range(n):
            if (i, k) in drop:
                continue
            rows.append({"time": t0 + (k + 1) * M, "instrument": i, "open": c[k - 1] if k else 100.0, "high": c[k] * 1.001, "low": c[k] * 0.999,
                         "close": c[k], "volume": 1.0 + k, "quote_volume": 100.0 + k, "taker_buy_volume": 0.5, "trades": 3.0})
    return pd.DataFrame(rows)


def test_hour_bars_are_the_minutes_closing_in_the_hour():
    m = minutes(); h = DV.aggregate(m, "1h")
    a = h[h["instrument"] == "binance:perp:AUSDT"].reset_index(drop=True)
    t0 = pd.Timestamp("2024-01-01", tz="UTC").value
    assert a["time"].tolist() == [t0 + 3600 * 10**9 * k for k in (1, 2, 3)]
    w = m[(m["instrument"] == "binance:perp:AUSDT") & (m["time"] <= t0 + 3600 * 10**9)]
    r = a.iloc[0]
    assert r["open"] == w["open"].iloc[0] and r["close"] == w["close"].iloc[-1] and r["high"] == w["high"].max() and r["low"] == w["low"].min()
    assert r["volume"] == w["volume"].sum() and r["trades"] == 180.0


def test_missing_minutes_are_missing_in_the_bar_and_an_empty_bar_is_not_written(tmp_path):
    drop = {("binance:perp:AUSDT", k) for k in range(60, 120)} | {("binance:perp:AUSDT", 179)}
    h = DV.aggregate(minutes(drop=drop), "1h"); a = h[h["instrument"] == "binance:perp:AUSDT"]
    assert len(a) == 2 and a["trades"].tolist() == [180.0, 177.0]
    st = Store(str(tmp_path / "s")); st.write(DV.FROM, "bars", "1m", minutes().assign(avail_time=lambda d: d["time"]))
    out = DV.derive(st, ("15m", "1h"))
    assert out["1h"]["added"] == 6 and out["15m"]["added"] == 24
    assert DV.derive(st, ("1h",))["1h"] == {"added": 0, "conflicts": 0}
