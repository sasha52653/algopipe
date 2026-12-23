"""Market inputs of the combined model (combined_protocol.json), one code path for backtest and live. All times in ns; bars stamped at their end."""
import numpy as np, pandas as pd
H4 = 4 * 3600 * 10**9; DAY = 6 * H4; MIN = 60 * 10**9
DERIV = ["fund_1d", "fund_3d", "fund_7d", "dfund", "prem", "prem_1d", "prem_7d", "dprem", "oi_adv", "oi_4h", "oi_1d", "oi_3d", "oi_7d", "ls", "ls_1d"]
POST = ["since", "whole", "wait", "cont", "abs_since", "jump", "abs_jump", "vol8", "imb8", "logvol0"]


def bars(P):
    """P: frames (time x asset) close, high, low, volume, quote_volume, taker_buy_volume, trades on a full 4h grid, at least 200 rows before the first use -> {name: frame or series}."""
    C, H, L, V, QV, TB, NT = (P[k] for k in ("close", "high", "low", "volume", "quote_volume", "taker_buy_volume", "trades")); F = {}; lr = np.log(C).diff(); sig = lr.rolling(180, min_periods=36).std(); adv = QV.rolling(42, min_periods=42).mean() * 6; el = (adv >= 1e6) & C.notna(); bs = sig["BTC"]
    for k in (1, 3, 6, 18, 42, 84):
        m = C / C.shift(k) - 1; mk = m.where(el).clip(-.9, 3).mean(axis=1); F[f"mom_{k}"] = (m / (sig * k ** .5)).clip(-6, 6); rel = m.sub(mk, axis=0); F[f"res_{k}"] = (rel / (sig * k ** .5)).clip(-6, 6)
        if k in (6, 42): F[f"rk_{k}"] = rel.where(el).rank(axis=1, pct=True) - .5
        if k in (1, 6, 42): F[f"alt_{k}"] = mk / (bs * k ** .5); F[f"btc_{k}"] = m["BTC"] / (bs * k ** .5)
        if k == 6: F["disp"] = np.log(rel.where(el).clip(-.9, 3).std(axis=1))
    F["volr"] = lr.rolling(6, min_periods=4).std() / sig; F["btc_volr"] = F["volr"]["BTC"]; F["range"] = ((H - L) / C).rolling(6, min_periods=4).mean() / sig; q180 = QV.rolling(180, min_periods=42).mean(); F["vs_1"] = np.log(QV / q180 + 1e-3); F["vs_6"] = np.log(QV.rolling(6, min_periods=4).mean() / q180 + 1e-3)
    for k in (6, 42): lo, hi = L.rolling(k, min_periods=k // 2).min(), H.rolling(k, min_periods=k // 2).max(); F[f"cloc_{k}"] = (C - lo) / (hi - lo).where(hi > lo) - .5
    mr = lr.where(el).clip(-.9, 1.1).mean(axis=1); ro = lambda x: x.rolling(180, min_periods=36).mean(); x_ = lr; F["beta"] = (ro(x_.mul(mr, axis=0)) - ro(x_).mul(ro(mr), axis=0)).div(ro(mr ** 2) - ro(mr) ** 2, axis=0).clip(-3, 5); F["logadv"] = np.log(adv.where(adv > 0)); F["logsig"] = np.log(sig)
    for k in (1, 6, 18, 42): F[f"tbi_{k}"] = 2 * TB.rolling(k, min_periods=max(k // 2, 1)).sum() / V.rolling(k, min_periods=max(k // 2, 1)).sum().where(lambda z: z > 0) - 1
    F["tbi_chg"] = F["tbi_1"] - F["tbi_42"]; F["rk_tbi"] = F["tbi_6"].where(el).rank(axis=1, pct=True) - .5; F["rk_vs"] = F["vs_6"].where(el).rank(axis=1, pct=True) - .5; F["cnt"] = np.log(NT.rolling(6, min_periods=4).mean() / NT.rolling(180, min_periods=42).mean() + 1e-3); z = QV / NT.where(NT > 0); F["tsize"] = np.log(z.rolling(6, min_periods=4).mean() / z.rolling(180, min_periods=42).mean()); return F, sig, adv, el


def pick(F, ti, ci):
    """Row values at (time index, asset index)."""
    return pd.DataFrame({k: (v.to_numpy(float)[ti, ci] if isinstance(v, pd.DataFrame) else v.to_numpy(float)[ti]) for k, v in F.items()})


def asof(T, V, q, age):
    k = np.searchsorted(T, q, side="right") - 1; kk = np.maximum(k, 0); return np.where((k >= 0) & (q - np.asarray(T)[kk] <= age), np.asarray(V, float)[kk], np.nan) if len(T) else np.full(np.shape(q), np.nan)


def deriv(T, B0, adv, fund, prem, pos):
    """One coin. T: entry closes, B0: last 4h close at or before the post, adv: usual daily volume at T (arrays); fund = (times, rates); prem = (bar end times, closes); pos = (times, oi, oi_usd, ls_accounts), read 5 minutes before T."""
    ft, fr = fund; cs = np.r_[0, np.cumsum(np.clip(fr, -.05, .05))]; at = lambda t: cs[np.searchsorted(ft, t + 60 * 10**9, side="right")]; d = {f"fund_{n}d": at(T) - at(T - n * DAY) for n in (1, 3, 7)}; d["dfund"] = d["fund_1d"] - (at(B0) - at(B0 - DAY)); pt, pv = prem; pc = np.r_[0, np.cumsum(np.nan_to_num(pv))]; i = np.searchsorted(pt, T, side="right")
    mean = lambda k: np.where(i >= k // 2, (pc[i] - pc[np.maximum(i - k, 0)]) / np.maximum(np.minimum(i, k), 1), np.nan); d["prem"] = asof(pt, pv, T, H4); d["prem_1d"], d["prem_7d"] = mean(6), mean(42); d["dprem"] = d["prem"] - asof(pt, pv, B0, H4); ot, oi, ou, ls = pos; q = T - 5 * MIN; lg = lambda v: np.log(np.where(np.asarray(v, float) > 0, v, np.nan)); o = lg(oi); a = 3 * 3600 * 10**9; now = asof(ot, o, q, a); d["oi_adv"] = asof(ot, lg(ou), q, a) - np.log(adv)
    for n, h in (("4h", H4), ("1d", DAY), ("3d", 3 * DAY), ("7d", 7 * DAY)): d["oi_" + n] = np.clip(now - asof(ot, o, q - h, a), -2, 2)
    l = lg(ls); d["ls"] = asof(ot, l, q, a); d["ls_1d"] = d["ls"] - asof(ot, l, q - DAY, a); return pd.DataFrame(d)[DERIV]


def post(pub, T, vol, coin, btc, vol8, imb8):
    """Since the post. coin, btc = prices 5 minutes before, 3 minutes after and at T; vol = 4h volatility at the last close before the post."""
    pm = -(-pub // MIN) * MIN; wait = (T - (pm + 3 * MIN)) / H4; rel = lambda a, b: (coin[b] / coin[a] - 1) - (btc[b] / btc[a] - 1); jump = np.nan_to_num(np.clip(rel(0, 1) / (vol * (8 / 240) ** .5), -12, 12)); s = np.clip(np.where(wait * 240 >= 1, rel(1, 2) / (vol * np.maximum(wait, 1 / 240) ** .5), 0), -8, 8)
    w = np.clip(rel(0, 2) / (vol * np.maximum(wait + 8 / 240, 1 / 30) ** .5), -8, 8); return pd.DataFrame({"since": s, "whole": w, "wait": wait, "cont": s * np.sign(jump), "abs_since": np.abs(s), "jump": jump, "abs_jump": np.abs(jump), "vol8": vol8, "imb8": imb8, "logvol0": np.log(vol)})[POST]
