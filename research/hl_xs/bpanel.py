"""Venue-portable panels: the same features and target on Binance (long history) and on Hyperliquid.

Portable feature set = the HL price/volume features (logadv made relative to the bar's cross-section)
                       + Binance-internal order flow (taker imbalance, trade count, trade size).
Cross-venue features (Binance volume share, HL-Binance gap) are excluded: they do not exist before HL.

Binance universe: USDT perps with >= 30 days of history, traded in >= 95% of bars over 30 days,
>= $1M/day, and in the top TOPN by 7-day dollar volume at that bar. Factor = BTCUSDT.
"""
import gc, glob, json, os
import numpy as np, pandas as pd
import study as S, neutral as N

HERE = os.path.dirname(os.path.abspath(__file__))
BH = os.path.join(HERE, "data", "bhist")
H = 18
TOPN = 100
FLOW_SRC = ["volume", "taker_buy_volume", "count"]


# ------------------------------------------------------------------------------------------------ Binance data
def load_binance():
    cols = {k: {} for k in ("close", "high", "low", "volume", "taker_buy_volume", "count")}
    for p in sorted(glob.glob(f"{BH}/klines/*.csv")):
        s = os.path.basename(p)[:-4]
        df = pd.read_csv(p, index_col=0, usecols=["t", "close", "high", "low", "volume", "taker_buy_volume", "count"])
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated()]
        for k in cols:
            cols[k][s] = df[k].astype(np.float32)
    W = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    full = pd.date_range(W["close"].index[0], W["close"].index[-1], freq="4h")
    W = {k: v.reindex(full) for k, v in W.items()}
    close = W["close"]
    first, last = close.notna().idxmax(), close.notna()[::-1].idxmax()
    live = pd.DataFrame({c: (close.index >= first[c]) & (close.index <= last[c]) for c in close.columns}, index=close.index)
    W["close"] = close.ffill().where(live)
    W["high"] = W["high"].fillna(W["close"]).where(live)
    W["low"] = W["low"].fillna(W["close"]).where(live)
    for k in ("volume", "taker_buy_volume", "count"):
        W[k] = W[k].fillna(0.0).where(live)
    return W


class BPanel(S.Panel):
    """Panel built from given wide frames, with the Binance universe rule."""

    def __init__(self, W, t_from, t_to, factor="BTCUSDT", topn=TOPN, adv_min=1e6):
        sl = slice(t_from, t_to)
        keep = [c for c in W["close"].columns if W["close"].loc[sl, c].notna().any()]
        if factor not in keep:
            keep.append(factor)
        self.close, self.high, self.low, self.vol = (W[k].loc[sl, keep].astype(np.float64) for k in ("close", "high", "low", "volume"))
        self.flow = {k: W[k].loc[sl, keep].astype(np.float64) for k in FLOW_SRC}
        self.factor, self.bpd, self.group = factor, 6, "binance"
        self.idx, self.assets = self.close.index, list(self.close.columns)
        self.topn, self.adv_min = topn, adv_min
        self._derive()

    def _derive(self):
        b, c = self.bpd, self.close
        self.lret = np.log(c).diff()
        self.ret = c.pct_change(fill_method=None)
        self.f = self.lret[self.factor]
        self.fret = self.ret[self.factor].fillna(0.0)
        self.dv = self.vol * c
        self.adv = self.dv.rolling(7 * b, min_periods=7 * b).mean() * b
        hist = c.notna().cumsum()
        active = (self.vol > 0).astype(float).where(c.notna()).rolling(30 * b, min_periods=30 * b).mean()
        base = (self.adv >= self.adv_min) & (hist >= S.WARMUP_DAYS * b) & (active >= 0.95)
        base[self.factor] = False
        rk = self.adv.where(base).rank(axis=1, ascending=False)
        elig = base & (rk <= self.topn)
        self.elig = elig
        self.altret = self.ret.where(elig.shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
        W = 30 * b
        self.sigma = self.lret.rolling(14 * b, min_periods=7 * b).std()
        med = self.sigma.where(elig).median(axis=1)
        self.sigma = self.sigma.clip(lower=0.25 * med, axis=0)
        cov = self.lret.rolling(W, min_periods=W // 2).cov(self.f)
        var = self.f.rolling(W, min_periods=W // 2).var()
        self.beta = cov.div(var, axis=0).clip(0.0, 3.0)
        self.beta[self.factor] = 1.0


# ------------------------------------------------------------------------------------------------ features
def flow_feats(P, v, tb, cnt):
    b = P.bpd
    F = {}
    for name, k in (("4h", 1), ("1d", b), ("3d", 3 * b), ("7d", 7 * b)):
        sv = v.rolling(k, min_periods=max(1, k // 2)).sum()
        st = tb.rolling(k, min_periods=max(1, k // 2)).sum()
        F[f"tbi_{name}"] = (2 * st - sv) / sv.where(sv > 0)
    F["tbi_chg"] = F["tbi_1d"] - F["tbi_7d"]
    c = cnt.where(cnt > 0)
    F["cnt_z"] = np.log(c / c.rolling(7 * b, min_periods=3 * b).mean())
    sz = np.log(v.where(v > 0) / c)
    F["size_z"] = sz - sz.rolling(7 * b, min_periods=3 * b).mean()
    for n in list(F):
        F["xr_" + n] = F[n].where(P.elig).rank(axis=1, pct=True) - 0.5
    return F


def portable_features(P, v, tb, cnt):
    F = P.features()
    la = np.log(P.adv.where(P.adv > 0))
    F["logadv"] = la.sub(la.where(P.elig).median(axis=1), axis=0)       # relative to the bar's universe
    F.update(flow_feats(P, v, tb, cnt))
    return F


def stack_rows(P, F, t_from, t_to, want_target=True):
    """Eligible rows with bar time in [t_from, t_to). Returns dict of arrays."""
    m = P.elig.values.copy()
    tm = (P.idx >= t_from) & (P.idx < t_to)
    m[~tm] = False
    ti, ai = np.nonzero(m)
    names = list(F)
    X = np.empty((len(ti), len(names)), dtype=np.float32)
    for j, k in enumerate(names):
        X[:, j] = F[k].values[ti, ai]
    X[~np.isfinite(X)] = np.nan
    out = dict(X=X, names=np.array(names), t=P.idx.as_unit("ns").asi8[ti], sym=np.array(P.assets, dtype=object)[ai],
               bucket=P.bucket.values[ti, ai].astype(np.float32))
    if want_target:
        tn, resx2 = N.targets2(P, H)
        out["y"] = tn.values[ti, ai].astype(np.float32)
        out["resx"] = resx2[ti, ai].astype(np.float32)
    return out


def binance_rows(W, chunks, warm_days=45, fwd_days=5, keep_panel_for=None):
    """Build rows chunk by chunk (memory). chunks: list of (t_from, t_to). Returns concatenated rows, and the kept panel."""
    parts, kept = [], None
    for a, z in chunks:
        a, z = pd.Timestamp(a, tz="UTC"), pd.Timestamp(z, tz="UTC")
        P = BPanel(W, a - pd.Timedelta(days=warm_days), z + pd.Timedelta(days=fwd_days))
        P = N.extend(P)
        F = portable_features(P, P.flow["volume"], P.flow["taker_buy_volume"], P.flow["count"])
        r = stack_rows(P, F, a, z)
        print("chunk", a.date(), z.date(), "| bars", len(P.idx), "symbols", len(P.assets), "| rows", len(r["t"]),
              "| eligible per bar median", int(np.median(P.elig.loc[a:z].sum(axis=1))), flush=True)
        parts.append(r)
        if keep_panel_for is not None and (a, z) == tuple(pd.Timestamp(x, tz="UTC") for x in keep_panel_for):
            kept = P
        else:
            del P
        del F
        gc.collect()
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "t", "sym", "y", "resx", "bucket")}
    out["names"] = parts[0]["names"]
    return out, kept


# ------------------------------------------------------------------------------------------------ Hyperliquid
def hl_rows(t_end=None):
    import feats2 as FX
    P = N.extend(S.Panel("native", "4h", t_end=t_end))
    kl, _ = FX._load("klines", P)
    v, tb, cnt = (FX.wide(kl, c, P) for c in FLOW_SRC)
    F = portable_features(P, v, tb, cnt)
    r = stack_rows(P, F, P.idx[0], P.idx[-1] + pd.Timedelta(hours=4))
    return r, P, F


# ------------------------------------------------------------------------------------------------ Binance funding
def binance_funding(P):
    Fd = np.full((len(P.idx), len(P.assets)), np.nan)
    col = {a: i for i, a in enumerate(P.assets)}
    idx_ms = P.idx.as_unit("ms").asi8
    for a, i in col.items():
        ps = [p for p in (f"{BH}/funding/{a}.csv", f"{BH}/funding_late/{a}.csv") if os.path.exists(p)]
        if not ps:
            continue
        df = pd.concat([pd.read_csv(p) for p in ps]).drop_duplicates("calc_time")
        tms = pd.to_numeric(df["calc_time"], errors="coerce").values
        rate = pd.to_numeric(df["rate"], errors="coerce").values
        ok = np.isfinite(tms) & np.isfinite(rate)
        tms, rate = tms[ok].astype(np.int64), rate[ok]
        bar = np.searchsorted(idx_ms, tms, side="left")                 # bar whose close is at or after the funding time
        ok = (bar < len(idx_ms)) & (tms >= idx_ms[0] - 4 * 3600 * 1000)
        if not ok.any():
            continue
        agg = np.bincount(bar[ok], weights=rate[ok], minlength=len(idx_ms))
        lo, hi = bar[ok].min(), bar[ok].max()
        Fd[lo:hi + 1, i] = agg[lo:hi + 1]
    return Fd
