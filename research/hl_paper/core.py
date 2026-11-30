"""Self-contained copies of the research code used by the paper test (study.Panel, bpanel features, neutral books,
dd2 short stop, strat4 listing short). Logic is unchanged; verified against the research code before freezing."""
import numpy as np, pandas as pd

WARMUP_DAYS = 30
ADV_MIN = 1e6
NB = 5
H = 18


class LivePanel:
    """Same as study.Panel('native', '4h'), built from given wide frames (bar-close index)."""

    def __init__(self, close, high, low, vol):
        self.factor, self.bpd, self.group = "BTC", 6, "native"
        self.close, self.high, self.low, self.vol = close, high, low, vol
        self.idx, self.assets = close.index, list(close.columns)
        self._derive()

    def _derive(self):
        b = self.bpd
        c = self.close
        self.lret = np.log(c).diff()
        self.ret = c.pct_change(fill_method=None)
        self.f = self.lret[self.factor]
        self.fret = self.ret[self.factor].fillna(0.0)
        self.dv = self.vol * c
        self.adv = self.dv.rolling(7 * b, min_periods=7 * b).mean() * b
        hist = c.notna().cumsum()
        active = (self.vol > 0).astype(float).where(c.notna()).rolling(7 * b, min_periods=7 * b).mean()
        elig = (self.adv >= ADV_MIN) & (hist >= WARMUP_DAYS * b) & (active >= 0.95)
        elig[self.factor] = False                    # the factor is the hedge leg, not a candidate
        self.elig = elig
        self.altret = self.ret.where(elig.shift(1, fill_value=False)).mean(axis=1).fillna(0.0)   # equal-weight alt index
        W = 30 * b
        self.sigma = self.lret.rolling(14 * b, min_periods=7 * b).std()
        med = self.sigma.where(elig).median(axis=1)
        self.sigma = self.sigma.clip(lower=0.25 * med, axis=0)
        cov = self.lret.rolling(W, min_periods=W // 2).cov(self.f)
        var = self.f.rolling(W, min_periods=W // 2).var()
        self.beta = cov.div(var, axis=0).clip(0.0, 3.0)
        self.beta[self.factor] = 1.0

    def features(self):
        b, c, lret, f = self.bpd, self.close, self.lret, self.f
        lc, lf = np.log(c), np.log(c[self.factor])
        sig, beta, elig = self.sigma, self.beta, self.elig
        sig_f = self.sigma[self.factor]
        F, own = {}, []
        looks = {"4h": 1, "12h": 3, "1d": b, "3d": 3 * b, "7d": 7 * b, "14d": 14 * b} if b == 6 else \
                {"1h": 1, "4h": 4, "12h": 12, "1d": b, "3d": 3 * b, "7d": 7 * b}
        for name, k in looks.items():
            rk, fk = lc.diff(k), lf.diff(k)
            F[f"mom_{name}"] = rk / (sig * np.sqrt(k))
            F[f"res_{name}"] = (rk - beta.mul(fk, axis=0)) / (sig * np.sqrt(k))
            own += [f"mom_{name}", f"res_{name}"]
        F["volr"] = lret.rolling(2 * b, min_periods=b).std() / lret.rolling(14 * b, min_periods=7 * b).std()
        F["vsurge"] = np.log(self.dv.rolling(b).mean() / self.dv.rolling(7 * b).mean())
        for name, k in (("1d", b), ("7d", 7 * b)):
            lo, hi = self.low.rolling(k).min(), self.high.rolling(k).max()
            F[f"cloc_{name}"] = (c - lo) / (hi - lo) - 0.5
        F["pvcorr"] = lret.rolling(7 * b, min_periods=3 * b).corr(np.log(self.dv + 1.0).diff())
        F["range"] = np.log(self.high / self.low).rolling(b).mean() / sig
        F["beta"] = beta
        F["logadv"] = np.log(self.adv)
        F["logsig"] = np.log(sig)
        own += ["volr", "vsurge", "cloc_1d", "cloc_7d", "pvcorr", "range", "beta", "logadv", "logsig"]
        for n in own:                                # cross-sectional rank versions
            F["xr_" + n] = F[n].where(elig).rank(axis=1, pct=True) - 0.5
        ones = pd.DataFrame(1.0, index=self.idx, columns=self.assets)
        for name, k in (("4h" if b == 6 else "1h", 1), ("1d", b), ("7d", 7 * b)):    # market context
            F[f"mkt_{name}"] = ones.mul(lf.diff(k) / (sig_f * np.sqrt(k)), axis=0)
            F[f"alt_{name}"] = ones.mul((lc.diff(k) / (sig * np.sqrt(k))).where(elig).mean(axis=1), axis=0)
        F["mkt_volr"] = ones.mul(f.rolling(2 * b).std() / f.rolling(14 * b).std(), axis=0)
        F["disp"] = ones.mul(lret.where(elig).std(axis=1).rolling(b).mean() / sig.where(elig).median(axis=1), axis=0)
        return F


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


def extend(P):
    """Two-factor betas (BTC, equal-weight alt index) and volatility buckets, all with information <= t."""
    b = P.bpd
    W = 30 * b
    mp = W // 2
    f = P.f
    a = np.log1p(P.altret)
    a[P.elig.shift(1, fill_value=False).sum(axis=1) < 15] = np.nan
    cif = P.lret.rolling(W, min_periods=mp).cov(f)
    cia = P.lret.rolling(W, min_periods=mp).cov(a)
    vf, va, cfa = f.rolling(W, min_periods=mp).var(), a.rolling(W, min_periods=mp).var(), f.rolling(W, min_periods=mp).cov(a)
    D = vf * va - cfa ** 2
    P.bf = (cif.mul(va, axis=0) - cia.mul(cfa, axis=0)).div(D, axis=0).clip(-2, 3)
    P.ba = (cia.mul(vf, axis=0) - cif.mul(cfa, axis=0)).div(D, axis=0).clip(-1, 3)
    P.a = a
    r = P.sigma.where(P.elig).rank(axis=1, pct=True)
    P.bucket = np.ceil(r * NB).clip(1, NB) - 1          # 0..NB-1, NaN when not eligible
    return P


def bucket_demean(P, Z):
    """Subtract the per-bar mean within each volatility bucket. Z: wide DataFrame or array."""
    z = Z.values if hasattr(Z, "values") else Z
    out = np.full(z.shape, np.nan)
    bk = P.bucket.values
    for k in range(NB):
        m = (bk == k) & np.isfinite(z)
        zz = np.where(m, z, np.nan)
        mu = np.nanmean(zz, axis=1, keepdims=True)
        out = np.where(m, z - mu, out)
    return out


def overlap(Wt, H):
    T = len(Wt)
    cs = np.cumsum(np.vstack([np.zeros((1, Wt.shape[1])), Wt]), axis=0)
    lo = np.maximum(np.arange(T) + 1 - H, 0)
    return (cs[np.arange(T) + 1] - cs[lo]) / H


def book_top5(P, Sg):
    T, N = Sg.shape
    Wt = np.zeros((T, N))
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sg[t]))[0]
        if len(ids) < 15:
            continue
        o = ids[np.argsort(Sg[t, ids])]
        Wt[t, o[-5:]], Wt[t, o[:5]] = 0.1, -0.1
    return Wt


def book_bucketed(P, Sg, neutral=("one", "bf", "ba"), frac=0.2):
    """Long/short inside every volatility bucket, inverse-vol weights, then project out exposures."""
    T, N = Sg.shape
    Wt = np.zeros((T, N))
    bk, sig = P.bucket.values, P.sigma.values
    expo = {"one": np.ones((T, N)), "bf": np.nan_to_num(P.bf.values), "ba": np.nan_to_num(P.ba.values)}
    for t in range(T):
        ok = np.isfinite(Sg[t]) & np.isfinite(bk[t])
        if ok.sum() < 15:
            continue
        w = np.zeros(N)
        for k in range(NB):
            ids = np.nonzero(ok & (bk[t] == k))[0]
            if len(ids) < 4:
                continue
            o = ids[np.argsort(Sg[t, ids])]
            n = max(1, int(round(len(ids) * frac)))
            w[o[-n:]] = 1.0 / sig[t, o[-n:]]
            w[o[:n]] = -1.0 / sig[t, o[:n]]
        held = np.nonzero(w)[0]
        if len(held) < 8:
            continue
        lw, sw = w[held] > 0, w[held] < 0
        w0 = w[held].copy()
        w0[lw] *= 0.5 / w0[lw].sum(); w0[sw] *= -0.5 / w0[sw].sum()
        B = np.column_stack([expo[k][t, held] for k in neutral])
        w1 = w0 - B @ np.linalg.lstsq(B, w0, rcond=None)[0]
        Wt[t, held] = w1 / np.abs(w1).sum()
    return Wt


def stopped_book(P, Sg, a0, a1, k=2.5, cool_bars=0, sides=("long", "short")):
    T, Na = Sg.shape
    close = P.close.values; sig = P.sigma.values
    Wm = np.zeros((T, Na)); ban = {}                       # ban[(coin, side)] = list of (stop bar, last banned bar)
    n_stop = 0

    def banned(i, side, s):                                 # only stops that have already happened (stop bar < s) count
        return any(f < s <= t for f, t in ban.get((i, side), ()))
    for s in range(max(a0 - H, 0), a1):
        ids = np.nonzero(np.isfinite(Sg[s]))[0]
        if len(ids) < 15:
            continue
        o = ids[np.argsort(Sg[s, ids])]
        longs = [i for i in o[::-1] if not banned(i, "long", s)][:5]
        shorts = [i for i in o if not banned(i, "short", s) and i not in longs][:5]
        end = min(s + H, T)                               # sub-book holds bars s .. s+17
        for side, sel, sgn in (("long", longs, 1.0), ("short", shorts, -1.0)):
            for i in sel:
                w = sgn * 0.1 / H
                lim = k * sig[s, i] * np.sqrt(H) if np.isfinite(sig[s, i]) else np.inf
                stop_at = end
                if side in sides and np.isfinite(close[s, i]):
                    path = close[s + 1:end, i] / close[s, i] - 1
                    adverse = -path if sgn > 0 else path
                    hit = np.nonzero(adverse >= lim)[0]
                    if len(hit):
                        stop_at = s + 1 + hit[0]                  # exit at that bar's close
                        n_stop += 1
                        if cool_bars:
                            ban.setdefault((i, side), []).append((stop_at, stop_at + cool_bars))
                Wm[s:stop_at, i] += w
    return Wm, n_stop


def majors(P, sign, total=0.5, n=10):
    rk = P.adv.where(P.elig).rank(axis=1, ascending=False).values
    return np.where(rk <= n, sign * total / n, 0.0)


def listing_book(P, first_ts, d0, d1, hedge, stop, dv_min):
    T, Na = len(P.idx), len(P.assets); idx = P.idx
    age = np.full((T, Na), np.nan)
    for j, a in enumerate(P.assets):
        f = first_ts.get(a)
        if f is not None and f <= idx[-1]:
            age[:, j] = (idx - f).total_seconds().values / 86400.0
    c = P.close.values; dv24 = P.dv.rolling(6, min_periods=1).sum().values
    mem = (age >= d0) & (age < d1) & (dv24 >= dv_min) & np.isfinite(c)
    if stop:
        base = P.close.shift(18).values
        firstp = P.close.bfill().iloc[0].values                                       # each coin's first price in the panel
        base = np.where(np.isfinite(base), base, firstp[None, :])                       # coins younger than 3 days: their first price
        hit = mem & (c / base - 1 > stop)
        banned = np.maximum.accumulate(hit.astype(np.int8), axis=0).astype(bool)        # once hit, out for the rest of its window
        mem &= ~banned
    n = mem.sum(axis=1)
    Wt = np.where(mem, -0.5 / np.maximum(n, 1)[:, None], 0.0)
    on = (n > 0)[:, None]
    if hedge == "majors":
        Wt = Wt + majors(P, +1) * on
    else:
        fi = P.assets.index(P.factor); Wt[:, fi] += 0.5 * on[:, 0]
    return Wt, float(n.mean()), float((n > 0).mean())


