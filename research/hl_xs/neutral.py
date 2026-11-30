"""Round 2: remove the low-volatility tilt and the alt-index exposure.

  target  : forward return residual to BTC *and* the alt index, vol-scaled, demeaned within volatility buckets
  ranking : predictions demeaned within the same buckets
  book D  : top/bottom 20% inside each bucket, inverse-vol weights, projected to be dollar-, BTC-beta- and
            alt-beta-neutral
"""
import glob, json, os
import numpy as np
import pandas as pd
import study as S

HERE = os.path.dirname(os.path.abspath(__file__))
NB = 5  # volatility buckets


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


def targets2(P, H):
    lc = np.log(P.close)
    fwd = lc.shift(-H) - lc
    fwd_f = fwd[P.factor]
    fwd_a = P.a.rolling(H, min_periods=H).sum().shift(-H)
    res2 = (fwd - P.bf.mul(fwd_f, axis=0) - P.ba.mul(fwd_a, axis=0)).where(P.elig)
    z = res2 / (P.sigma * np.sqrt(H))
    tn = pd.DataFrame(np.clip(bucket_demean(P, z), -4, 4), index=P.idx, columns=P.assets)
    resx2 = bucket_demean(P, res2)                       # unscaled, for evaluation in bps
    return tn, resx2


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


def load_funding(P):
    """Per-bar funding (sum of hourly rates paid during the bar ending at each index). NaN = no data."""
    idx_ms = (P.idx.asi8 // 10 ** 6) if P.idx.asi8.max() > 10 ** 15 else P.idx.asi8
    idx_ms = np.array([int(t.timestamp() * 1000) for t in P.idx])
    Fd = np.full((len(P.idx), len(P.assets)), np.nan)
    col = {a: i for i, a in enumerate(P.assets)}
    have = []
    for p in glob.glob(f"{S.DATA}/funding/*.json"):
        coin = os.path.basename(p)[:-5].replace("__", ":")
        rows = json.load(open(p))
        if coin not in col or len(rows) < 100:
            continue
        tms = np.array([r[0] for r in rows]) // 3600000 * 3600000      # floor to the hour
        rate = np.array([r[1] for r in rows])
        bar = np.searchsorted(idx_ms, tms, side="left")
        ok = bar < len(idx_ms)
        agg = np.bincount(bar[ok], weights=rate[ok], minlength=len(idx_ms))
        if not ok.any():
            continue
        first, last = bar[ok].min(), bar[ok].max()
        Fd[first:last + 1, col[coin]] = agg[first:last + 1]
        have.append(coin)
    return Fd, have


def simulate(P, Wt, H, t0, t1, hedge_btc=False, Fd=None, delay=0, cost_alt=S.COST_ALT, cost_f=S.COST_FACTOR):
    if delay:
        Wt = np.vstack([np.zeros((delay, Wt.shape[1])), Wt[:-delay]])
    W = overlap(Wt, H)
    T = len(W)
    fi = P.assets.index(P.factor)
    h = -(W * np.nan_to_num(P.beta.values)).sum(axis=1) if hedge_btc else np.zeros(T)
    ret, fret = np.nan_to_num(P.ret.values), P.fret.values
    gross, cost, turn, fund, cov = (np.zeros(T) for _ in range(5))
    gross[1:] = (W[:-1] * ret[1:]).sum(axis=1) + h[:-1] * fret[1:]
    dW = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(axis=1)
    dh = np.abs(np.diff(h, prepend=0.0))
    turn[1:] = dW[:-1]
    cost[1:] = cost_alt * dW[:-1] + cost_f * dh[:-1]
    if Fd is not None:
        Wf = W.copy(); Wf[:, fi] += h
        known = np.isfinite(Fd[1:])
        fund[1:] = -(Wf[:-1] * np.nan_to_num(Fd[1:])).sum(axis=1)
        g = np.abs(Wf[:-1]).sum(axis=1)
        cov[1:] = np.where(g > 0, (np.abs(Wf[:-1]) * known).sum(axis=1) / np.maximum(g, 1e-12), np.nan)
    sl = slice(t0 + H + delay, t1)
    expo = dict(bf=(W * np.nan_to_num(P.bf.values)).sum(axis=1)[sl], ba=(W * np.nan_to_num(P.ba.values)).sum(axis=1)[sl])
    return dict(gross=gross[sl], cost=cost[sl], turn=turn[sl], fund=fund[sl], cov=cov[sl], fret=fret[sl],
                altret=P.altret.values[sl], W=W, expo=expo)


def day(x, b):
    return x[: len(x) // b * b].reshape(-1, b).sum(axis=1)


def stats(sim, b):
    g, c, fu = sim["gross"], sim["cost"], sim["fund"]
    ann = np.sqrt(b * 365)
    sr = lambda x: float(x.mean() / x.std() * ann) if x.std() > 0 else float("nan")
    yrs = len(g) / (b * 365)
    y = day(g, b)
    X = np.column_stack([np.ones(len(y)), day(sim["fret"], b), day(sim["altret"], b)])
    co = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ co
    tt = co / np.sqrt(np.diag(np.linalg.inv(X.T @ X) * e.var(ddof=3)))
    n = g - c
    nf = g - c + fu
    eq = np.cumsum(nf)
    h = len(g) // 2
    d = day(nf, b)
    out = dict(gross_sr=sr(g), net_sr=sr(n), net_fund_sr=sr(nf), sr_se=float(np.sqrt((1 + 0.5 * sr(g) ** 2) / yrs)),
               gross_ann=g.mean() * b * 365 * 100, cost_ann=c.mean() * b * 365 * 100, fund_ann=fu.mean() * b * 365 * 100,
               net_fund_ann=nf.mean() * b * 365 * 100, vol_ann=g.std() * ann * 100,
               turn_day=sim["turn"].mean() * b, breakeven_bps=g.mean() / max(sim["turn"].mean(), 1e-12) * 1e4,
               beta_btc=co[1], beta_alt=co[2], beta_alt_t=tt[2], alpha_ann=co[0] * 365 * 100, alpha_t=tt[0],
               r2_factors=1 - e.var() / y.var(), gross_t=float(y.mean() / y.std() * np.sqrt(len(y))),
               net_fund_t=float(d.mean() / d.std() * np.sqrt(len(d))),
               gross_sr_h1=sr(g[:h]), gross_sr_h2=sr(g[h:]), net_fund_sr_h1=sr(nf[:h]), net_fund_sr_h2=sr(nf[h:]),
               worst_day=d.min() * 100, maxdd=float((np.maximum.accumulate(eq) - eq).max() * 100),
               fund_cov=float(np.nanmean(sim["cov"])) if np.isfinite(sim["cov"]).any() else 0.0,
               exante_bf_abs=float(np.abs(sim["expo"]["bf"]).mean()), exante_ba_abs=float(np.abs(sim["expo"]["ba"]).mean()))
    return {k: round(float(v), 3) for k, v in out.items()}


def ic_series(Sg, Y, bars):
    from scipy.stats import rankdata
    out = []
    for t in bars:
        ok = np.isfinite(Sg[t]) & np.isfinite(Y[t])
        if ok.sum() >= 15:
            out.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(Y[t, ok]))[0, 1])
    return np.array(out)


def quint(Sg, Y, bars):
    acc = [[] for _ in range(5)]
    for t in bars:
        ok = np.isfinite(Sg[t]) & np.isfinite(Y[t])
        if ok.sum() < 15:
            continue
        q = np.minimum((Sg[t, ok].argsort().argsort() / ok.sum() * 5).astype(int), 4)
        for k in range(5):
            acc[k].append(Y[t, ok][q == k].mean())
    A = np.array(acc); sp = A[4] - A[0]
    return [round(float(x) * 1e4, 1) for x in A.mean(axis=1)], round(float(sp.mean() * 1e4), 1), round(float(sp.mean() / sp.std() * np.sqrt(len(sp))), 2)
