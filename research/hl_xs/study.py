"""Cross-sectional long-short tests on Hyperliquid perps (bar data from the public API).

Tests
  1. factor share   - how much of each asset's variance the market factor explains
  2. hidden beta    - market exposure of dollar-neutral top-5 / bottom-5 books
  3. targets        - same features + model, three targets, three portfolio constructions

Everything is evaluated walk-forward. The last HOLDOUT_DAYS are never loaded into any result.
"""
import glob, json, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

HOLDOUT_DAYS = 90          # locked away, untouched
WARMUP_DAYS = 30           # history an asset needs before it is eligible
INIT_TRAIN_DAYS = 180      # first model is trained on this much data
REFIT_DAYS = 30
ADV_MIN = 1e6              # $/day trailing 7d dollar volume to be eligible
COST_ALT = 7.5e-4          # per side: 4.5 bps taker fee + 3 bps half-spread/impact (assumption)
COST_FACTOR = 5.0e-4       # per side on the hedge leg (BTC): 4.5 bps fee + 0.5 bps


# ----------------------------------------------------------------------------- data
def load_panel(interval="4h"):
    step_h = {"1h": 1, "4h": 4}[interval]
    cols = {k: {} for k in "chlv"}
    for p in sorted(glob.glob(f"{DATA}/candles_{interval}/*.json")):
        coin = os.path.basename(p)[:-5].replace("__", ":")
        c = json.load(open(p))
        if len(c) < 100:
            continue
        df = pd.DataFrame(c)
        idx = pd.to_datetime(df["t"].astype("int64") + step_h * 3600 * 1000, unit="ms", utc=True)  # bar CLOSE time
        for k in "chlv":
            cols[k][coin] = pd.Series(df[k].astype(float).values, index=idx)
    out = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    full = pd.date_range(out["c"].index[0], out["c"].index[-1], freq=f"{step_h}h")
    out = {k: v.reindex(full) for k, v in out.items()}
    out = {k: v.iloc[:-1] for k, v in out.items()}          # last bar may be incomplete
    close = out["c"]
    first = close.notna().idxmax()
    last = close.notna()[::-1].idxmax()
    live = pd.DataFrame({c: (close.index >= first[c]) & (close.index <= last[c]) for c in close.columns}, index=close.index)
    close = close.ffill().where(live)
    high = out["h"].fillna(close).where(live)
    low = out["l"].fillna(close).where(live)
    vol = out["v"].fillna(0.0).where(live)
    return close, high, low, vol, 24 // step_h


class Panel:
    """Wide (time x asset) arrays for one group, with a hedgeable market factor."""

    def __init__(self, group="native", interval="4h", t_end=None):
        close, high, low, vol, bpd = load_panel(interval)
        if group == "native":
            keep = [c for c in close.columns if ":" not in c]
            self.factor = "BTC"
        else:
            keep = [c for c in close.columns if c.startswith(group + ":")]
            self.factor = f"{group}:XYZ100"
        close, high, low, vol = close[keep], high[keep], low[keep], vol[keep]
        if t_end is not None:                       # used by the lookahead test
            close, high, low, vol = (x.loc[:t_end] for x in (close, high, low, vol))
        self.bpd, self.group = bpd, group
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

    # ------------------------------------------------------------------ features (info <= t)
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

    # ------------------------------------------------------------------ targets (info > t)
    def targets(self, H):
        lc = np.log(self.close)
        fwd = lc.shift(-H) - lc
        fwd_f = fwd[self.factor]
        raw = fwd.where(self.elig)
        res = (fwd - self.beta.mul(fwd_f, axis=0)).where(self.elig)       # beta-residual forward return
        resx = res.sub(res.mean(axis=1), axis=0)                          # ... relative to the group
        t3 = (resx / (self.sigma * np.sqrt(H))).clip(-4, 4)
        lim = 5 * self.sigma * np.sqrt(H)                                  # winsorise with info at t only
        return {"dir": (raw > 0).astype(float).where(raw.notna()), "raw": raw.clip(-lim, lim), "res": t3}, resx, raw


def stack(P, F, extra):
    """Long table of eligible (time, asset) rows."""
    m = P.elig.values
    ti, ai = np.nonzero(m)
    X = np.column_stack([F[k].values[m] for k in F]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    cols = {k: v.values[m] for k, v in extra.items()}
    return ti, ai, X, list(F), cols


# ----------------------------------------------------------------------------- models
SEEDS = (0, 1, 2)


def fit_predict(kind, Xtr, ytr, Xte, seeds=None):
    import lightgbm as lgb
    seeds = seeds or SEEDS
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9
        A = np.nan_to_num((Xtr - mu) / sd).clip(-5, 5)
        B = np.nan_to_num((Xte - mu) / sd).clip(-5, 5)
        return Ridge(alpha=1e4).fit(A, ytr).predict(B)
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
                  subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=1)
    out = np.zeros(len(Xte))
    for s in seeds:
        if kind == "clf":
            mdl = lgb.LGBMClassifier(random_state=s, **params).fit(Xtr, ytr)
            out += mdl.predict_proba(Xte)[:, 1] - 0.5
        else:
            mdl = lgb.LGBMRegressor(random_state=s, **params).fit(Xtr, ytr)
            out += mdl.predict(Xte)
    return out / len(seeds)


def walk_forward(P, ti, X, y, kind, H, t_eval_end, shuffle=False, rng=None):
    """Expanding-window walk-forward. Train rows end H+1 bars before each test block (purge)."""
    b = P.bpd
    pred = np.full(len(y), np.nan)
    start = np.nonzero(P.elig.any(axis=1).values)[0][0] + INIT_TRAIN_DAYS * b
    ytr_all = y.copy()
    if shuffle:                                      # placebo: permute targets across assets within each bar
        order = np.argsort(ti, kind="stable")
        bounds = np.r_[np.unique(ti[order], return_index=True)[1], len(order)]
        for i in range(len(bounds) - 1):
            g = order[bounds[i]:bounds[i + 1]]
            ytr_all[g] = rng.permutation(ytr_all[g])
    s = start
    while s < t_eval_end:
        e = min(s + REFIT_DAYS * b, t_eval_end)
        tr = (ti <= s - H - 1) & np.isfinite(ytr_all)
        te = (ti >= s) & (ti < e)
        if tr.sum() > 5000 and te.sum() > 0:
            pred[te] = fit_predict(kind, X[tr], ytr_all[tr], X[te])
        s = e
    return pred, start


# ----------------------------------------------------------------------------- portfolios
def to_wide(P, ti, ai, v):
    W = np.full((len(P.idx), len(P.assets)), np.nan)
    W[ti, ai] = v
    return W


def weights(P, S, mode):
    """Target weights per bar from a wide signal matrix S (NaN = not tradable). Gross = 1."""
    T, N = S.shape
    Wt = np.zeros((T, N))
    sig = P.sigma.values
    for t in range(T):
        s = S[t]
        ok = np.isfinite(s)
        n = ok.sum()
        if n < 15:
            continue
        ids = np.nonzero(ok)[0]
        order = ids[np.argsort(s[ids])]
        if mode == "top5":
            lo, hi = order[:5], order[-5:]
            Wt[t, hi], Wt[t, lo] = 0.1, -0.1
        else:                                         # quintile, inverse-vol weights, capped
            k = max(5, n // 5)
            for side, sel in ((1.0, order[-k:]), (-1.0, order[:k])):
                w = 1.0 / sig[t, sel]
                w = w / w.sum()
                w = np.minimum(w, 2.0 / k)
                Wt[t, sel] = side * 0.5 * w / w.sum()
    return Wt


def simulate(P, Wt, H, hedge, t0, t1, cost_alt=COST_ALT, cost_f=COST_FACTOR):
    """Hold the average of the last H target books (overlapping portfolios). Returns per-bar series."""
    T = len(Wt)
    cs = np.cumsum(np.vstack([np.zeros((1, Wt.shape[1])), Wt]), axis=0)
    lo = np.maximum(np.arange(T) + 1 - H, 0)
    W = (cs[np.arange(T) + 1] - cs[lo]) / H              # book held from bar t to t+1
    beta = np.nan_to_num(P.beta.values)
    net_beta = (W * beta).sum(axis=1)                   # ex-ante market exposure of the alt legs
    h = -net_beta if hedge else np.zeros(T)
    ret = np.nan_to_num(P.ret.values)
    fret = P.fret.values
    gross = np.zeros(T); cost = np.zeros(T); turn = np.zeros(T)
    gross[1:] = (W[:-1] * ret[1:]).sum(axis=1) + h[:-1] * fret[1:]
    dW = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(axis=1)
    dh = np.abs(np.diff(h, prepend=0.0))
    turn[1:] = dW[:-1]; cost[1:] = cost_alt * dW[:-1] + cost_f * dh[:-1]
    sl = slice(t0 + H, t1)                              # skip the ramp-up of the overlapping book
    return dict(gross=gross[sl], cost=cost[sl], turn=turn[sl], net_beta=net_beta[t0 + H - 1:t1 - 1],
                fret=fret[sl], altret=P.altret.values[sl])


def stats(sim, bpd):
    g, c = sim["gross"], sim["cost"]
    n = g - c
    ann = np.sqrt(bpd * 365)
    yrs = len(g) / (bpd * 365)
    f = sim["fret"]
    bhat = np.cov(g, f)[0, 1] / f.var()
    r2 = np.corrcoef(g, f)[0, 1] ** 2
    A = np.column_stack([np.ones(len(g)), f, sim["altret"]])
    coef = np.linalg.lstsq(A, g, rcond=None)[0]
    r2two = 1 - ((g - A @ coef) ** 2).sum() / ((g - g.mean()) ** 2).sum()
    eq = np.cumsum(n)
    dd = (np.maximum.accumulate(eq) - eq).max()
    tpd = sim["turn"].mean() * bpd
    out = dict(years=round(yrs, 2),
                gross_ann_pct=round(g.mean() * bpd * 365 * 100, 1),
                net_ann_pct=round(n.mean() * bpd * 365 * 100, 1),
                vol_ann_pct=round(g.std() * ann * 100, 1),
                sharpe_gross=round(g.mean() / g.std() * ann, 2),
                sharpe_net=round(n.mean() / n.std() * ann, 2),
                sharpe_se=round(np.sqrt((1 + 0.5 * (g.mean() / g.std() * ann) ** 2) / yrs), 2),
                beta_realized=round(bhat, 3),
                mkt_var_share_pct=round(r2 * 100, 1),
                mkt_alt_var_share_pct=round(r2two * 100, 1),
                beta_alt=round(float(coef[2]), 3),
                net_beta_mean=round(float(np.mean(sim["net_beta"])), 3),
                net_beta_abs=round(float(np.mean(np.abs(sim["net_beta"]))), 3),
                turnover_per_day=round(tpd, 2),
                breakeven_bps=round(g.mean() / max(sim["turn"].mean(), 1e-12) * 1e4, 1),
                maxdd_net_pct=round(dd * 100, 1))
    return {k: float(v) for k, v in out.items()}


def ic_table(P, S, resx, raw, H, t0, t1):
    """Rank IC of the signal against forward residual and raw returns, on non-overlapping bars."""
    from scipy.stats import spearmanr
    out = {}
    for name, Y in (("res", resx.values), ("raw", raw.values)):
        ics = []
        for t in range(t0, t1 - H, H):
            ok = np.isfinite(S[t]) & np.isfinite(Y[t])
            if ok.sum() >= 15:
                ics.append(spearmanr(S[t, ok], Y[t, ok])[0])
        ics = np.array(ics)
        out[f"ic_{name}"] = round(float(ics.mean()), 4)
        out[f"ic_{name}_t"] = round(float(ics.mean() / ics.std() * np.sqrt(len(ics))), 2)
        out["n_bars"] = len(ics)
    return out


def quintiles(P, S, resx, H, t0, t1):
    """Mean forward residual return (bps) by signal quintile, non-overlapping bars."""
    Y = resx.values
    acc = [[] for _ in range(5)]
    for t in range(t0, t1 - H, H):
        ok = np.isfinite(S[t]) & np.isfinite(Y[t])
        if ok.sum() < 15:
            continue
        r = S[t, ok].argsort().argsort() / ok.sum()
        q = np.minimum((r * 5).astype(int), 4)
        for k in range(5):
            acc[k].append(Y[t, ok][q == k].mean())
    A = np.array(acc)
    spread = A[4] - A[0]
    return dict(q_bps=[round(float(x) * 1e4, 1) for x in A.mean(axis=1)],
                spread_bps=round(float(spread.mean()) * 1e4, 1),
                spread_t=round(float(spread.mean() / spread.std() * np.sqrt(len(spread))), 2))


# ----------------------------------------------------------------------------- tests
def factor_share(P, t1):
    """R^2 of asset returns on the market factor, bar and daily frequency, plus PC1 share."""
    b = P.bpd
    lret = P.lret.iloc[:t1]
    el = P.elig.iloc[:t1]
    names = [a for a in P.assets if el[a].sum() >= 60 * b]
    out = {"n_assets": len(names)}
    for label, k in (("bar", 1), ("daily", b)):
        R = lret.rolling(k).sum().iloc[::k] if k > 1 else lret
        E = el.iloc[::k] if k > 1 else el
        f = R[P.factor]
        r2 = []
        for a in names:
            m = E[a] & R[a].notna() & f.notna()
            if m.sum() > 60:
                r2.append(np.corrcoef(R[a][m], f[m])[0, 1] ** 2)
        r2 = np.array(r2)
        out[f"r2_{label}_median"] = round(float(np.median(r2)), 3)
        out[f"r2_{label}_iqr"] = [round(float(x), 3) for x in np.percentile(r2, [25, 75])]
    last = lret.iloc[-(365 if P.group == "native" else 150) * b:]
    full = [a for a in names + [P.factor] if last[a].notna().mean() > 0.99]
    C = np.corrcoef(np.nan_to_num(last[full].values).T)
    ev = np.linalg.eigvalsh(C)[::-1]
    out["pc1_share"] = round(float(ev[0] / ev.sum()), 3)
    out["pc1_n_assets"] = len(full)
    bt = P.beta.iloc[:t1].where(el)
    out["beta_xs_median"] = round(float(bt.median(axis=1).median()), 2)
    out["beta_xs_std"] = round(float(bt.std(axis=1).median()), 2)
    out["n_eligible_median"] = int(el.sum(axis=1)[el.sum(axis=1) > 0].median())
    return out


def run(group="native", interval="4h", horizons=(1, 6), out="results.json", placebo=False):
    P = Panel(group, interval)
    b = P.bpd
    t1 = len(P.idx) - HOLDOUT_DAYS * b                     # nothing at or after t1 enters any result
    res = {"meta": dict(group=group, interval=interval, start=str(P.idx[0]), eval_end=str(P.idx[t1 - 1]),
                        holdout_from=str(P.idx[t1]), n_assets=len(P.assets), bars=len(P.idx))}
    res["factor_share"] = factor_share(P, t1)
    print(json.dumps(res, indent=1), flush=True)
    F = P.features()
    rng = np.random.default_rng(0)
    for H in horizons:
        tg, resx, raw = P.targets(H)
        ti, ai, X, names, cols = stack(P, F, tg)
        t_eval_end = t1 - H                                 # targets must realise before the holdout
        key = f"H{H}"
        res[key] = {}
        specs = [("dir", "clf"), ("raw", "reg"), ("res", "reg"), ("res_ridge", "ridge")]
        if placebo:
            specs.append(("res_placebo", "reg"))
        for tname, kind in specs:
            y = cols[tname.split("_")[0]]
            pred, t0 = walk_forward(P, ti, X, y, kind, H, t_eval_end, shuffle=tname.endswith("placebo"), rng=rng)
            S = to_wide(P, ti, ai, pred)
            Svol = S / P.sigma.values if tname == "raw" else S       # vol-adjust raw-return predictions
            r = {"ic": ic_table(P, S, resx, raw, H, t0, t_eval_end),
                 "quintiles": quintiles(P, Svol, resx, H, t0, t_eval_end)}
            for pname, mode, hedge, SS in (("A_top5_dollar", "top5", False, S),
                                           ("B_top5_hedged", "top5", True, S),
                                           ("C_quintile_volw_hedged", "quint", True, Svol)):
                sim = simulate(P, weights(P, SS, mode), H, hedge, t0, t_eval_end)
                r[pname] = stats(sim, b)
                np.save(f"{HERE}/out/{group}_{key}_{tname}_{pname}.npy", np.vstack([sim["gross"], sim["cost"], sim["fret"]]))
            res[key][tname] = r
            print(key, tname, json.dumps(r), flush=True)
            json.dump(res, open(f"{HERE}/out/{out}", "w"), indent=1)
        res[key]["eval_start"] = str(P.idx[t0]); res[key]["eval_end"] = str(P.idx[t_eval_end - 1])
        json.dump(res, open(f"{HERE}/out/{out}", "w"), indent=1)
    return res


if __name__ == "__main__":
    os.makedirs(f"{HERE}/out", exist_ok=True)
    g = sys.argv[1] if len(sys.argv) > 1 else "native"
    hs = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else ()
    if os.environ.get("SEEDS"):
        SEEDS = tuple(range(int(os.environ["SEEDS"])))
    run(g, horizons=hs, out=f"results_{g}_{'-'.join(map(str, hs)) or 'factor'}.json", placebo=(len(sys.argv) > 3))
