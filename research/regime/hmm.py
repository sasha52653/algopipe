"""Hidden-Markov regime overlays on model C (research/regime/protocol.json, frozen before any run).
  hmm.py run CFG OUT   -> OUT/hmm.json"""
import json, os, pickle, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "trend"))
import majors as TM

SERIES = os.path.expanduser("~/algopipe-research/hl/out/valid/series.pkl")
COST, VT, VT_DAYS, CAP, REFIT, K = 10.4e-4, 0.30, 30, 1.5, 30, 2
WINDOWS = {"binance": ("2024-08-01", "2026-11-25"), "hyperliquid": ("2025-09-15", "2026-11-26")}
log = TM.log


class GHMM:
    """Gaussian hidden-Markov model with diagonal covariances, fitted by EM from several seeded starts run side by side."""

    def __init__(self, k=K, iters=300, tol=1e-6, starts=10, seed=0):
        self.k, self.iters, self.tol, self.starts, self.seed = k, iters, tol, starts, seed

    @staticmethod
    def _passes(X, mu, var, A, pi, backward=True):
        lb = -0.5 * (np.log(2 * np.pi * var)[:, None] + (X[None, :, None, :] - mu[:, None]) ** 2 / var[:, None]).sum(-1)     # (S, T, K)
        m = lb.max(2, keepdims=True); B = np.exp(lb - m); S, T, K = B.shape
        al = np.zeros((S, T, K)); c = np.zeros((S, T)); a = pi * B[:, 0]; c[:, 0] = a.sum(1); al[:, 0] = a / c[:, 0, None]
        for t in range(1, T):
            a = np.einsum("sk,skj->sj", al[:, t - 1], A) * B[:, t]; c[:, t] = a.sum(1); al[:, t] = a / c[:, t, None]
        ll = np.log(c).sum(1) + m[..., 0].sum(1)
        if not backward:
            return al, ll
        be = np.ones((S, T, K))
        for t in range(T - 2, -1, -1):
            be[:, t] = np.einsum("skj,sj->sk", A, B[:, t + 1] * be[:, t + 1]) / c[:, t + 1, None]
        return al, ll, be, B, c

    def fit(self, X):
        X = np.asarray(X, float); T, D = X.shape; S, K = self.starts, self.k; gv = X.var(0) + 1e-12; rng = np.random.default_rng(self.seed)
        mu = X[rng.integers(0, T, (S, K))]; var = np.tile(gv, (S, K, 1)) * rng.uniform(0.5, 1.5, (S, K, 1))
        A = np.full((S, K, K), 0.05 / (K - 1)); A[:, np.arange(K), np.arange(K)] = 0.95; pi = np.full((S, K), 1.0 / K); prev = np.full(S, -np.inf)
        for _ in range(self.iters):
            al, ll, be, B, c = self._passes(X, mu, var, A, pi)
            g = al * be; g /= g.sum(2, keepdims=True)
            xs = np.einsum("stk,skj,stj->skj", al[:, :-1], A, (B[:, 1:] * be[:, 1:]) / c[:, 1:, None])
            pi = g[:, 0]; A = xs / xs.sum(2, keepdims=True); w = g.sum(1)
            mu = np.einsum("stk,td->skd", g, X) / w[..., None]; var = np.einsum("stk,td->skd", g, X ** 2) / w[..., None] - mu ** 2 + 1e-6 * gv
            if np.all(ll - prev < self.tol * np.abs(ll)):
                break
            prev = ll
        ll = self._passes(X, mu, var, A, pi, backward=False)[1]; b = int(np.argmax(ll))
        self.ll, self.mu, self.var, self.A, self.pi = float(ll[b]), mu[b:b + 1], var[b:b + 1], A[b:b + 1], pi[b:b + 1]
        return self

    def filtered(self, X):
        return self._passes(np.asarray(X, float), self.mu, self.var, self.A, self.pi, backward=False)[0][0]


def voltarget(r):
    sd = r.rolling(VT_DAYS, min_periods=20).std() * np.sqrt(365)
    return (VT / sd).clip(upper=CAP)


def hmm_mult(feat, r, start_book, min_book):
    """Each day's multiplier from a walk-forward HMM on feat (rows by day), refitted every 30 days on all history up to the refit;
    states at each day's close from the forward filter; each state's multiplier = the book's Sharpe in that state so far (next-day
    returns weighted by the filtered probability) / its overall Sharpe, clipped to 0..1.5 (1 if the overall Sharpe is not positive)."""
    days = feat.index; nxt = r.shift(-1); mult = pd.Series(np.nan, index=days); fits = []
    refits = list(days[days >= start_book + pd.Timedelta(days=min_book)])[::REFIT]
    for i, d0 in enumerate(refits):
        d1 = refits[i + 1] if i + 1 < len(refits) else days[-1] + pd.Timedelta(days=1)
        model = GHMM().fit(feat.loc[:d0].to_numpy()); upto = feat[feat.index < d1]
        P = pd.DataFrame(model.filtered(upto.to_numpy()), index=upto.index)
        tr = P[(P.index >= start_book) & (P.index < d0)]; y = nxt.reindex(tr.index); ok = y.notna().to_numpy()
        yy, pp = y.to_numpy()[ok], tr.to_numpy()[ok]; tot = yy.mean() / yy.std() if len(yy) > 2 and yy.std() > 0 else 0.0; m = np.ones(K)
        if tot > 0:
            for k in range(K):
                w = pp[:, k]; mu = (w * yy).sum() / w.sum(); sd = np.sqrt((w * (yy - mu) ** 2).sum() / w.sum())
                m[k] = np.clip((mu / sd) / tot, 0.0, CAP) if sd > 0 else 1.0
        win = P[(P.index >= d0) & (P.index < d1)]; mult.loc[win.index] = win.to_numpy() @ m
        fits.append({"fit": str(d0.date()), "multipliers": [round(float(x), 2) for x in m], "state_sd_last_feature": [round(float(x), 4) for x in np.sqrt(model.var[0, :, -1])],
                     "share_of_training_days": [round(float(x), 2) for x in pp.mean(0)] if len(pp) else None})
    return mult, fits


def apply(r, e):
    """Exposure set at a day's close applies to the next day; changing it costs 10.4 bps on the change."""
    e = e.reindex(r.index).ffill().fillna(1.0); eff = e.shift(1).fillna(1.0)
    return eff * r - COST * eff.diff().abs().fillna(0.0), eff


def stats(x, eff=None):
    n = len(x); c = x.cumsum(); s = x.std()
    e = {"days": n, "net_pct_yr": round(float(x.mean()) * 36500, 1), "vol_pct_yr": round(float(s * np.sqrt(365)) * 100, 1),
         "sharpe": round(float(x.mean() / s * np.sqrt(365)), 2) if s > 0 else None, "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1),
         "maxdd_at_20pct_vol": round(float((c.cummax() - c).max()) * 100 * 0.20 / (s * np.sqrt(365)), 1) if s > 0 else None,
         "by_year": {int(y): round(float(v.sum()) * 100, 1) for y, v in x.groupby(x.index.year)}}
    if eff is not None:
        e["mean_exposure"] = round(float(eff.mean()), 2); e["resize_cost_pct_yr"] = round(float((COST * eff.diff().abs()).mean()) * 36500, 2)
    return e


def nwt(x, lag=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); xm = x - x.mean(); v = xm @ xm / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xm[k:] @ xm[:-k]) / n
    return round(float(x.mean() / np.sqrt(v / n)), 2) if v > 0 else None


def run(cfg_path, out):
    t0 = time.time(); S = pickle.load(open(SERIES, "rb"))
    norm = lambda s: pd.Series(s.to_numpy(float), index=pd.to_datetime(s.index).tz_localize(None).normalize() if getattr(pd.to_datetime(s.index), "tz", None) else pd.to_datetime(s.index).normalize())
    b1, b2 = norm(S["binance_2021_2024"]["top5"]), norm(S["binance_2024_2026"]["top5"])
    books = {"binance": pd.concat([b1[b1.index < b2.index[0]], b2]).sort_index(), "hyperliquid": norm(S["hyperliquid_2025_2026"]["top5"])}
    close = TM.daily(cfg_path, "binance")[0]["BTC"]; close.index = close.index - pd.Timedelta(days=1)          # labelled by the day it closes
    lr = np.log(close).diff(); rv = lr.rolling(7, min_periods=5).std() * np.sqrt(365)
    feat_m = pd.DataFrame({"ret": lr, "logvol": np.log(rv)}).dropna(); feat_m = feat_m[feat_m.index >= "2020-01-08"]
    log(f"books: { {k: (str(v.index[0].date()), str(v.index[-1].date()), len(v)) for k, v in books.items()} }; BTC features {feat_m.index[0].date()}..{feat_m.index[-1].date()} ({time.time() - t0:.0f}s)")
    res = {"protocol": "research/regime/protocol.json", "venues": {}}
    for venue, r in books.items():
        a, b = (pd.Timestamp(x) for x in WINDOWS[venue]); vt = voltarget(r); start = r.index[0]
        mm, sh_m = hmm_mult(feat_m[(feat_m.index <= r.index[-1])], r, start, 180)
        runs = {"BASE": (r, pd.Series(1.0, index=r.index)), "VOLTARGET": apply(r, vt),
                "HMM_MARKET": apply(r, (vt * mm.reindex(r.index)).clip(upper=CAP)), "HMM_MARKET_alone": apply(r, mm.reindex(r.index).clip(upper=CAP))}
        V = {"window": [str(a.date()), str((b - pd.Timedelta(days=1)).date())], "fits_market": sh_m[-3:]}
        if venue == "binance":
            fb = pd.DataFrame({"ret": r}).dropna(); mb, sh_b = hmm_mult(fb, r, start, 365)
            runs["HMM_BOOK"] = apply(r, (vt * mb.reindex(r.index)).clip(upper=CAP)); runs["HMM_BOOK_alone"] = apply(r, mb.reindex(r.index).clip(upper=CAP))
            V["fits_book"] = sh_b[-3:]
        W = {k: (x[(x.index >= a) & (x.index < b)], ef[(ef.index >= a) & (ef.index < b)]) for k, (x, ef) in runs.items()}
        V["runs"] = {k: stats(x, ef) for k, (x, ef) in W.items()}
        base_vt = W["VOLTARGET"][0]
        for k in [k for k in W if k.startswith("HMM_") and not k.endswith("_alone")]:
            x = W[k][0]; d = x * (base_vt.std() / x.std()) - base_vt
            V["runs"][k]["vs_voltarget"] = {"sharpe_diff": round(V["runs"][k]["sharpe"] - V["runs"]["VOLTARGET"]["sharpe"], 2), "t_equal_vol_nw5": nwt(d.to_numpy()),
                                            "maxdd_equal_vol_pct": round(float(((x * (base_vt.std() / x.std())).cumsum().cummax() - (x * (base_vt.std() / x.std())).cumsum()).max()) * 100, 1),
                                            "voltarget_maxdd_pct": V["runs"]["VOLTARGET"]["maxdd_pct"]}
        for k, e in V["runs"].items():
            log(f"{venue} {k}: net {e['net_pct_yr']}%/yr vol {e['vol_pct_yr']} sharpe {e['sharpe']} dd {e['maxdd_pct']} exposure {e.get('mean_exposure')} {e.get('vs_voltarget', '')}")
        res["venues"][venue] = V
    bn = res["venues"]["binance"]["runs"]; hl = res["venues"]["hyperliquid"]["runs"]
    ok = lambda e: bool(e["vs_voltarget"]["sharpe_diff"] > 0 and (e["vs_voltarget"]["t_equal_vol_nw5"] or 0) >= 2 and e["vs_voltarget"]["maxdd_equal_vol_pct"] <= e["vs_voltarget"]["voltarget_maxdd_pct"])
    res["verdict"] = {"HMM_MARKET": bool(ok(bn["HMM_MARKET"]) and (hl["HMM_MARKET"]["sharpe"] or -9) >= (hl["VOLTARGET"]["sharpe"] or -9)), "HMM_BOOK": ok(bn["HMM_BOOK"])}
    json.dump(res, open(os.path.join(out, "hmm.json"), "w"), indent=1, default=str); log(f"HMM DONE: {res['verdict']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        os.makedirs(os.path.expanduser(sys.argv[3]), exist_ok=True); run(sys.argv[2], os.path.expanduser(sys.argv[3]))
