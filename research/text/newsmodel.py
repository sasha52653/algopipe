"""A separate model on news embeddings (news_protocol.json, frozen before any fit). Usage: newsmodel.py EMBED_DIR OUT.json"""
import glob, json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import lightgbm as lgb
from bt.data.panel import asset_of
import improve4 as I4
RAW = os.path.expanduser("~/algopipe-research/btstore/snapshots/research-20261212-spot/raw"); H4 = 4 * 3600 * 10**9; DAY = 6 * H4
W0, MID, END = (pd.Timestamp(x).value for x in ("2023-01-01", "2025-01-01", "2026-11-25")); HB = {"4h": 1, "24h": 6, "72h": 18}; LAM = [10., 100., 1e3, 1e4, 1e5]; Q = 90 * DAY


def panel(pat, vol):
    d = pd.concat([pq.read_table(f, columns=["time", "instrument", "close", vol]).to_pandas() for f in sorted(glob.glob(f"{RAW}/{pat}"))]); d = d[~d.instrument.str.contains("BUSD|USDC$|_")]
    d["time"] = pd.to_datetime(d.time, utc=True).astype("int64") if d.time.dtype != np.int64 else d.time
    if d.time.iloc[0] < 10**17: raise ValueError("time unit")
    d["asset"] = [m[i] for m in [{i: asset_of(i, {}) for i in d.instrument.unique()}] for i in d.instrument]; return d.drop_duplicates(["time", "asset"], keep="last")


def ridge(X, y, lams):
    mu, ym = X.mean(0), y.mean(); w, V = np.linalg.eigh((X - mu).T @ (X - mu)); b = V.T @ ((X - mu).T @ (y - ym)); return mu, ym, {l: V @ (b / (w + l)) for l in lams}


def wf(X, t, tend, y, gbm=False):
    """Walk-forward scores, standardised by the scores on the last 20% of training (from a fit without it), and that window's 20/80 cuts."""
    s = np.full(len(y), np.nan); lo, hi = s.copy(), s.copy(); pick = []
    for a in range(W0, END, Q):
        tr = np.flatnonzero((tend <= a) & np.isfinite(y)); te = np.flatnonzero((t >= a) & (t < min(a + Q, END)))
        if len(tr) < 300 or not len(te): continue
        cut = np.quantile(t[tr], 0.8); A, B = tr[tend[tr] <= cut], tr[t[tr] > cut]
        if gbm:
            fit = lambda ix: lgb.train({"objective": "l2", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, lgb.Dataset(X[ix], y[ix]), 200)
            pv, p = fit(A).predict(X[B]), fit(tr).predict(X[te])
        else:
            mu, ym, W = ridge(X[A], y[A], LAM); l = min(LAM, key=lambda l: np.mean((y[B] - ym - (X[B] - mu) @ W[l]) ** 2)); pv = (X[B] - mu) @ W[l]; pick.append(l)
            mu, ym, W = ridge(X[tr], y[tr], [l]); p = (X[te] - mu) @ W[l]
        m, sd = pv.mean(), pv.std() + 1e-12; s[te] = (p - m) / sd; q = (np.quantile(pv, [.2, .8]) - m) / sd; lo[te], hi[te] = q
    return s, lo, hi, pick


def byday(v, t):
    ok = np.isfinite(v); g = pd.Series(v[ok]).groupby(t[ok] // DAY).mean(); return g, round(I4.nwt(g.to_numpy(), 3), 2) if len(g) > 20 else None


def main(E_dir, out):
    d = pd.read_parquet(f"{E_dir}/all.parquet"); E = np.load(f"{E_dir}/all.npy"); av = d.published.astype("datetime64[ns]").astype("int64").to_numpy() + 300 * 10**9; res = {}
    b = panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); grid = np.arange(C.index[0], C.index[-1] + H4, H4); C = C.reindex(grid); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(grid)
    m1 = pd.read_parquet(f"{RAW}/binance_archive/bars/1m/2024-06-05.parquet", columns=["time", "instrument", "close"]); m1 = m1[m1.instrument == "binance:perp:BTCUSDT"]; T0 = pd.Timestamp("2024-06-05 12:00").value; mt = m1.time if m1.time.dtype == np.int64 else pd.to_datetime(m1.time, utc=True).astype("int64")
    print("bar label check (4h close at T, 1m close at T):", C.at[T0, "BTC"], m1.close[mt == T0].tolist()); assert abs(C.at[T0, "BTC"] / m1.close[mt == T0].iloc[0] - 1) < 5e-4
    r = np.log(C).diff(); sig = r.rolling(180, min_periods=36).std(); elig = (V.rolling(42, min_periods=42).mean() * 6 >= 1e6) & C.notna()
    h = panel("hyperliquid_s3/bars/4h/*.parquet", "volume"); HL = (h[h.volume > 0].pivot(index="time", columns="asset", values="volume").reindex(index=grid, columns=C.columns).notna()).rolling(6, min_periods=1).max() > 0
    fw = {k: C.shift(-n) / C - 1 for k, n in HB.items()}; mk = {k: f.where(elig).clip(-.9, 3).mean(axis=1) for k, f in fw.items()}
    # A: coin model
    n = d.coins.str.len(); x = d[n.between(1, 5)].coins.explode(); ri = x.index.to_numpy(); co = x.to_numpy(); ti = np.searchsorted(grid, av[ri]); ci = C.columns.get_indexer(co); ok = (ci >= 0) & (ti < len(grid) - 1) & (co != "BTC"); ri, ti, ci = ri[ok], ti[ok], ci[ok]
    ok = elig.to_numpy()[ti, ci] & (sig.to_numpy()[ti, ci] > 0); ri, ti, ci = ri[ok], ti[ok], ci[ok]; t = grid[ti]; X = E[ri]; on = HL.to_numpy()[ti, ci]; vol = sig.to_numpy()[ti, ci]
    past = {k: (C / C.shift(k)).to_numpy()[ti, ci] - 1 for k in (6, 42)}; print("rows", len(t), "test rows", int((t >= W0).sum()), "on HL", int(on[t >= W0].sum()), pd.Series(C.columns[ci]).value_counts().head(6).to_dict(), flush=True)
    raw = {k: fw[k].to_numpy()[ti, ci] - mk[k].to_numpy()[ti] for k in HB}; Y = {k: np.clip(raw[k] / (vol * HB[k] ** .5), -4, 4) for k in HB}
    Y = {k: v - np.nanmean(v[t < W0]) for k, v in Y.items()}; pc = np.linalg.eigh(np.cov(X[t < W0].T))[1][:, ::-1][:, :32]; Xp = (X - X[t < W0].mean(0)) @ pc
    def judge(s, lo, hi, k):
        y = Y[k]; g, tt = byday(np.clip(s, -4, 4) * y, t); te = np.isfinite(s) & np.isfinite(y); f = pd.DataFrame({"s": s, "y": y, "a": past[6], "b": past[42]})[te].rank(); R = np.c_[np.ones(len(f)), f.a.fillna(f.a.mean()), f.b.fillna(f.b.mean())]
        rs = lambda v: v - R @ np.linalg.lstsq(R, v, rcond=None)[0]; o = {"n": int(te.sum()), "ic": round(f.s.corr(f.y), 4), "ic_after_momentum": round(np.corrcoef(rs(f.s.to_numpy()), rs(f.y.to_numpy()))[0, 1], 4), "stat": round(float(g.mean()), 4), "stat_t": tt}
        o["stat_halves"] = [round(float(v.mean()), 4) for v in (g[g.index < MID // DAY], g[g.index >= MID // DAY])]
        q = pd.DataFrame({"t": t, "c": ci, "s": s, "lo": lo, "hi": hi, "r": raw[k], "on": on})[te].groupby(["t", "c"]).mean().reset_index(); p = np.where(q.s > q.hi, 1, np.where(q.s < q.lo, -1, 0)); z = q[p != 0].assign(p=p[p != 0]); z["net"] = z.p * z.r - .004
        for lab, u in (("all", z), ("first_half", z[z.t < MID]), ("second_half", z[z.t >= MID]), ("hl", z[z.on > .5]), ("long", z[z.p > 0]), ("short", z[z.p < 0])):
            gg, zt = byday(u.net.to_numpy(), u.t.to_numpy()); o[f"trade_{lab}"] = {"n": len(u), "net_bps": round(float(u.net.mean() * 1e4), 1), "gross_bps": round(float(u.net.mean() * 1e4 + 40), 1), "t": zt, "win": round(float((u.net > 0).mean()), 3)}
        return o
    for k in HB:
        te = t + HB[k] * H4
        for nm, XX, gb in (("ridge", X, False), ("lightgbm", Xp, True)):
            s, lo, hi, pick = wf(XX, t, te, Y[k], gb); res[f"A_{nm}_{k}"] = judge(s, lo, hi, k) | {"penalties": pick}; print(nm, k, json.dumps(res[f"A_{nm}_{k}"]), flush=True)
            if nm == "ridge" and k == "24h": np.save(f"{E_dir}/newsmodel_scores.npy", np.c_[t, ci, s])
    rg = np.random.default_rng(0); mon = d.published.dt.to_period("M").astype(str).to_numpy(); nul = []
    for _ in range(40):
        pm = np.arange(len(d))
        for v in pd.Series(np.arange(len(d))).groupby(mon).indices.values(): pm[v] = rg.permutation(v)
        s, *_ = wf(E[pm][ri], t, t + DAY, Y["24h"]); nul.append(float(byday(np.clip(s, -4, 4) * Y["24h"], t)[0].mean()))
    a = res["A_ridge_24h"]; p = float(np.mean(np.array(nul) >= a["stat"])); a |= {"placebo_p": p, "placebo_q95": round(float(np.quantile(nul, .95)), 4)}
    c = [a["stat_t"] >= 2 and min(a["stat_halves"]) > 0, a["trade_all"]["net_bps"] > 0 and a["trade_all"]["t"] >= 2, a["stat"] > np.quantile(nul, .95), a["trade_hl"]["net_bps"] > 0]; res["A_verdict"] = {"checks": [bool(v) for v in c], "result": "PASS" if all(c) else "FAIL"}
    # B: market model
    dd = np.arange(pd.Timestamp("2021-01-02").value, END, DAY); j = np.searchsorted(av, dd, side="right"); i0 = np.searchsorted(av, dd - DAY, side="right"); cs = np.vstack([np.zeros(384), np.cumsum(E.astype(float), 0)]); good = j - i0 >= 5; dd, i0, j = dd[good], i0[good], j[good]
    M = (cs[j] - cs[i0]) / (j - i0)[:, None]; gi = pd.Index(grid).get_indexer(dd); br = fw["24h"]["BTC"].to_numpy()[gi]; yb = np.clip(br / (sig["BTC"].to_numpy()[gi] * 6 ** .5), -4, 4); s, _, _, pick = wf(M, dd, dd + DAY, yb); te = np.isfinite(s) & np.isfinite(br)
    pos = np.sign(s[te]); net = pos * br[te] - .001 * np.abs(np.diff(np.r_[0, pos])); dt = dd[te]; B = {"days": int(te.sum()), "ic": round(pd.Series(s[te]).corr(pd.Series(br[te]), method="spearman"), 4), "net_pct_yr": round(net.mean() * 36500, 1), "t": round(I4.nwt(net, 3), 2), "halves_pct_yr": [round(net[u].mean() * 36500, 1) for u in (dt < MID, dt >= MID)], "share_long": round(float((pos > 0).mean()), 2), "buy_hold_pct_yr": round(br[te].mean() * 36500, 1), "penalties": pick}
    B["result"] = "PASS" if B["t"] >= 2 and min(B["halves_pct_yr"]) > 0 else "FAIL"; res["B_market"] = B; print("B", B); print("A", a, res["A_verdict"]); json.dump(res, open(out, "w"), indent=1, default=float); print("NEWS DONE")


if __name__ == "__main__":
    main(*map(os.path.expanduser, sys.argv[1:3]))
