"""tune_protocol.json: do other settings beat the current ones on years they were not chosen on? Usage: tune.py EMBED_DIR PAIR_DIR"""
import glob, json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
E, O = map(os.path.expanduser, sys.argv[1:3]); D = f"{E}/bge_target"; H4, DAY, MIN = N.H4, N.DAY, F.MIN; ts = lambda x: pd.Timestamp(x).value; Y21, Y22, Y23, Y24, END = map(ts, ("2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2026-11-25"))
R = pd.read_parquet(f"{D}/rows.parquet"); P = pd.read_parquet(f"{O}/pairs.parquet"); X = np.load(f"{D}/e.npy").astype(float); pub = R["pub"].to_numpy(); t = R.entry.to_numpy(); a = R.asset.to_numpy(); vol = R.vol.to_numpy(); assert (P["pub"].to_numpy() == pub).all() and (P.asset.to_numpy() == a).all()
hip = set().union(*[{i.split(":")[-1] for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist() if i.startswith("hl:hip3:")} for f in glob.glob(f"{N.RAW}/hyperliquid_api/bars/4h/*.parquet")]); main = {asset_of(i, {}) for f in glob.glob(f"{N.RAW}/hyperliquid_s3/bars/4h/*.parquet") for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()}; stock = np.isin(a, list(hip - main - {"ANT", "BOT"})) & (pub >= ts("2025-06-01"))
# reaction: 5 min before to 3 min after, against BTC
pm = -(-pub // MIN) * MIN; own = (1 + P.react.to_numpy()) / (1 + P.after.to_numpy()) - 1; K = os.path.expanduser("~/algopipe-research/events/klines"); W = []
for d in np.unique(np.r_[(pm - 5 * MIN) // DAY, (pm + 3 * MIN) // DAY]):
    n = f"{pd.Timestamp(d * DAY):%Y-%m-%d}"; f = f"{N.RAW}/binance_archive/bars/1m/{n}.parquet"; g = f"{K}/BTCUSDT-{n}.parquet"
    if os.path.exists(f): x = pq.read_table(f, columns=["time", "instrument", "close"], filters=[("instrument", "=", "binance:perp:BTCUSDT")]).to_pandas(); W.append(pd.Series(x.close.to_numpy(float), index=x.time.to_numpy()))
    elif os.path.exists(g): x = pd.read_parquet(g); W.append(pd.Series(x.open.to_numpy(float), index=x.time.astype("datetime64[ns]").astype("int64")))
B = pd.concat(W); B = B[~B.index.duplicated()]; btc = B.reindex(pm + 3 * MIN).to_numpy() / B.reindex(pm - 5 * MIN).to_numpy() - 1; rq = (own - btc) / (vol * (8 / 240) ** .5); ref = R.p_react.to_numpy(float); q = (pub >= Y23) & np.isfinite(rq); print("reaction against BTC vs against the panel, 2023-26: correlation", round(np.corrcoef(np.clip(rq[q], -12, 12), ref[q])[0, 1], 3), "| over 2x in both", round((np.abs(rq[q]) >= 2)[np.abs(ref[q]) >= 2].mean(), 2)); big = np.abs(rq) >= 2
yr = pd.to_datetime(pub).year; print("posts x coins over 2x by year:", pd.Series(yr[big & ~stock]).value_counts().sort_index().to_dict(), "| missing reaction by year:", pd.Series(yr[~np.isfinite(rq)]).value_counts().sort_index().to_dict(), flush=True)
raw = R.r_3_24h.to_numpy(float); y0 = np.clip(raw / (vol * 6 ** .5), -4, 4)
b = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(C.index); g = np.arange(C.index[0], C.index[-1] + H4, H4); C, V = C.reindex(g), V.reindex(g); el = (V.rolling(42, min_periods=42).mean() * 6 >= 1e6) & C.notna(); r = C.pct_change(fill_method=None).clip(-.9, 3); mr = r.where(el.shift(1, fill_value=False)).mean(axis=1).to_numpy(); rr = np.nan_to_num(r.to_numpy() - mr[:, None]); sv = r.rolling(180, min_periods=36).std().to_numpy(); sv = np.where(sv > 0, sv, np.nan); ci = C.columns.get_indexer(a)
import itertools
r72 = R.r_3_72h.to_numpy(float); y72 = np.clip(r72 / (vol * 18 ** .5), -4, 4); year = pd.to_datetime(t).year.to_numpy(); YRS = [2021, 2022, 2023, 2024, 2025, 2026]; mx = np.load(f"{E}/audit_scores.npz")["mx"]; adv = np.exp(R.p_adv.to_numpy()); jz = np.nan_to_num(np.clip(rq, -8, 8)); wk = t // (7 * DAY)
S = {m: np.full(len(t), np.nan) for m in ("net", "ridge", "ridge72", "ridgejump", "gated")}
for Y in YRS:
    lo, hi = ts(f"{Y}-01-01"), min(ts(f"{Y + 1}-01-01"), END); te = np.flatnonzero((t >= lo) & (t < hi)); out = ((t < lo - 3 * DAY) | (t >= hi + 3 * DAY)) & (t < END) & ~stock; rg = np.random.default_rng(Y); wv = np.isin(wk, rg.choice(np.unique(wk), len(np.unique(wk)) // 5, replace=False))
    for m in S:
        yy = y72 if m == "ridge72" else y0; tr = np.flatnonzero(out & np.isfinite(yy)); A, V_ = tr[~wv[tr]], tr[wv[tr]]; y = yy - yy[tr].mean(); Z = (X - X[tr].mean(0)) / X[tr].std()
        if m == "net": pv, p = F.net_fit(None, Z, y, A, V_, tr, te)
        elif m == "gated":
            pc = np.linalg.eigh(np.cov(Z[tr].T))[1][:, ::-1][:, :32]; Q = np.c_[Z @ pc, jz, np.abs(jz)]; f = lambda ix: N.lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": .7, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, N.lgb.Dataset(Q[ix], y[ix], weight=np.where(big[ix], 5., 1.)), 200); pv, p = f(A).predict(Q[V_]), f(tr).predict(Q[te])
        else:
            w = np.where(big, 5., 1.) if m == "ridgejump" else np.ones(len(y))
            def rf(ix, L): k = np.sqrt(w[ix] / w[ix].mean()); mu = np.average(Z[ix], axis=0, weights=w[ix]); ym = np.average(y[ix], weights=w[ix]); U = (Z[ix] - mu) * k[:, None]; e, B_ = np.linalg.eigh(U.T @ U); c = B_.T @ (U.T @ ((y[ix] - ym) * k)); return mu, ym, {l: B_ @ (c / (e + l)) for l in L}
            mu, ym, W = rf(A, N.LAM); l = min(N.LAM, key=lambda l: np.average((y[V_] - ym - (Z[V_] - mu) @ W[l]) ** 2, weights=w[V_])); pv = (Z[V_] - mu) @ W[l]; mu, ym, W = rf(tr, [l]); p = (Z[te] - mu) @ W[l]
        S[m][te] = (p - pv.mean()) / (pv.std() + 1e-9)
    print("scored", Y, flush=True)
use = (np.abs(rq) >= 1.5) & ~stock & (t >= ts("2021-01-01")) & (t < END); cols, cx = np.unique(ci[use], return_inverse=True); cxa = np.full(len(t), -1); cxa[use] = cx; rs_, sv_ = rr[:, cols], np.nan_to_num(.01 / sv[:, cols]); i0 = np.searchsorted(g, pub + 180 * 10**9); dayi = (g[1:] - 1) // DAY; w0 = (g[1:] > ts("2021-01-01")) & (g[1:] <= END); days = np.unique(dayi[w0]); T_ = len(g)
def daily(cfg, cost=10., extra=None):
    m, j, hd, sz, sk, mv = cfg; s = S[m]; ok = use & np.isfinite(s) & (np.abs(rq) >= j) & (adv >= mv) & (~sk | (mx < .8)) & (True if extra is None else extra); z = np.clip(s, -2, 2) if sz != "sign" else np.sign(s)
    if sz == "strong": ok = ok & (np.abs(s) >= 1)
    ix = np.flatnonzero(ok); k = hd // 4; A = np.zeros((T_ + 20, len(cols)), np.float32); M = np.zeros_like(A)
    for sg, q in ((1, 0), (-1, k)): np.add.at(A, (i0[ix] + q, cxa[ix]), sg * z[ix]); np.add.at(M, (i0[ix] + q, cxa[ix]), sg)
    A, M = np.cumsum(A, 0)[:T_], np.cumsum(M, 0)[:T_]; pos = np.where(M > .5, A / np.maximum(M, 1), 0) * sv_; gr = (pos[:-1] * rs_[1:]).sum(1); dl = np.abs(np.diff(pos, axis=0, prepend=0))[:-1].sum(1); nt = pos.sum(1); n = gr - (cost * dl + 5 * np.abs(np.diff(nt, prepend=0))[:-1]) / 1e4; return np.bincount(dayi[w0] - days[0], n[w0], minlength=len(days))
GR = {"model": list(S), "jump": [1.5, 2, 3], "hold": [12, 24, 48], "sizing": ["linear", "sign", "strong"], "skip": [False, True], "volume": [1e6, 5e6, 2e7]}; CF = list(itertools.product(*GR.values())); print("combinations", len(CF), flush=True); M_ = np.stack([daily(c) for c in CF]); yd = pd.to_datetime(days * DAY).year.to_numpy(); sh = lambda x: x.mean(-1) / (x.std(-1) + 1e-12) * 365 ** .5; CUR = ("net", 2, 24, "linear", False, 1e6); ic_ = CF.index(CUR)
def main_eff(mask):
    v = sh(M_[:, mask]); pick = []; tab = {}
    for k, (nm, L) in enumerate(GR.items()): q = [float(np.mean([v[i] for i, c in enumerate(CF) if c[k] == l])) for l in L]; tab[nm] = dict(zip(map(str, L), np.round(q, 2))); pick.append(L[int(np.argmax(q))])
    return tuple(pick), tab, v
eq = lambda a, b: round(N.I4.nwt(a / a.std() - b / b.std(), 3), 2); tj, bj = np.zeros(len(days)), np.zeros(len(days)); D3 = lambda x: {int(Y): round(float(sh(x[yd == Y])), 2) for Y in YRS}
for Y in YRS: p, _, v = main_eff(yd != Y); q = yd == Y; tj[q] = M_[CF.index(p)][q]; b_ = int(np.argmax(v)); bj[q] = M_[b_][q]; print(Y, "chosen on the other years:", p, "-> this year", round(float(sh(M_[CF.index(p)][q])), 2), "| current", round(float(sh(M_[ic_][q])), 2), "| best single combination elsewhere:", CF[b_], round(float(v[b_]), 2), "-> this year", round(float(sh(M_[b_][q])), 2), flush=True)
cur = M_[ic_]; fin_, tab, v = main_eff(np.ones(len(days), bool)); st = lambda x: {"sharpe": round(float(sh(x)), 2), "t": round(N.I4.nwt(x, 3), 2)}; res = {"current": st(cur) | {"by_year": D3(cur)}, "tuned, scored on left-out years": st(tj) | {"by_year": D3(tj)}, "paired_t": eq(tj, cur), "best single combination, scored on left-out years": st(bj), "best in hindsight": (CF[int(np.argmax(v))], round(float(v.max()), 2)), "share of combinations with a positive Sharpe": round(float((v > 0).mean()), 2), "median combination": round(float(np.median(v)), 2), "settings main effects choose on all years": fin_, "their Sharpe in hindsight": st(M_[CF.index(fin_)]) | {"by_year": D3(M_[CF.index(fin_)])}, "main effects": tab}
res["verdict"] = "ADOPT" if res["tuned, scored on left-out years"]["sharpe"] > res["current"]["sharpe"] and res["paired_t"] >= 1.65 else "KEEP CURRENT"
hl = R.on_hl.to_numpy(); q24 = yd >= 2024; res["Hyperliquid 2024-26"] = {nm: {f"{c} bps": st(daily(cf, c, hl)[q24]) for c in (6.5, 10.)} for nm, cf in (("current", CUR), ("main effects", fin_))}; res["6.5 bps, all years"] = {nm: st(daily(cf, 6.5)) for nm, cf in (("current", CUR), ("main effects", fin_))}
[print(k, x) for k, x in res.items()]; json.dump(res, open(f"{E}/tune.json", "w"), indent=1, default=str); np.savez(f"{E}/tune_daily.npz", M=M_.astype(np.float32), days=days); print("TUNE DONE")
