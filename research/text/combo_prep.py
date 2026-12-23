"""combo_protocol.json: leave-one-year-out first-stage scores (news, price, joint, joint with jump weights, gated) and planted-signal checks. Usage: combo_prep.py EMBED_DIR PAIR_DIR"""
import glob, itertools, json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
torch.set_num_threads(4); E, O = map(os.path.expanduser, sys.argv[1:3]); D = f"{E}/bge_target"; H4, DAY, MIN = N.H4, N.DAY, F.MIN; ts = lambda x: pd.Timestamp(x).value; END = ts("2026-11-25"); YRS = [2021, 2022, 2023, 2024, 2025, 2026]; T0 = time.time()
R = pd.read_parquet(f"{D}/rows.parquet"); P = pd.read_parquet(f"{O}/pairs.parquet"); X = np.load(f"{D}/e.npy").astype(float); Z = pd.read_parquet(f"{D}/rich.parquet"); pub = R["pub"].to_numpy(); t = R.entry.to_numpy(); a = R.asset.to_numpy(); vol = R.vol.to_numpy(); assert (P["pub"].to_numpy() == pub).all()
uniq = lambda pat: {i for f in glob.glob(f"{N.RAW}/{pat}") for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()}; hip = {i.split(":")[-1] for i in uniq("hyperliquid_api/bars/4h/*.parquet") if i.startswith("hl:hip3:")}; main = {asset_of(i, {}) for i in uniq("hyperliquid_s3/bars/4h/*.parquet")}; stock = np.isin(a, list(hip - main - {"ANT", "BOT"})) & (pub >= ts("2025-06-01"))
# jump against BTC in every year (as tune.py)
pm = -(-pub // MIN) * MIN; own = (1 + P.react.to_numpy()) / (1 + P.after.to_numpy()) - 1; K = os.path.expanduser("~/algopipe-research/events/klines"); W = []
for d in np.unique(np.r_[(pm - 5 * MIN) // DAY, (pm + 3 * MIN) // DAY]):
    n = f"{pd.Timestamp(d * DAY):%Y-%m-%d}"; f = f"{N.RAW}/binance_archive/bars/1m/{n}.parquet"; g = f"{K}/BTCUSDT-{n}.parquet"
    if os.path.exists(f): x = pq.read_table(f, columns=["time", "instrument", "close"], filters=[("instrument", "=", "binance:perp:BTCUSDT")]).to_pandas(); W.append(pd.Series(x.close.to_numpy(float), index=x.time.to_numpy()))
    elif os.path.exists(g): x = pd.read_parquet(g); W.append(pd.Series(x.open.to_numpy(float), index=x.time.astype("datetime64[ns]").astype("int64")))
B = pd.concat(W); B = B[~B.index.duplicated()]; btc = B.reindex(pm + 3 * MIN).to_numpy() / B.reindex(pm - 5 * MIN).to_numpy() - 1; rq = (own - btc) / (vol * (8 / 240) ** .5)
# target from the next 4h close
b = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(C.index); g = np.arange(C.index[0], C.index[-1] + H4, H4); C, V = C.reindex(g), V.reindex(g); el = (V.rolling(42, min_periods=42).mean() * 6 >= 1e6) & C.notna(); fw = (C.shift(-6) / C - 1).clip(-.9, 3); mk = fw.where(el).mean(axis=1).to_numpy(); i0 = np.searchsorted(g, pub + 180 * 10**9); ci = C.columns.get_indexer(a); ok = i0 < len(g); y4 = np.full(len(R), np.nan); y4[ok] = np.clip((fw.to_numpy()[i0[ok], ci[ok]] - mk[i0[ok]]) / (vol[ok] * 6 ** .5), -4, 4)
y0 = np.clip(R.r_3_24h.to_numpy(float) / (vol * 6 ** .5), -4, 4); year = pd.to_datetime(t).year.to_numpy(); use = ~stock & (t < END) & np.isfinite(y0); wk = t // (7 * DAY); jump = np.nan_to_num(np.clip(rq, -12, 12)); big = np.abs(jump) >= 2
thin = R.filter(regex="^p_").drop(columns=["p_react"]); XP = np.hstack([thin.to_numpy(float), Z.drop(columns="mc").to_numpy(float), jump[:, None], np.abs(jump)[:, None]]); pn = list(thin.columns) + [c for c in Z if c != "mc"] + ["jump", "abs_jump"]
ST = pd.DataFrame({"jump": jump, "pre": R.p_pre, "r1d": R.p_rel6, "r7d": R.p_rel42, "fund": Z.x_fund_rel, "prem": Z.x_prem_1d, "tbi": Z.c_tbi_1d, "sptbi": Z.x_sp_imb_1d, "oi1d": Z.x_oi_1d, "ls": Z.x_ls_all, "oiadv": Z.x_oi_adv, "surge": R.p_surge, "vol": R.p_vol, "size": R.p_adv, "mvolr": Z.c_mkt_volr, "multi": R.multi.astype(float), "mx": np.load(f"{E}/audit_scores.npz")["mx"]})
def split(tr, seed): w = np.unique(wk[tr]); v = np.isin(wk[tr], np.random.default_rng(seed).choice(w, len(w) // 5, replace=False)); return tr[~v], tr[v]
def out_of(ys): o = use.copy(); [o.__iand__((t < ts(f"{y}-01-01") - 3 * DAY) | (t >= ts(f"{y + 1}-01-01") + 3 * DAY)) for y in ys]; return np.flatnonzero(o)
def scale(M, tr, c=5): mu, sd = np.nanmean(M[tr], 0), np.nanstd(M[tr], 0); return np.nan_to_num(np.clip((M - mu) / np.where(sd > 0, sd, 1), -c, c))
class Gated(torch.nn.Module):
    def __init__(s, nx, ns):
        super().__init__(); L = torch.nn; s.n = L.Sequential(L.Dropout(.3), L.Linear(nx, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 1)); s.g = L.Sequential(L.Linear(ns, 16), L.GELU(), L.Linear(16, 1)); s.p = L.Sequential(L.Dropout(.1), L.Linear(ns, 16), L.GELU(), L.Dropout(.3), L.Linear(16, 1))
    def forward(s, x, z): return (s.n(x) * torch.nn.functional.softplus(s.g(z)) + s.p(z))[:, 0]
class Joint(torch.nn.Module):                                              # fusion.net_fit's net for two blocks
    def __init__(s, nx, ns):
        super().__init__(); L = torch.nn; q = lambda k, d: L.Sequential(L.Dropout(d), L.Linear(k, 24), L.GELU(), L.Dropout(.3)); s.a, s.b = q(ns, .3), q(nx, .3); s.h = L.Sequential(L.Linear(48, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 1))
    def forward(s, x, z): return s.h(torch.cat([s.a(z), s.b(x)], 1))[:, 0]
def fit(kind, Xs, Zs, y, w, A, V_, tr, te, seeds=3, probe=False):
    T = lambda m: torch.tensor(np.asarray(m, np.float32)); x, z, yy, ww = T(Xs), T(Zs), T(y), T(w); pv, pt, pr = [], [], []
    def go(ix, ep, sd, val=None):
        torch.manual_seed(sd); m = kind(Xs.shape[1], Zs.shape[1]); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); G = torch.Generator().manual_seed(sd); ix = torch.tensor(ix); L = []
        for _ in range(ep):
            m.train(); q = ix[torch.randperm(len(ix), generator=G)]
            for k in range(0, len(q), 256): i = q[k:k + 256]; o.zero_grad(); (ww[i] * (m(x[i], z[i]) - yy[i]) ** 2).mean().backward(); o.step()
            if val is not None:
                m.eval()
                with torch.no_grad(): p = m(x[val], z[val]); L.append((float((ww[val] * (p - yy[val]) ** 2).mean()), p.numpy()))
        return m, L
    for sd in range(seeds):
        _, L = go(A, 12, sd, V_); e = int(np.argmin([l for l, _ in L])); pv.append(L[e][1]); m, _ = go(tr, e + 1, sd); m.eval()
        with torch.no_grad():
            pt.append(m(x[te], z[te]).numpy())
            if probe: pr.append((m(x[te], torch.zeros_like(z[te])).numpy(), m(torch.zeros_like(x[te]), z[te]).numpy()))
    pv, p = np.mean(pv, 0), np.mean(pt, 0); m, s = pv.mean(), pv.std() + 1e-9; return ((p - m) / s, [np.mean([q[k] for q in pr], 0) for k in (0, 1)] if probe else None)
S = {k: np.full(len(R), np.nan) for k in ("news", "price", "joint", "joint_jw", "gated", "joint_newspart", "joint_pricepart")}; S2 = {k: {} for k in ("news", "price")}
def lgb(M, y, tr, te, V_, A):
    f = lambda ix: N.lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": .5, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, N.lgb.Dataset(M[ix], y[ix]), 200); pv = f(A).predict(M[V_]); m = f(tr); return (m.predict(M[te]) - pv.mean()) / (pv.std() + 1e-9), m
def news(ys, rows_):
    tr = out_of(ys); A, V_ = split(tr, sum(ys)); Xs = (X - X[tr].mean(0)) / X[tr].std(); pv, p = F.net_fit(None, Xs, y0 - y0[tr].mean(), A, V_, tr, rows_); return (p - pv.mean()) / (pv.std() + 1e-9)
imp = 0
for Y in YRS:
    te = np.flatnonzero(year == Y); tr = out_of([Y]); A, V_ = split(tr, Y); y = np.nan_to_num(y0 - y0[tr].mean()); Xs = (X - X[tr].mean(0)) / X[tr].std(); Zs = scale(XP, tr); Gs = scale(np.c_[ST.to_numpy(float), np.abs(ST[["jump", "pre", "r1d", "fund", "prem", "tbi"]].to_numpy(float))], tr, 4); one = np.ones(len(y)); jw = np.where(big, 5., 1.)
    S["news"][te] = news([Y], te); S["price"][te], m = lgb(XP, y0, tr, te, V_, A); q = m.feature_importance("gain"); imp = imp + q / q.sum(); S["joint"][te], pr = fit(Joint, Xs, Zs, y, one, A, V_, tr, te, probe=True); S["joint_newspart"][te], S["joint_pricepart"][te] = pr; S["joint_jw"][te], _ = fit(Joint, Xs, Zs, y, jw, A, V_, tr, te); S["gated"][te], _ = fit(Gated, Xs, Gs, y, jw, A, V_, tr, te); print("year", Y, "done", round(time.time() - T0), "s", flush=True)
for A_, B_ in itertools.combinations(YRS, 2):
    rw = np.flatnonzero((year == A_) | (year == B_)); tr = out_of([A_, B_]); A, V_ = split(tr, A_ + B_); S2["news"][(A_, B_)] = s = np.full(len(R), np.nan); s[rw] = news([A_, B_], rw); S2["price"][(A_, B_)] = s = np.full(len(R), np.nan); s[rw], _ = lgb(XP, y0, tr, rw, V_, A); print("pair", A_, B_, round(time.time() - T0), "s", flush=True)
# planted signals: a random direction of the embedding, alone or switched by one market input, worth a correlation of 0.05
rg = np.random.default_rng(1); pl = {}; f = np.sign(scale(ST[["fund"]].to_numpy(float), np.flatnonzero(use))[:, 0] - .0)
for Y in (2023, 2025):
    te = np.flatnonzero((year == Y) & use); tr = out_of([Y]); A, V_ = split(tr, Y); Xs = (X - X[tr].mean(0)) / X[tr].std(); Zs = scale(XP, tr); v = Xs @ rg.standard_normal(768); v = (v - v[tr].mean()) / v[tr].std(); noise = np.zeros(len(y0)); noise[use] = rg.permutation(y0[use]); noise = (noise - noise[use].mean()) / noise[use].std()
    for nm, sig in (("plain news effect", v), ("news x funding sign", v * f)):
        yy = noise + .05 * sig; s, _ = fit(Joint, Xs, Zs, yy, np.ones(len(yy)), A, V_, tr, te); pl[f"{nm} {Y}"] = {"ic": round(float(np.corrcoef(s, yy[te])[0, 1]), 4), "correlation with the planted signal": round(float(np.corrcoef(s, sig[te])[0, 1]), 3)}; print(nm, Y, pl[f"{nm} {Y}"], flush=True)
np.savez(f"{E}/combo_scores.npz", y4=y4, y0=y0, jump=jump, stock=stock, year=year, use=use & np.isfinite(y4), **S, **{f"{k}_{A_}_{B_}": v for k in S2 for (A_, B_), v in S2[k].items()}); ST.to_parquet(f"{E}/combo_state.parquet"); json.dump({"planted": pl, "price_top_inputs": {pn[k]: round(float(v), 3) for k, v in sorted(enumerate(imp / 6), key=lambda x: -x[1])[:15]}}, open(f"{E}/combo_prep.json", "w"), indent=1); print(open(f"{E}/combo_prep.json").read(), "\nCOMBO PREP DONE")
