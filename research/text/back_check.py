"""Where the back_test.py result comes from: single coins, single days, coin groups (after the verdict). Usage: back_check.py EMBED_DIR PAIR_DIR"""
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
def score(lo, kind="net"):
    tr = np.flatnonzero((t >= lo) & (t < END) & np.isfinite(y0) & ~stock); y = y0 - y0[tr].mean(); Z = (X - X[tr].mean(0)) / X[tr].std(); te = np.flatnonzero(t < lo); cut = np.quantile(t[tr], .8); A, V = tr[t[tr] + DAY <= cut], tr[t[tr] > cut]; s = np.full(len(y), np.nan)
    if kind == "net": pv, p = F.net_fit(None, Z, y, A, V, tr, te)
    else: mu, ym, w = N.ridge(Z[A], y[A], N.LAM); l = min(N.LAM, key=lambda l: np.mean((y[V] - ym - (Z[V] - mu) @ w[l]) ** 2)); pv = (Z[V] - mu) @ w[l]; mu, ym, w = N.ridge(Z[tr], y[tr], [l]); p = (Z[te] - mu) @ w[l]
    s[te] = (p - pv.mean()) / (pv.std() + 1e-9); return s
b = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(C.index); g = np.arange(C.index[0], C.index[-1] + H4, H4); C, V = C.reindex(g), V.reindex(g); el = (V.rolling(42, min_periods=42).mean() * 6 >= 1e6) & C.notna(); r = C.pct_change(fill_method=None).clip(-.9, 3); mr = r.where(el.shift(1, fill_value=False)).mean(axis=1).to_numpy(); rr = np.nan_to_num(r.to_numpy() - mr[:, None]); sv = r.rolling(180, min_periods=36).std().to_numpy(); sv = np.where(sv > 0, sv, np.nan); ci = C.columns.get_indexer(a)
def book(s, lo, hi, lag=0, full=False):
    ok = np.isfinite(s) & (pub >= lo) & (pub < hi - 2 * DAY); i = np.searchsorted(g, pub[ok] + 180 * 10**9) + lag; c = ci[ok]; z = np.clip(s[ok], -2, 2); A = np.zeros((len(g) + 8, C.shape[1])); M = np.zeros_like(A)
    for sg, k in ((1, 0), (-1, 6)): np.add.at(A, (i + k, c), sg * z); np.add.at(M, (i + k, c), sg)
    A, M = np.cumsum(A, 0)[:len(g)], np.cumsum(M, 0)[:len(g)]; pos = np.where(M > .5, A / np.maximum(M, 1), 0) * np.nan_to_num(.01 / sv); gr = (pos[:-1] * rr[1:]).sum(1); dl = np.abs(np.diff(np.vstack([np.zeros(pos.shape[1]), pos]), axis=0))[:-1].sum(1); nt = pos.sum(1); cost = (6.5 * dl + 5 * np.abs(np.diff(np.r_[0, nt]))[:-1]) / 1e4; w = (g[1:] > lo) & (g[1:] <= hi); d = pd.DataFrame({"g": gr[w], "c": cost[w]}).groupby((g[1:][w] - 1) // DAY).sum(); n = d.g - d.c; k = .2 / (n.std() * 365 ** .5); o = {"posts": int(ok.sum()), "sharpe": round(float(n.mean() / n.std() * 365 ** .5), 2), "t": round(N.I4.nwt(n.to_numpy(), 3), 2), "gross": round(float(d.g.mean() * 36500 * k), 1), "cost": round(float(d.c.mean() * 36500 * k), 1), "net": round(float(n.mean() * 36500 * k), 1)}; return (o, n) if full else o
def ic(s, m): m = m & np.isfinite(s) & np.isfinite(y0); return round(float(pd.Series(s[m]).corr(pd.Series(y0[m]), method="spearman")), 4), int(m.sum())
J = lambda s, m=None: np.where(big & ~stock & (True if m is None else m), s, np.nan); s = score(Y24); S0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; T = pd.read_parquet(f"{E}/bge/posts.parquet"); po = pd.read_parquet(f"{E}/bge/rows.parquet").post.to_numpy(); kind = T.kind.fillna("none").astype(str).to_numpy()[po]
P1 = set(asset_of(i, {}) for f in sorted(glob.glob(f"{N.RAW}/binance_from_1m/bars/1h/*.parquet")) for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()); inp = np.isin(a, list(P1)); hl = R.on_hl.to_numpy()
def lead(nm, s, lo, hi):
    o, n = book(s, lo, hi, full=True); v = n.sort_values(); tot = n.sum(); f = lambda x: round(float(x.mean() / x.std() * 365 ** .5), 2); print(f"{nm}: {o}"); print("   best days:", {str(pd.Timestamp(int(k) * DAY).date()): round(float(x / tot), 2) for k, x in v.iloc[-5:][::-1].items()}, "(share of the total) | Sharpe without the best 3 days", f(v.iloc[:-3].sort_index()), "best 5", f(v.iloc[:-5].sort_index()), "| without the worst 3", f(v.iloc[3:].sort_index()))
    k = {c: book(np.where(a == c, np.nan, s), lo, hi)["sharpe"] for c in pd.Series(a[np.isfinite(s) & (pub >= lo) & (pub < hi)]).value_counts().index[:12]}; print("   Sharpe leaving out one coin:", k)
lead("2021-22", J(s), Y21, Y23); print("   without LUNA and UST-related coins:", book(J(s, ~np.isin(a, ["LUNA", "LUNC", "LUNA2", "UST", "USTC", "ANC", "MIR"])), Y21, Y23)); print("   most common coins:", pd.Series(a[np.isfinite(J(s)) & (pub >= Y21) & (pub < Y23)]).value_counts().head(8).to_dict(), "| kinds:", pd.Series(kind[np.isfinite(J(s)) & (pub >= Y21) & (pub < Y23)]).value_counts().head(5).to_dict())
lead("2024-26", J(S0), Y24, END)
for nm, m in (("coins of the 1-minute panel (what the audit used)", inp), ("coins outside it", ~inp), ("coins on Hyperliquid at the time", hl), ("Hyperliquid, no delistings", hl & (kind != "delist")), ("not on Hyperliquid", ~hl)): print(f"2024-26, {nm}: {book(J(S0, m), Y24, END)}")
adv = np.exp(R.p_adv.to_numpy()); med = pd.Series(adv).groupby(pd.to_datetime(pub).year).transform("median").to_numpy()
for nm, m in (("larger half by volume", adv >= med), ("smaller half", adv < med)): print(f"2021-22, {nm}: {book(J(s, m), Y21, Y23)} | 2024-26: {book(J(S0, m), Y24, END)}")
for c in (15, 25): 
    f = lambda q, lo, hi: (lambda o: {"cost_now": o["cost"], f"sharpe_if_coin_costs_{c}_bps": round((o["gross"] - o["cost"] * c / 6.5) / 20, 2)})(book(q, lo, hi)); print("dearer trading:", f(J(s), Y21, Y23), f(J(S0, hl), Y24, END))
print("CHECK DONE")
