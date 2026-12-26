"""age_protocol.json. Usage: age.py EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/why.py").read(); E_ = sys.argv[1]; sys.argv = ["x", "none", E_]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(f"{here}/why.py")))
import pyarrow.parquet as pq, newsmodel as N; from bt.data.panel import asset_of; from concurrent.futures import ThreadPoolExecutor
D, n0 = data(); n = len(D); bad = np.load(f"{OUT}/strong.npz")["bad"]; sc = np.load(f"{OUT}/strong.npz")["both"]; X_ = np.vstack([np.load(f"{E}/bge_target/e.npy"), np.load(f"{OUT}/e.npy")]).astype(np.float32); assert len(X_) == n; X_ /= np.linalg.norm(X_, axis=1, keepdims=True); MIN = 60 * 10**9; pub = D["pub"].to_numpy(); pm = -(-pub // MIN) * MIN; a = D.asset.to_numpy(); late = (pub >= W0) & (pub < END) & ~bad
PP = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet")); R1 = pd.read_parquet(f"{OUT}/rows.parquet"); txt = np.r_[PP.text.to_numpy(), R1.text.to_numpy()].astype(str); srcs = np.r_[PP.source.to_numpy().astype(str) if "source" in PP else np.full(n0, "present"), R1.source.to_numpy().astype(str)]


def stories(thr, win=2 * DAY):
    first = np.arange(n); link = np.full(n, -1); sim = np.zeros(n)
    for _, ix in pd.Series(np.flatnonzero(~bad)).groupby(a[~bad]):
        ix = ix.to_numpy(); ix = ix[np.argsort(pub[ix], kind="stable")]; pp = pub[ix]; lo = np.searchsorted(pp, pp - win)
        for k in range(1, len(ix)):
            if lo[k] < k:
                s = X_[ix[lo[k]:k]] @ X_[ix[k]]; j = int(np.argmax(s))
                if s[j] >= thr: first[ix[k]] = first[ix[lo[k] + j]]; link[ix[k]] = ix[lo[k] + j]; sim[ix[k]] = s[j]
    return first, link, sim


off = [-60, 0, 5, 60, 240]; P = np.full((n, len(off)), np.nan); B = P.copy()
def one(d):
    ix = np.flatnonzero(late & (pm // DAY == d)); o = []
    for q in (d - 1, d, d + 1):
        f = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(int(q) * DAY):%Y-%m-%d}.parquet"
        if os.path.exists(f): z = pq.read_table(f, columns=["time", "instrument", "close"]).to_pandas(); z = z[(z.time >= d * DAY - 70 * MIN) & (z.time <= (d + 1) * DAY + 250 * MIN)]; z["asset"] = z.instrument.map({i: asset_of(i, {}) for i in z.instrument.unique()}); o.append(z[z.asset.isin(set(a[ix]) | {"BTC"})])
    if not o or not len(ix): return
    z = pd.concat(o).drop_duplicates(["time", "asset"]).pivot(index="time", columns="asset", values="close")
    for k, m in enumerate(off): t = pm[ix] + m * MIN; r = z.index.get_indexer(t); c = z.columns.get_indexer(a[ix]); g = (r >= 0) & (c >= 0); P[ix[g], k] = z.to_numpy()[r[g], c[g]]; h = r >= 0; B[ix[h], k] = z["BTC"].to_numpy()[r[h]]
with ThreadPoolExecutor(4) as ex: list(ex.map(one, np.unique(pm[late] // DAY)))
mv = lambda p1, b1, p0, b0: np.clip((p1 / p0 - 1) - np.where(a == "BTC", 0, b1 / b0 - 1), -.2, .2) * 1e4; vol = D.vol.to_numpy(); y24 = np.clip(D.y.to_numpy() * vol * 6 ** .5, -.2, .2) * 1e4; ok = late & np.isfinite(sc); s = np.where(np.abs(sc) >= np.nanquantile(np.abs(sc[ok]), .8), np.sign(sc), 0); day = pub // DAY; print("posts", int(late.sum()), "scored", int(ok.sum()), "with Binance minutes", int((ok & np.isfinite(P).all(1)).sum()), "| strongest fifth", int((ok & (s != 0)).sum()), flush=True)
def cell(v, m):
    m = m & np.isfinite(v); g = pd.Series(s[m] * v[m]).groupby(day[m]).mean(); return f"{(s[m] * v[m]).mean():+7.1f} ({g.mean() / g.std() * len(g) ** .5:+.1f})" if m.sum() > 30 else "      -      "
LAB = ("first report", "up to 5 min", "5 to 60 min", "1 to 4 h", "over 4 h"); res = {}
for thr in (.85, .80, .90):
    first, link, sim = stories(thr); age = (pub - pub[first]) / MIN; bk = np.digitize(age, [1e-9, 5, 60, 240]); nst = pd.Series(first[late]).nunique(); print(f"\n== posts alike at {thr} or more are one story: {nst} stories in {int(late.sum())} posts; shares by age", [round(float((bk[late] == k).mean()), 3) for k in range(5)], flush=True)
    wf = np.where(first != np.arange(n), mv(P[:, 1], B[:, 1], P[first, 1], B[first, 1]), np.nan)
    print(f"  {'age since the first report':27s} {'posts':>6s} {'rank corr 24h (t)':>18s} {'traded':>6s} | bps in the score direction (day t): {'hour before':>13s} {'0 to 5 min':>13s} {'5 to 60 min':>13s} {'1 to 4 h':>13s} {'book 24 h':>13s} {'first report to here':>20s}")
    for k in range(5):
        m = ok & (bk == k); t = m & (s != 0); st = stat(rankprod(sc, D, m)); print(f"  {LAB[k]:27s} {int(m.sum()):6d} {st[0]:9.3f} ({st[1]:+.1f}) {int(t.sum()):9d} | {'':36s} {cell(mv(P[:, 1], B[:, 1], P[:, 0], B[:, 0]), t):>13s} {cell(mv(P[:, 2], B[:, 2], P[:, 1], B[:, 1]), t):>13s} {cell(mv(P[:, 3], B[:, 3], P[:, 2], B[:, 2]), t):>13s} {cell(mv(P[:, 4], B[:, 4], P[:, 3], B[:, 3]), t):>13s} {cell(y24, t):>13s} {cell(wf, t):>20s}", flush=True)
    A_, B_ = ok & (s != 0) & (bk == 0) & np.isfinite(y24), ok & (s != 0) & (bk >= 3) & np.isfinite(y24); ga, gb = pd.Series(s[A_] * y24[A_]).groupby(day[A_]).mean(), pd.Series(s[B_] * y24[B_]).groupby(day[B_]).mean(); d = ga.mean() - gb.mean(); t = d / (ga.var() / len(ga) + gb.var() / len(gb)) ** .5; print(f"  first reports against repeats of an hour or more, book 24 h: {(s[A_] * y24[A_]).mean():+.1f} against {(s[B_] * y24[B_]).mean():+.1f} bps, t {t:+.1f} ->", "MATTERS" if abs(t) >= 2 else "NO PROVEN DIFFERENCE"); res[thr] = (first, link, sim, bk)
    for lab, mm in (("without ETH and BTC", ~np.isin(a, ["ETH", "BTC"])), ("without posts naming Upbit or Bithumb", ~pd.Series(txt).str.lower().str.contains("upbit|bithumb").to_numpy())):
        print(f"    {lab}: book 24 h by age", [cell(y24, ok & (s != 0) & (bk == k) & mm).strip() for k in range(5)])
first, link, sim, bk = res[.85]; q = pd.DataFrame({"st": first[late], "src": srcs[late], "lag": ((pub - pub[first]) / MIN)[late], "isfirst": (first == np.arange(n))[late]}); multi = q.groupby("st").src.transform("nunique") > 1; print("\nstories told by two or more sources:", int(q[multi].st.nunique()), "| by source: posts, share that is the first report, median minutes behind the first when not first"); g = q[multi].groupby("src")
for k, v in g: print(f"  {k:28s} {len(v):6d} {v.isfirst.mean():6.2f} {v.lag[~v.isfirst].median():8.1f}")
rg = np.random.default_rng(0); print("\nexamples of joined posts (alike 0.85 to 0.88):")
for i in rg.choice(np.flatnonzero(late & (link >= 0) & (sim < .88)), 6, replace=False): print(f"  {sim[i]:.2f} {a[i]} +{(pub[i] - pub[link[i]]) / MIN:.0f} min | {txt[link[i]][:110]!r} -> {txt[i][:110]!r}")
print("AGE DONE")
