"""secs_protocol.json. Usage: secs.py fetch|report EMBED_DIR"""
import glob, io, os, sys, urllib.request, urllib.error, zipfile
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(f"{here}/why.py")))
import pyarrow.parquet as pq, newsmodel as N; from bt.data.panel import asset_of; from concurrent.futures import ThreadPoolExecutor
SO = os.path.expanduser("~/algopipe-research/events/secs"); os.makedirs(SO, exist_ok=True); OFF = np.array([-60, -10, -1, 1, 2, 5, 10, 30, 60, 180, 300]); D, n0 = data(); D = D.iloc[:n0].reset_index(drop=True); fz = np.load(f"{OUT}/why_scores.npz")["frozen_react"][:n0]; pub = D["pub"].to_numpy(); a = D.asset.to_numpy(); late = (pub >= W0) & (pub < END) & np.isfinite(fz) & (a != "BTC"); cut = np.quantile(np.abs(fz[late]), .8); pick = np.flatnonzero(late & (np.abs(fz) >= cut)); rg = np.random.default_rng(0); pick = np.sort(np.concatenate([g if len(g) <= 150 else rg.choice(g, 150, replace=False) for _, g in pd.Series(pick).groupby(a[pick]).groups.items()] if False else [v.to_numpy() if len(v) <= 150 else rg.choice(v.to_numpy(), 150, replace=False) for _, v in pd.Series(pick).groupby(a[pick])]))
quiet = lambda: (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 48) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime())


def fetch():
    ins = set(); [ins.update(pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()) for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))[-40:]]; sym = {asset_of(i, {}): i.split(":")[2] for i in sorted(ins) if not any(w in i for w in ("BUSD", "_")) and not i.endswith("USDC")}; t0 = pub[pick] // 10**6; day = t0 // 86400000; ok = ((t0 - 61000) // 86400000 == day) & ((t0 + 301000) // 86400000 == day) & np.array([x in sym for x in a[pick]]); print("posts chosen", len(pick), "of the strongest fifth", int((late & (np.abs(fz) >= cut)).sum()), "| usable (one day, a Binance symbol)", int(ok.sum()), "| coins", len(set(a[pick][ok])), flush=True)
    jobs = pd.DataFrame({"i": pick[ok], "s": [sym[x] for x in a[pick][ok]], "d": day[ok], "t": t0[ok]}); P = np.full((n0, len(OFF)), np.nan); done = np.zeros(n0, bool); f_ = f"{SO}/prices.npz"
    if os.path.exists(f_): z = np.load(f_); P, done = z["P"], z["done"]
    def one(k):
        (s, d), g = k
        if done[g.i.to_numpy()].all(): return 0
        while quiet(): time.sleep(20)
        u = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{pd.Timestamp(int(d) * 86400 * 10**9):%Y-%m-%d}.zip"
        for _ in range(3):
            try:
                r = urllib.request.urlopen(u, timeout=60)
                if int(r.headers.get("content-length", 0)) > 250e6: return -2
                zf = zipfile.ZipFile(io.BytesIO(r.read())); x = pd.read_csv(zf.open(zf.namelist()[0]), header=None, usecols=[1, 5], low_memory=False); x = x[pd.to_numeric(x[5], errors="coerce").notna()].astype({1: float, 5: "int64"}); tt, pp = x[5].to_numpy(), x[1].to_numpy(); o = np.argsort(tt, kind="stable"); tt, pp = tt[o], pp[o]
                for i, t in zip(g.i, g.t): j = np.searchsorted(tt, t + OFF * 1000, side="right") - 1; fresh = (j >= 0) & (t + OFF * 1000 - tt[np.maximum(j, 0)] <= 120000); P[i] = np.where(fresh, pp[np.maximum(j, 0)], np.nan); done[i] = True
                return 1
            except urllib.error.HTTPError as e:
                if e.code == 404: done[g.i.to_numpy()] = True; return -1
            except Exception: time.sleep(2)
        return -3
    K = list(jobs.groupby(["s", "d"])); print("coin-days", len(K), flush=True); r = []
    with ThreadPoolExecutor(4) as ex:
        for n_, v in enumerate(ex.map(one, K)):
            r.append(v)
            if n_ % 200 == 199: np.savez(f_, P=P, done=done); print(n_ + 1, "files | read", r.count(1), "not there", r.count(-1), "too large", r.count(-2), "failed", r.count(-3), f"{time.time() - T00:.0f} s", flush=True)
    np.savez(f_, P=P, done=done); print("read", r.count(1), "not there", r.count(-1), "too large", r.count(-2), "failed", r.count(-3), "| posts with prices", int(np.isfinite(P).all(1).sum())); print("FETCH DONE")


def report():
    P = np.load(f"{SO}/prices.npz")["P"]; ok = np.isfinite(P).all(1); s = np.sign(fz); day = pub // DAY; PP = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["source"]).source.to_numpy().astype(str); fast = pd.Series(PP).str.contains("TreeNewsFeed|EquationNews|WatcherGuru|announcements|binance:|bybit:|okx:").to_numpy(); ix = {o: k for k, o in enumerate(OFF)}; mv = lambda x, y: np.clip(P[:, ix[y]] / P[:, ix[x]] - 1, -.2, .2) * 1e4 * s; pre = np.abs(mv(-60, -1)) >= 20
    def cell(v, m): m = m & ok; g = pd.Series(v[m]).groupby(day[m]).mean(); return (round(float(v[m].mean()), 1), round(float(g.mean() / g.std() * len(g) ** .5), 1), int(m.sum()))
    G = (("all posts", np.ones(n0, bool)), ("fast wires and exchanges", fast), ("slow sources", ~fast), ("price already moving 20 bps in the minute before", pre), ("price quiet before", ~pre)); print("posts with prices", int(ok.sum()), "| by source", pd.Series(PP[ok]).value_counts().head(8).to_dict()); out = {}
    for lab, m in G:
        print(f"\n{lab}: {int((m & ok).sum())} posts | move in the score direction, bps (day t)")
        print("  ", " | ".join(f"{x:+d} to {y:+d} s: {cell(mv(x, y), m)[0]:+.1f} ({cell(mv(x, y), m)[1]:+.1f})" for x, y in ((-60, -10), (-10, -1), (-1, 1), (1, 5), (5, 30), (30, 60), (60, 300))))
        print("   kept until +300 s by an entry at", " | ".join(f"{x:+d} s: {cell(mv(x, 300), m)[0]:+.1f} ({cell(mv(x, 300), m)[1]:+.1f})" for x in (1, 5, 30, 60))); out[lab] = cell(mv(1, 300), m)
    v = [out["all posts"], out["fast wires and exchanges"]]; print("\nverdict:", "SOMETHING LEFT" if any(x[0] >= 10 and x[1] >= 2 for x in v) else "NOTHING LEFT", v); print("REPORT DONE")


{"fetch": fetch, "report": report}[MODE_]()
