"""Start condition of protocol.json: old raw posts and archived Hyperliquid quotes go minute by minute through core.Engine, exactly as live, and
the result must equal a separately written vectorised calculation from the backtest's own files (rows.parquet, e.npy, hlmin, the funding table).
Runs in the encoder venv plus the bt sources. Usage: replay.py EMBED_DIR MODEL_DIR WORK_DIR START END"""
import glob, io, json, os, shutil, sys, time
import lz4.frame, numpy as np, pandas as pd, pyarrow.parquet as pq
from core import *
from bt.data.panel import asset_of

E, M, WD = map(os.path.expanduser, sys.argv[1:4]); mn = lambda x: pd.Timestamp(x).value // (60 * 10**9); S0, S1 = mn(sys.argv[4]), mn(sys.argv[5]); TEXT = os.path.expanduser("~/algopipe-research/text"); A = os.path.expanduser("~/hl-archive/asset_ctxs"); RAW = os.path.expanduser("~/algopipe-research/btstore/snapshots/research-20261212-spot/raw")
shutil.rmtree(WD, ignore_errors=True); os.makedirs(WD); O = f"{E}/hlmin"; names = json.load(open(f"{O}/names.json")); col = {c: i for i, c in enumerate(names)}; B0 = mn("2023-11-15"); mid, bid, ask = (np.load(f"{O}/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); VL = np.load(f"{O}/vol24.npy")

# ---- live side: quotes as snap would have stored them (24h volume taken on the hour, as the backtest does)
s = Snaps(f"{WD}/snap"); s.columns(names); T0 = time.time()
for k in range((S0 - DAY) // DAY, S1 // DAY + 2):
    f = f"{A}/{pd.Timestamp(k * DAY * 60 * 10**9):%Y%m%d}.csv.lz4"
    if not os.path.exists(f): print("no archive day", f); continue
    d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())), usecols=["time", "coin", "funding"]); d["m"] = ((pd.to_datetime(d.time, utc=True) - pd.Timestamp(k * DAY * 60 * 10**9, tz="UTC")).dt.total_seconds() / 60).round().astype(int); d["a"] = d.coin.map({c: asset_of(f"hl:perp:{c}", {}) for c in d.coin.unique()}).map(col); d = d[d.a.notna() & (d.m < DAY)]
    a = np.full((DAY, NC, 5), np.nan, np.float32); q = slice(k * DAY - B0, (k + 1) * DAY - B0); n = len(names)
    for j, v in enumerate((mid, bid, ask)): a[:, :n, j] = v[q]
    a[:, :n, VLM] = np.repeat(VL[(k * DAY - B0) // 60:((k + 1) * DAY - B0) // 60], 60, axis=0); a[d.m, d.a.astype(int), FUND] = d.funding; a[~np.isfinite(a[:, :, MID])] = np.nan; s.day(k * DAY, True)[:] = a
C = Closes(f"{WD}/closes.jsonl", s); c0 = S0 // H4 * H4
for t in range(c0 - 260 * H4, c0 + 1, H4):
    v = mid[t - B0]; C.add(t, {c: float(v[i]) for c, i in col.items() if np.isfinite(v[i])})
R = pd.read_parquet(f"{E}/bge/rows.parquet"); P = pd.read_parquet(f"{E}/bge/posts.parquet"); emb = np.load(f"{E}/bge_target/e.npy", mmap_mode="r"); R["i"] = np.arange(len(R)); R["ms"] = R["pub"] // 10**6; R["source"] = P.source.to_numpy()[R.post]; R = R[(R.ms >= S0 * 60_000) & (R.ms < S1 * 60_000)].reset_index(drop=True); advs = {(x, y, z): float(np.exp(v)) for x, y, z, v in zip(R.source, R.ms, R.asset, R.p_adv)}
raw = {}
for f in glob.glob(f"{TEXT}/raw/*.jsonl"):
    for x in map(json.loads, open(f)):
        if (S0 - 1560) * 60_000 <= x["published_ms"] < S1 * 60_000 and not x.get("edited"): raw.setdefault((x["source"], x["id"]), x)
posts = sorted(raw.values(), key=lambda x: x["published_ms"]); e = Engine(WD, s, C, Scorer(M), lambda c, p: advs.get((p["source"], p["published_ms"], c), 0.0), set(json.load(open(f"{TEXT}/universe.json")))); e.st |= {"close": c0, "start": S0}
for x in posts:
    if x["published_ms"] < S0 * 60_000:
        r = read_post(x, e.uni)
        if not isinstance(r, str): e.st["heads"][r[1]] = x["published_ms"]
todo = [x | {"first_seen_ms": x["published_ms"] + 110_000} for x in posts if x["published_ms"] >= S0 * 60_000]; print("quotes ready", round(time.time() - T0), "s | raw posts", len(todo), flush=True); j = 0
for now in range(S0, S1 + 2 * DAY):
    while j < len(todo) and todo[j]["first_seen_ms"] <= now * 60_000: e.take(todo[j]); j += 1
    e.tick(now)
e.save(); L = lines(f"{WD}/posts.jsonl"); print("live code done", round(time.time() - T0), "s", pd.Series([x.get("drop", "scored") for x in L]).value_counts().to_dict(), flush=True)

# ---- backtest side
ca = np.array([col.get(a, -1) for a in R.asset]); R = R[ca >= 0].reset_index(drop=True); ca = ca[ca >= 0]; pm = np.array([ceil_min(x) for x in R.ms]) - B0; gi = np.arange((c0 - B0) % H4, len(mid), H4); RW = np.array(mid[gi], float); CL = pd.DataFrame(RW).ffill(limit=6).to_numpy(); r = np.clip(CL[1:] / CL[:-1] - 1, -.9, 3); sv = pd.DataFrame(np.vstack([np.full(len(names), np.nan), r])).rolling(180, min_periods=36).std().to_numpy()
el = lambda t: np.nan_to_num(VL[t // 60]) >= 1e6; m8 = np.array([np.nanmean(np.where(el(t - 5), np.clip(np.array(mid[t + 3], float) / np.array(mid[t - 5], float) - 1, -.9, 3), np.nan)) for t in pm]); jump = (np.array(mid[pm + 3, ca], float) / np.array(mid[pm - 5, ca], float) - 1 - m8) / (sv[(R.ms.to_numpy() // 60_000 - B0) // H4, ca] * (8 / 240) ** .5); score = Net(f"{M}/net.npz")(np.array(emb[R.i.to_numpy()]))
R["jump"], R["score"] = jump, score; mine = {(x["source"], x["published_ms"], x["coin"]): x for x in L if "score" in x}; pairs = [(mine.get((a, b, c)), g, h) for a, b, c, g, h in zip(R.source, R.ms, R.asset, jump, score) if np.isfinite(g)]; miss = [k for k, x in zip([(a, b, c) for a, b, c, g in zip(R.source, R.ms, R.asset, jump) if np.isfinite(g)], pairs) if x[0] is None]
dj = np.array([abs(x["jump"] - g) for x, g, _ in pairs if x]); dz = np.array([abs(x["score"] - h) for x, _, h in pairs if x]); keyR = {(a, b, c) for a, b, c in zip(R.source, R.ms, R.asset)}
trL = {(x["source"], x["published_ms"], x["coin"]) for x in L if "entry" in x}; trB = {(a, b, c) for a, b, c, g in zip(R.source, R.ms, R.asset, jump) if abs(g) >= JUMP}; res = {"window": sys.argv[4:6], "backtest rows": len(pairs), "missing in live": len(miss), "first missing": [str(x) for x in miss[:5]], "largest jump gap": float(dj.max()), "largest score gap": float(dz.max()), "trades live / backtest / common": [len(trL), len(trB), len(trL & trB)], "scored live but without a Binance perp above $1M": sum(k not in keyR for k in mine)}
print(json.dumps(res, indent=1), flush=True)
nT, nc = len(gi), len(names); X, Mx = np.zeros((nT + 8, nc)), np.zeros((nT + 8, nc)); big = np.abs(jump) >= JUMP; i0 = -(-(R.ms.to_numpy() + 180_000) // (H4 * 60_000)) - (B0 + gi[0]) // H4; z = np.clip(score, -2, 2)
for sg, q in ((1, 0), (-1, 6)): np.add.at(X, (i0[big] + q, ca[big]), sg * z[big]); np.add.at(Mx, (i0[big] + q, ca[big]), sg)
X, Mx = np.cumsum(X, 0)[:nT], np.cumsum(Mx, 0)[:nT]; p = np.where(Mx > .5, X / np.maximum(Mx, 1), 0) * np.nan_to_num(np.minimum(.01 / sv, 2)) * SCALE; dec = {x["T"]: x["pos"] for x in lines(f"{WD}/decisions.jsonl")}; K = [k for k in range(nT) if gi[k] + B0 in dec]; Q = np.zeros((len(K), nc))
for n_, k in enumerate(K):
    for c, w in dec[gi[k] + B0].items(): Q[n_, col[c]] = w
gap = np.abs(Q - p[K]); worst = np.unravel_index(gap.argmax(), gap.shape); f = pd.concat([pd.read_parquet(x, columns=["time", "instrument", "rate"]) for x in sorted(glob.glob(f"{RAW}/hyperliquid_api/funding/-/*.parquet"))[-6:]]); f = f[f.instrument.str.startswith("hl:perp:")]; f["a"] = f.instrument.map({i: col.get(asset_of(i, {}), -1) for i in f.instrument.unique()}); f = f[f.a >= 0]; ft = ((f.time.to_numpy() if f.time.dtype == np.int64 else pd.to_datetime(f.time, utc=True).astype("int64").to_numpy()) / 6e10).round().astype(np.int64); kk = -(-(ft - B0 - gi[0]) // H4) - 1; ok = (kk >= 0) & (kk < nT - 1); FU = np.zeros((nT - 1, nc)); np.add.at(FU, (kk[ok], f.a.to_numpy()[ok]), f.rate.to_numpy()[ok])
led = pd.read_csv(f"{WD}/ledger.csv"); g, h, fu, cost = [], [], [], []; hs = np.array(ask[gi], float) / np.array(bid[gi], float); hs = np.where(np.isfinite(hs), np.minimum((hs - 1) / 2, .02), 25e-4)
for k in K:
    u = el(gi[k - 1]) & np.isfinite(RW[k] / RW[k - 1]); m = r[k - 1][u].mean(); w0 = p[k - 1]; n0, n1 = w0.sum(), p[k].sum(); r_ = np.nan_to_num(CL[k] / CL[k - 1] - 1); g.append((w0 * r_).sum()); h.append(-n0 * m); fu.append(-(w0 * FU[k - 1]).sum() + n0 * FU[k - 1][u].mean()); cost.append((np.abs(p[k] - w0 * (1 + r_)) * (FEE + hs[k])).sum() + HEDGE_FEE * abs(n1 - n0 * (1 + m)))
bt = pd.DataFrame({"gross": g, "hedge": h, "funding": fu}); bt["net_test_costs"] = bt.sum(axis=1) - cost; res |= {"closes": len(K), "largest position": float(np.abs(p[K]).max()), "largest position gap": float(gap.max()), "at": [names[worst[1]], str(pd.Timestamp((gi[K[worst[0]]] + B0) * 60 * 10**9))], "sum over the window, % (live, backtest)": {c: [round(float(led[c].sum() * 100), 3), round(float(bt[c].sum() * 100), 3)] for c in bt}, "largest gap in one 4h result, %": {c: round(float((led[c] - bt[c]).abs().max() * 100), 4) for c in bt}, "net with fills a minute later, %": round(float(led.net.sum() * 100), 3)}
res["checks"] = {"every backtest post found": not miss, "jumps equal (1e-3)": bool(dj.max() < 1e-3), "scores equal (1e-3)": bool(dz.max() < 1e-3), "same trades": trL == trB, "same positions (1e-4)": bool(gap.max() < 1e-4), "same gross and hedge (0.001%)": bool(max((led[c] - bt[c]).abs().max() for c in ("gross", "hedge")) < 1e-5)}
res["verdict"] = "MATCH" if all(res["checks"].values()) else "NO MATCH"; json.dump(res, open(f"{WD}/replay.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("REPLAY DONE")
