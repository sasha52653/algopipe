"""Start condition of news_market: (A) the live input code, fed by Binance's public API as of past closes, against the backtest's inputs and scores; (B) the live book code on archived Hyperliquid
quotes against a vectorised calculation. Usage: market_replay.py EMBED_DIR MODEL_DIR WORK_DIR"""
import glob, json, os, sys, shutil, time
import numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, f"{here}/../text"]
from core import *
import market as K
from core import Scorer
E, M, WD = map(os.path.expanduser, sys.argv[1:4]); shutil.rmtree(WD, ignore_errors=True); os.makedirs(WD); mn = lambda x: pd.Timestamp(x).value // (60 * 10**9); t0 = time.time(); res = {}
R = pd.read_parquet(f"{E}/bge/rows.parquet"); P = pd.read_parquet(f"{E}/bge/posts.parquet"); C = pd.read_parquet(f"{E}/entry/compact.parquet"); FS = np.load(f"{E}/entry/final_scores.npy"); R["ms"] = R["pub"] // 10**6; R["source"] = P.source.to_numpy()[R.post]; R["T"] = -(-(R.ms + 180_000) // (H4 * 60_000)) * H4; net = K.Joint(f"{M}/joint.npz")

# ---- A: inputs and scores as of closes in November 2026 (open interest history: the last 30 days only)
Ts = [T for T in range(mn("2026-11-08"), mn("2026-11-26"), H4) if (T // H4) % 5 == 0 or T >= mn("2026-11-23 20:00")]; mk = K.Market(WD); syms = mk.symbols(); mk.sym = {K.asset(x): x for x in syms}; cf = os.path.dirname(WD) + "/replay_bars.pkl"; mk.B = pd.read_pickle(cf) if os.path.exists(cf) else mk.fetch(max(Ts), 499, syms); mk.B.to_pickle(cf); print("bars", mk.B.time.nunique(), "coins", mk.B.asset.nunique(), round(time.time() - t0), "s", flush=True)
raw = {}
for f in glob.glob(f"{K.TEXT}/raw/*.jsonl"):
    for x in map(json.loads, open(f)):
        if x["published_ms"] >= (min(Ts) - 1700) * 60_000 and x["published_ms"] < mn("2026-11-26") * 60_000 and not x.get("edited"): raw.setdefault((x["source"], x["id"]), x)
raw = list(raw.values()); uni = set(json.load(open(f"{K.TEXT}/universe.json"))); sc = Scorer.__new__(Scorer); sc.d = os.path.expanduser("~/algopipe-news/model"); sc.tk = None; G = []
for T in Ts:
    mk.prepare(T); rows, drop = K.entering(K.recent_posts(T, 0, raw), T, uni); out = K.score_posts(WD, T, rows, mk, sc, net, None); G += out
    if T == Ts[0] or T % DAY == 0: print(pd.Timestamp(T * 6 * 10**10), len(out), "rows", round(time.time() - t0), "s", flush=True)
L = {(x["source"], x["published_ms"], x["coin"]): x for x in G}; W = R[R["T"].isin(Ts)]; miss = [(s, m, a) for s, m, a in zip(W.source, W.ms, W.asset) if "score" not in L.get((s, m, a), {})]; print("backtest rows", len(W), "| not scored live:", len(miss), [(m[2], L.get(m, {}).get("drop")) for m in miss][:8], "| scored live only:", sum("score" in x and k not in set(zip(W.source, W.ms, W.asset)) for k, x in L.items()), round(time.time() - t0), "s", flush=True)
for lab, w in (("with open interest (from 23 Nov 20:00)", W[W["T"] >= mn("2026-11-23 20:00")]), ("earlier (no open interest history)", W[W["T"] < mn("2026-11-23 20:00")])):
    ok = [(i, L[k]) for i, k in zip(w.index, zip(w.source, w.ms, w.asset)) if "score" in L.get(k, {})]; ix = [i for i, _ in ok]; a = np.array([[np.nan if v is None else v for v in x["x"]] for _, x in ok]); b = C.loc[ix, net.names].to_numpy(float); s1, s2 = np.array([x["score"] for _, x in ok]), FS[ix]; z = net.z["zsd"]; d = np.abs(a - b) / z; dm = pd.DataFrame({"median": np.nanmedian(d, 0), "p95": np.nanquantile(d, .95, 0), "missing live": np.isnan(a).mean(0), "missing before": np.isnan(b).mean(0)}, index=net.names)
    o = {"rows": len(ok), "score correlation": round(float(np.corrcoef(s1, s2)[0, 1]), 4), "median gap": round(float(np.median(np.abs(s1 - s2))), 4), "largest gap": round(float(np.abs(s1 - s2).max()), 3), "same side of the cut": round(float(((np.abs(s1) >= net.cut) == (np.abs(s2) >= net.cut)).mean()), 3), "traded live / backtest": [int((np.abs(s1) >= net.cut).sum()), int((np.abs(s2) >= net.cut).sum())]}; res[lab] = o; print(lab, o); print(dm[(dm["p95"] > .05) | (np.abs(dm["missing live"] - dm["missing before"]) > .02)].round(3).to_string(), flush=True)
A = res["with open interest (from 23 Nov 20:00)"]; res["A"] = bool(A["score correlation"] >= .99 and A["same side of the cut"] >= .97 and not [m for m in miss if m[1] >= mn("2026-11-23 20:00") * 60_000])

# ---- B: the book on archived quotes (snapshots of replay.py, 10 July to 7 August 2026)
S0, S1 = mn("2026-07-10"), mn("2026-08-07"); src = os.path.expanduser("~/algopipe-news/replay"); s = Snaps(f"{src}/snap"); cl = Closes(f"{WD}/closes.jsonl", s); [cl.add(x["t"], x["mid"], False) for x in lines(f"{src}/closes.jsonl") if x["t"] <= S0]; r = R[(R["T"] > S0) & (R["T"] < S1) & R.asset.isin(s.col)]; keep = np.abs(FS[r.index]) >= net.cut; r = r[keep]; zs = np.clip(FS[r.index], -3, 3); post = [{"coin": c, "z": float(z), "entry": int(t)} for c, z, t in zip(r.asset, zs, r["T"])]; bk = K.Book(WD, s, cl)
for T in range(S0, S1, H4): bk.decide(T, T + 1, K.running(post, T), T + 2)
D = lines(f"{WD}/decisions.jsonl"); led = pd.read_csv(f"{WD}/ledger.csv"); O = f"{E}/hlmin"; names = json.load(open(f"{O}/names.json")); col = {c: i for i, c in enumerate(names)}; nc = len(names); mid = np.load(f"{O}/mid.npy", mmap_mode="r"); VL = np.load(f"{O}/vol24.npy"); B0 = mn("2023-11-15"); gi = np.arange(S0 - B0 - 230 * H4, S1 - B0, H4); X = pd.DataFrame(np.array(mid[gi], float)).ffill(limit=6).to_numpy(); rr = np.clip(X[1:] / X[:-1] - 1, -.9, 3); sv = pd.DataFrame(np.vstack([np.full(nc, np.nan), rr])).rolling(180, min_periods=36).std().to_numpy(); nT = len(gi); U, V = np.zeros((nT + 8, nc)), np.zeros((nT + 8, nc))
for x in post: i = (x["entry"] - B0 - gi[0]) // H4; j = col[x["coin"]]; U[i, j] += x["z"]; V[i, j] += 1; U[i + 6, j] -= x["z"]; V[i + 6, j] -= 1
U, V = np.cumsum(U, 0)[:nT], np.cumsum(V, 0)[:nT]; pn = K.SCALE * np.where(V > .5, U / np.maximum(V, 1), 0) * np.nan_to_num(np.minimum(.01 / sv, 2)); VT = np.nan_to_num(VL[gi // 60].astype(float)); VT = np.where((VT >= 1e6) & np.isfinite(np.array(mid[gi])), VT, 0); od = np.argsort(-VT, axis=1)[:, :20]; HM = np.zeros((nT, nc)); np.put_along_axis(HM, od, 1.0, axis=1); HM *= VT > 0; hp = -pn.sum(1, keepdims=True) * HM / HM.sum(1, keepdims=True); r1 = np.nan_to_num(X[1:] / X[:-1] - 1); k0 = 230; g1 = g2 = 0.0
for n, x in enumerate(D):
    a, b = np.zeros(nc), np.zeros(nc)
    for c, w in x["news"].items(): a[col[c]] = w
    for c, w in x["hedge"].items(): b[col[c]] = w
    g1 = max(g1, float(np.abs(a - pn[k0 + n]).max())); g2 = max(g2, float(np.abs(b - hp[k0 + n]).max()))
want_n = (pn[k0:-1] * r1[k0:]).sum(1); want_h = (hp[k0:-1] * r1[k0:]).sum(1); res["book"] = {"closes": len(D), "posts traded": len(post), "largest gap, news positions": g1, "largest gap, hedge": g2, "largest gap in one 4h result, %": [float(np.abs(led.news.to_numpy()[1:] - want_n).max() * 100), float(np.abs(led.hedge.to_numpy()[1:] - want_h).max() * 100)], "sum % (news, hedge, funding, cost, net)": [round(float(led[c].sum() * 100), 3) for c in ("news", "hedge", "funding", "cost", "net")], "net with whole market / BTC hedge %": [round(float(led[c].sum() * 100), 3) for c in ("net_market_hedge", "net_btc_hedge")]}; res["B"] = bool(max(g1, g2) < 1e-4 and max(res["book"]["largest gap in one 4h result, %"]) < 1e-3); res["verdict"] = "MATCH" if res["A"] and res["B"] else "NO MATCH"; print(json.dumps({k: res[k] for k in ("book", "A", "B", "verdict")}, indent=1)); json.dump(res, open(f"{WD}/replay.json", "w"), indent=1); print("MARKET REPLAY DONE", round(time.time() - t0), "s")
