"""The news_market_1h paper book (hour_protocol.json).
Usage: hour.py freeze EMBED_DIR DIR | bench EMBED_DIR DIR | replay EMBED_DIR DIR | init DIR | tick DIR | verify DIR | status DIR"""
import glob, json, os, sys, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]
WAIT, SCALE, HEDGE_N, FEE, FLOOR, CAP, H4, DAY = 60, 0.12, 20, 4.5e-4, 1e6, 2.0, 240, 1440


class Book:
    """Positions of n coins as shares of the capital. One step = mark to the quotes of minute m, start and end trades, trade the netted change."""
    def __init__(self, n): self.news, self.hedge, self.px, self.trades, self.members, self.last = np.zeros(n), np.zeros(n), np.full(n, np.nan), [], None, None

    def step(self, m, q, W, fund, is4h, new):
        """q: mid, bid, ask, 24h volume at m; W: volatility scaling of the last 4h close; fund: hourly funding rates summed since the last step; new: trades {c, z, exit} that start now."""
        mid, bid, ask, vlm = q; r = mid / self.px - 1; r = np.where(np.isfinite(r), r, 0.0); fund = np.nan_to_num(fund); row = {"news": float((self.news * r).sum()), "hedge": float((self.hedge * r).sum()), "funding": -float(((self.news + self.hedge) * fund).sum())}
        news, hedge = self.news * (1 + r), self.hedge * (1 + r); self.px = np.where(np.isfinite(mid), mid, self.px); end = [t for t in self.trades if t["exit"] <= m]; self.trades = [t for t in self.trades if t["exit"] > m] + list(new); touch = {t["c"] for t in end} | {t["c"] for t in new}
        if is4h: touch |= {t["c"] for t in self.trades} | set(np.flatnonzero(news).tolist())
        nt = news.copy(); by = {}
        for t in self.trades: by.setdefault(t["c"], []).append(t["z"])
        for c in touch: nt[c] = SCALE * float(np.mean(by[c])) * W[c] if c in by and np.isfinite(W[c]) else 0.0
        if is4h or self.members is None:
            v = np.where(np.isfinite(mid) & (np.nan_to_num(vlm) >= FLOOR), np.nan_to_num(vlm), 0); self.members = [int(i) for i in np.argsort(-v)[:HEDGE_N] if v[i] > 0]; ht = np.zeros_like(hedge); ht[self.members] = -nt.sum() / len(self.members)
        else: ht = hedge.copy(); ht[self.members] -= (nt.sum() + ht.sum()) / len(self.members)
        d = nt + ht - news - hedge; d[np.abs(d) < 1e-9] = 0; px = np.where(d > 0, ask, bid); ref = self.px; bad = ~np.isfinite(px) | ~np.isfinite(mid); slip = np.where(d == 0, 0.0, np.where(bad, np.abs(d) * 25e-4, d * (np.where(bad, 1, px) / np.where(bad, 1, ref) - 1))); row["cost"] = -float(np.abs(d).sum() * FEE + slip.sum()); row["net"] = sum(row.values()); row["size"] = float(np.abs(nt).sum()); row["coins"] = int((nt != 0).sum()); self.news, self.hedge, self.last = nt, ht, m; return row


def exit_of(E): return -(-E // H4) * H4 + DAY


# ------------------------------------------------------------ model
def freeze(E, d):
    import hashlib
    s = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); globals().__setitem__('MS', (m, s)); return ((p - m) / s, [np.mean").replace("m, _ = go(tr, e + 1, sd); m.eval()", "m, _ = go(tr, e + 1, sd); m.eval(); NETS.append({k_: v_.detach().numpy().copy() for k_, v_ in m.state_dict().items()})"); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; g = globals(); g["NETS"] = []; exec(s.split("S = {k: np.full(")[0], g); import pandas as pd
    H, DN, MN = g["H4"], g["DAY"], g["MIN"]; g["H4"], g["DAY"] = 240, 1440; Q = np.load(f"{E}/early/y{WAIT}.npz"); FF = pd.read_parquet(f"{E}/early/f{WAIT}.parquet"); XT = FF.to_numpy(float); y, Em, Td = Q["y"], Q["E"], Q["T"]; X, use = g["X"], g["use"] & np.isfinite(y); yy = np.nan_to_num(y); tr = np.flatnonzero(use & (Td + DN <= g["F"].END)); q = np.quantile(Em[tr], .8); A, V_ = tr[Td[tr] + DN <= q], tr[Em[tr] > q]; te = tr[-400:]; xmu, xsd = X[tr].mean(0), X[tr].std(); zmu, zsd = np.nanmean(XT[tr], 0), np.nanstd(XT[tr], 0); zsd = np.where(zsd > 0, zsd, 1); p, _ = g["fit"](g["Joint"], (X - xmu) / xsd, g["scale"](XT, tr), yy - yy[tr].mean(), np.ones(len(yy)), A, V_, tr, te, seeds=5)
    o = {"xmu": xmu, "xsd": xsd, "zmu": zmu, "zsd": zsd, "seeds": 5, "m": g["MS"][0], "s": g["MS"][1], "cut": np.quantile(np.abs(g["PV"]), .8), "names": np.array(list(FF.columns))}
    for i, k in enumerate(g["NETS"]): o |= {f"aw_{i}": k["a.1.weight"], f"ab_{i}": k["a.1.bias"], f"bw_{i}": k["b.1.weight"], f"bb_{i}": k["b.1.bias"], f"hw_{i}": k["h.0.weight"], f"hb_{i}": k["h.0.bias"], f"ow_{i}": k["h.3.weight"], f"ob_{i}": k["h.3.bias"]}
    os.makedirs(f"{d}/model", exist_ok=True); np.savez(f"{d}/model/joint.npz", **o); import market as K; nj = K.Joint(f"{d}/model/joint.npz"); gap = float(np.abs(nj(X[te], XT[te]) - p).max()); assert gap < 1e-4; np.save(f"{E}/early/final{WAIT}.npy", nj(X, XT)); sha = lambda f: hashlib.sha256(open(os.path.expanduser(f), "rb").read()).hexdigest(); json.dump({"rows": len(tr), "cut": nj.cut, "inputs": list(FF.columns), "sha256": {f: sha(f) for f in (f"{d}/model/joint.npz", "~/algopipe-news/model/model.onnx", "~/algopipe-news/model/tokenizer.json")}}, open(f"{d}/model/manifest.json", "w"), indent=1); print("rows", len(tr), "cut", round(nj.cut, 3), "largest gap numpy to torch", gap, "\nHOUR FREEZE DONE")


# ------------------------------------------------------------ benchmark with the live book code
def bench(E, d):
    src = open(f"{here}/early.py").read(); sys.argv = ["early.py", "none", E]; g = {"__name__": "early", "__file__": f"{here}/early.py"}; exec(src[:src.index('{"prep": prep')], g); g["DS"] = (60,); keep = {}; ev = src[src.index("def evaluate():"):src.index('{"prep": prep')]; ev = ev.replace('    for d in DS: em, td, ze, ra = Z[d]; V[f"two steps: {d} min, then 4h model"], _ = book([(ca_, ze, em + 1, Tm + 1, ra), late])\n', "    globals()['KEEP'] = dict(Z=Z, V=V, ca_=ca_, hsg=hsg); return\n"); exec(ev, g); g["evaluate"](); k = g["KEEP"]; em, td, ze, ra = k["Z"][60]; ca_, V = k["ca_"], k["V"]; mid, bid, ask, C, W, FU, VL, gi, T, nc, sh, yr, ds, D0, N, r0 = (g[x] for x in ("mid", "bid", "ask", "C", "W", "FU", "VL", "gi", "T", "nc", "sh", "yr", "ds", "D0", "N", "r0")); hsg = k["hsg"]
    use = np.flatnonzero((ze != 0) & (td + DAY < (T - 2) * 240)); new = {}
    for i in use: new.setdefault(int(em[i]) + 1, []).append(i)
    grid = [t * 240 + 1 for t in range(int(min(new)) // 240, T - 2)]; ev_ = sorted(set(new) | set(grid)); b = Book(nc); L = []
    for m in ev_:
        is4 = (m - 1) % 240 == 0
        if is4 and not b.trades and not b.news.any() and m not in new: b.px = np.full(nc, np.nan); b.last = m; b.hedge[:] = 0; continue
        t = m // 240; q = [np.array(x[m], float) for x in (mid, bid, ask)]; hole = ~np.isfinite(q[0]); ref = C[t].copy()
        for i in new.get(m, []):
            if hole[ca_[i]] and np.isfinite(ra[i]): ref[ca_[i]] = C[t, ca_[i]] * ra[i]
        for j, sg in ((1, -1), (2, 1)): q[j] = np.where(np.isfinite(q[j]) & ~hole, q[j], np.where(hole, ref, q[0]) * (1 + sg * hsg[t]))
        q[0] = np.where(hole, ref, q[0]); fr = np.zeros(nc)
        if b.last is not None:
            a = b.last
            while a < m: t_ = a // 240; e = min((t_ + 1) * 240, m); fr += FU[min(t_, T - 2)] * (e - a) / 240; a = e
        r = b.step(m, (*q, np.nan_to_num(VL[m // 60])), W[t], fr, is4, [{"c": int(ca_[i]), "z": float(ze[i]), "exit": int(td[i]) + DAY} for i in new.get(m, [])]); L.append((m, r))
    M = np.array([x[0] for x in L]); dd = (M - 2) // 1440 + D0 - ds[0]; ok = (dd >= 0) & (dd < len(ds)); col = lambda c: np.bincount(dd[ok], np.array([x[1][c] for x in L])[ok], len(ds)); v = col("net"); e = V["60 min after the post"]; o = {"trades": len(use), "a day": round(len(use) / len(ds), 1), "sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), "years": [sh(v[yr == Y]) for Y in (2024, 2025, 2026)], "without best 5 days": sh(np.where(np.isin(np.arange(len(v)), np.argsort(v)[-5:]), 0, v)), "return a year %": round(float(v.mean() * 36500), 1), "volatility a year %": round(float(v.std() * 1910.5), 1), "worst fall %": round(float((np.cumsum(v) - np.maximum.accumulate(np.cumsum(v))).min() * 100), 1), "costs a year %": round(float(col("cost").mean() * 36500), 1), "funding a year %": round(float(col("funding").mean() * 36500), 1), "before costs": sh(v - col("cost")), "early.py's calculation": [sh(e), "daily correlation", round(float(np.corrcoef(v, e)[0, 1]), 4)], "weekly correlation, before costs": round(float(np.corrcoef(*(np.add.reduceat(x, np.arange(0, len(x), 7)) for x in (v - col("cost"), e)))[0, 1]), 4)}; worst_ = np.argsort(-np.abs(v / v.std() - e / e.std()))[:6]; print("days furthest apart:", [(str(np.datetime64(int(ds[i]), "D")), round(float(v[i] / v.std()), 2), round(float(e[i] / e.std()), 2)) for i in worst_])
    json.dump(o, open(f"{d}/benchmark.json", "w"), indent=1); print(json.dumps(o, indent=1)); print("HOUR BENCH DONE")


# ------------------------------------------------------------ live inputs at E
def inputs(mk, a, E, pub):
    """early.py's inputs of coin a at minute E = pub minute + 60, from Binance's API; mk is prepared at the last 4h close at or before E."""
    import pandas as pd, feat as X_, market as K
    m, NS = 60_000, 60 * 10**9; s, B, pm = mk.sym[a], int(mk.g[-1]), -(-pub // 60_000); assert B == E // H4 * H4 and E == pm + WAIT; f = K.get("fapi/v1/fundingRate", symbol=s, startTime=(E - 9 * DAY) * m, endTime=E * m + 30_000, limit=1000); pr = [x for x in K.get("fapi/v1/premiumIndexKlines", symbol=s, interval="4h", limit=60, endTime=E * m - 1) if x[6] < E * m]; q = (E - 60) // 60 * 60 + 55; O, L = [], []      # the archive reads open interest at minute 55 of each hour: the same reading here
    for h in (0, H4, DAY, 3 * DAY, 7 * DAY): O += [(x["timestamp"], float(x["sumOpenInterest"]), float(x["sumOpenInterestValue"])) for x in K.get("futures/data/openInterestHist", symbol=s, period="5m", startTime=(q - h - 60) * m, endTime=(q - h) * m, limit=30)]
    for h in (0, DAY): L += [(x["timestamp"], float(x["longShortRatio"])) for x in K.get("futures/data/globalLongShortAccountRatio", symbol=s, period="5m", startTime=(q - h - 60) * m, endTime=(q - h) * m, limit=30)]
    o = pd.DataFrame(O, columns=["t", "oi", "ou"]).merge(pd.DataFrame(L, columns=["t", "ls"]), how="outer", on="t").drop_duplicates("t").sort_values("t"); ns = lambda v: np.asarray(v, np.int64) * 10**6; ox = lambda k: o[k].ffill(limit=2).to_numpy(float); ti, ci = len(mk.g) - 1, mk.cols[a]; b0 = pub // m // H4 * H4; i0 = int((b0 - mk.g[0]) // H4); aT, s4, sb, vol, adv0 = float(mk.adv.iloc[ti, ci]), float(mk.sig.iloc[ti, ci]), float(mk.sig["BTC"].iloc[ti]), float(mk.sig.iloc[i0, ci]), float(mk.adv.iloc[i0, ci])
    A = X_.pick(mk.F, np.array([ti]), np.array([ci])); D = X_.deriv(np.array([E * NS]), np.array([b0 * NS]), np.array([aT]), (ns([x["fundingTime"] for x in f]), np.array([float(x["fundingRate"]) for x in f])), (ns([x[6] + 1 for x in pr]), np.array([float(x[4]) for x in pr])), (ns(o.t) if len(o) else np.array([], np.int64), ox("oi"), ox("ou"), ox("ls")))
    k, b = (K.get("fapi/v1/klines", symbol=y, interval="1m", startTime=(pm - 5) * m, endTime=E * m - 1, limit=WAIT + 5) for y in (s, "BTCUSDT")); assert len(k) == len(b) == WAIT + 5 and k[0][0] == (pm - 5) * m and k[-1][6] == E * m - 1; p3 = lambda x: np.array([[float(x[0][1])], [float(x[8][1])], [float(x[-1][4])]]); cp, bp = p3(k), p3(b); u = lambda x: np.array([[float(y[7]), float(y[5]), float(y[9])] for y in x]).sum(0); e8, es = u(k[:8]), u(k[8:]); v8 = np.log((e8[0] + 1) / (adv0 * 8 / 1440 + 1)); i8 = 2 * e8[2] / e8[1] - 1 if e8[1] > 0 else np.nan
    W = X_.post(np.array([pub]) * 10**6, np.array([E * NS]), np.array([vol]), cp, bp, np.array([v8]), np.array([i8])); gm = (E - B) / H4; sq = max(gm, 1 / 240) ** .5; mv, mb = cp[2, 0] / float(mk.C.iloc[ti, ci]) - 1, bp[2, 0] / float(mk.C["BTC"].iloc[ti]) - 1; gap = float(np.clip((mv - mb) / (s4 * sq), -8, 8)); G = pd.DataFrame({"gap_move": [gap], "gap_abs": [abs(gap)], "gap_btc": [float(np.clip(mb / (sb * sq), -8, 8))], "gap_time": [gm], "volS": [np.log((es[0] + 1) / (aT * (WAIT - 3) / 1440 + 1))], "imbS": [2 * es[2] / es[1] - 1 if es[1] > 0 else np.nan]}); return pd.concat([A, D, W, G], axis=1), adv0, vol


def score(p, coins, full, mk, hl, sc, net):
    """One line per coin of a post at its decision minute."""
    from concurrent.futures import ThreadPoolExecutor
    from embed import mask_for
    E = -(-p["published_ms"] // 60_000) + WAIT; cs = [c for c in coins if c != "BTC"]
    def one(c):
        o = {"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p.get("first_seen_ms"), "coin": c, "coins": coins, "E": E}
        if hl is not None and c not in hl: return o | {"drop": "not on Hyperliquid"}, None
        if c not in mk.cols or c not in mk.sym: return o | {"drop": "no Binance perp"}, None
        try: F, adv0, vol = inputs(mk, c, E, p["published_ms"])
        except Exception as e: return o | {"drop": f"inputs failed: {type(e).__name__}: {str(e)[:120]}"}, None
        return (o | {"adv": adv0}, F.iloc[0]) if adv0 >= FLOOR and vol > 0 else (o | {"drop": "too little volume"}, None)
    out = []
    with ThreadPoolExecutor(5) as ex: got = list(ex.map(one, cs))
    for o, x in got:
        if x is not None:
            t = mask_for(full[:1200], coins, o["coin"]); s = float(net(sc.embed(t), x[net.names].to_numpy(float))[0]); o |= {"text": t, "score": s, "jump": float(x.jump), "x": [None if not np.isfinite(v) else round(float(v), 6) for v in x[net.names]]}
            if abs(s) >= net.cut: o["z"] = float(np.clip(s, -3, 3))
        out.append(o)
    return out


def replay(E, d):
    """Live inputs and scores for posts of November 2026 against the backtest's."""
    import pandas as pd, market as K; from core import Scorer
    R = pd.read_parquet(f"{E}/bge/rows.parquet"); P = pd.read_parquet(f"{E}/bge/posts.parquet"); C = pd.read_parquet(f"{E}/early/f{WAIT}.parquet"); FS = np.load(f"{E}/early/final{WAIT}.npy"); R["ms"] = R["pub"] // 10**6; R["source"] = P.source.to_numpy()[R.post]; net = K.Joint(f"{d}/model/joint.npz"); mn = lambda x: pd.Timestamp(x).value // (60 * 10**9); lo, hi = mn("2026-11-12") * 60_000, mn("2026-11-26") * 60_000; W = R[(R.ms >= lo) & (R.ms < hi)]; W = pd.concat([W[W.ms < mn("2026-11-23 20:00") * 60_000].iloc[::4], W[W.ms >= mn("2026-11-23 20:00") * 60_000]]); mk = K.Market(d); syms = mk.symbols(); mk.sym = {K.asset(x): x for x in syms}; mk.B = pd.read_pickle(os.path.expanduser("~/algopipe-news2/replay_bars.pkl")); uni = set(json.load(open(f"{K.TEXT}/universe.json"))); from core import read_post
    raw = {}
    for f in glob.glob(f"{K.TEXT}/raw/*.jsonl"):
        for x in map(json.loads, open(f)):
            if lo <= x["published_ms"] < hi and not x.get("edited"): raw.setdefault((x["source"], x["published_ms"]), []).append(x)
    sc = Scorer.__new__(Scorer); sc.d = os.path.expanduser("~/algopipe-news/model"); sc.tk = None; a, b, s1, s2, miss = [], [], [], [], []; emb = np.load(f"{E}/bge_target/e.npy", mmap_mode="r"); t0 = time.time()
    for (src, ms), w in W.groupby(["source", "ms"]):
        got = {}; B = (-(-ms // 60_000) + WAIT) // H4 * H4; mk.prepare(B)
        for x in raw.get((src, ms), []):
            r = read_post(x, uni)
            if not isinstance(r, str): got |= {o["coin"]: o for o in score(x, r[0], r[2], mk, None, sc, net)}
        for i, c in zip(w.index, w.asset):
            o = got.get(c, {})
            if "score" not in o: miss.append((src, c, o.get("drop"))); continue
            u, v = np.array([np.nan if z is None else z for z in o["x"]]), C.loc[i, net.names].to_numpy(float); k = np.isfinite(u) & np.isfinite(v); a.append(u); b.append(v); s1.append(net(sc.embed(o["text"]), np.where(k, u, np.nan))[0]); s2.append(net(emb[i], np.where(k, v, np.nan))[0])
    a, b, s1, s2 = map(np.array, (a, b, s1, s2)); dd = np.abs(a - b) / net.z["zsd"]; far = pd.DataFrame({"median": np.nanmedian(dd, 0), "p95": np.nanquantile(dd, .95, 0), "missing live": np.isnan(a).mean(0), "missing before": np.isnan(b).mean(0)}, index=net.names); print(far[(far.p95 > .05) | ((far["missing live"] - far["missing before"]).abs() > .02)].round(3).to_string()); o = {"rows": len(s1), "not scored live": len(miss), "first": [str(x) for x in miss[:5]], "score correlation": round(float(np.corrcoef(s1, s2)[0, 1]), 4), "median gap": round(float(np.median(np.abs(s1 - s2))), 4), "same side of the cut": round(float(((np.abs(s1) >= net.cut) == (np.abs(s2) >= net.cut)).mean()), 3), "seconds": round(time.time() - t0)}; bm = json.load(open(f"{d}/benchmark.json"))["early.py's calculation"]; ok = [o["score correlation"] >= .99, o["same side of the cut"] >= .97, all(x[2] == "no Binance perp" for x in miss), bm[2] >= .97]; o |= {"checks": ok, "verdict": "MATCH" if all(ok) else "NO MATCH"}; json.dump(o, open(f"{d}/replay.json", "w"), indent=1); print(json.dumps(o, indent=1)); print("HOUR REPLAY DONE")


# ------------------------------------------------------------ live
def alert(d, msg):
    from core import add_line
    add_line(f"{d}/alerts.jsonl", {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "msg": msg[:500]}); print(time.strftime("%H:%M:%S", time.gmtime()), "ALERT", msg[:500], flush=True)


def load(d):
    from core import Snaps, Closes, NC
    import market as K
    s = Snaps(K.SNAP); st = json.load(open(f"{d}/state.json")); b = Book(NC); w = st["book"]
    for k in ("news", "hedge", "px"):
        for c, v in w[k].items(): getattr(b, k)[s.col[c]] = v
    b.trades = [t | {"c": s.col[t["coin"]]} for t in w["trades"]]; b.members = [s.col[c] for c in w["members"]] if w["members"] else None; b.last = w["last"]; return s, Closes(f"{d}/closes.jsonl", s), st, b


def save(d, s, st, b):
    from core import dump
    nz = lambda v: {s.coins[i]: float(v[i]) for i in np.flatnonzero(np.nan_to_num(v[:len(s.coins)]))}; st["book"] = {"news": nz(b.news), "hedge": nz(b.hedge), "px": nz(b.px), "trades": [{k: v for k, v in t.items() if k != "c"} for t in b.trades], "members": [s.coins[i] for i in b.members] if b.members else None, "last": b.last}; dump(f"{d}/state.json", st)


def quote(s, m): a = s.at(m); return a, (a[:, 0], a[:, 1], a[:, 2], a[:, 3])


def funding(s, a, m):
    """Hourly funding settled after minute a and at or before m, read one minute before each hour."""
    from core import NC, FUND
    f = np.zeros(NC)
    if a is not None:
        for h in range(a // 60 * 60 + 60, m + 1, 60): q, _ = s.near(h - 1, (-1, -2, 1), m); f += np.nan_to_num(q[:, FUND]) if q is not None else 0
    return f


def scaling(s, C, b, m, extra=()):
    from core import NC
    W = np.full(NC, np.nan)
    for i in {t["c"] for t in b.trades} | set(extra): v = C.vol(s.coins[i], m); W[i] = min(.01 / v, CAP) if v else np.nan
    return W


def init(d):
    import hashlib, shutil; from core import dump, read_post, Snaps; import live as Lv, market as K
    assert not os.path.exists(f"{d}/state.json"), "already started"; man = json.load(open(f"{d}/model/manifest.json"))["sha256"]; assert all(hashlib.sha256(open(os.path.expanduser(f), "rb").read()).hexdigest() == h for f, h in man.items()), "model files changed"; shutil.copy2(os.path.expanduser("~/algopipe-news/closes.jsonl"), f"{d}/closes.jsonl"); uni = set(json.load(open(f"{K.TEXT}/universe.json"))); off, heads, now = {}, {}, int(time.time()) // 60 + 1
    for p in sorted([p for p in Lv.new_posts(d, off) if p["published_ms"] >= (now - 1560) * 60_000], key=lambda p: p["published_ms"]):
        x = read_post(p, uni)
        if not isinstance(x, str): heads[x[1]] = p["published_ms"]
    dump(f"{d}/state.json", {"start": now, "offsets": off, "heads": heads, "pending": [], "close": now // H4 * H4, "book": {"news": {}, "hedge": {}, "px": {}, "trades": [], "members": None, "last": None}}); dump(f"{d}/start.json", {"start": now, "close": now // H4 * H4, "code": open(f"{d}/code_commit").read().strip()}); print("start", time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)), "headlines", len(heads))


def step_(d, s, C, st, b, m, is4h, new):
    from core import add_line
    a, q = quote(s, m); r = b.step(m, q, scaling(s, C, b, m, [t["c"] for t in new]), funding(s, b.last, m), is4h, new); nz = lambda v: {s.coins[i]: float(v[i]) for i in np.flatnonzero(v)}; add_line(f"{d}/events.jsonl", {"m": m, "at": time.strftime("%Y-%m-%d %H:%M", time.gmtime(m * 60)), "close": is4h, "new": [{k: v for k, v in t.items() if k != "c"} for t in new], "row": r, "news": nz(b.news), "hedge": nz(b.hedge)}); return r


def wait_quote(d, m):
    from core import Snaps; import market as K
    while time.time() < m * 60 + 2: time.sleep(.5)
    for _ in range(40):
        s = Snaps(K.SNAP)
        if s.at(m) is not None: return s
        time.sleep(1)
    return None


def bars_at(d, B):
    """Market inputs prepared at close B: the bars news_market fetches at each close, or our own if they do not come."""
    import pandas as pd, market as K; mk = K.Market(d); src = os.path.expanduser("~/algopipe-news2/bars.pkl")
    for _ in range(18):
        try: mk.B = pd.read_pickle(src)
        except Exception: mk.B = None
        if mk.B is not None and mk.B.time.max() >= B: break
        time.sleep(5)
    if mk.B is None or mk.B.time.max() < B: mk = K.Market(d); mk.update(B); return mk
    mk.sym = {K.asset(x): x for x in mk.symbols()}; mk.prepare(B); return mk


def tick(d):
    import live as Lv, market as K; from core import read_post, add_line, Scorer, MID
    now = int(time.time()) // 60; s, C, st, b = load(d)
    for p in Lv.new_posts(d, st["offsets"]):
        if p.get("first_seen_ms") and p["published_ms"] >= st["start"] * 60_000: st["pending"].append({k: p.get(k) for k in ("source", "id", "published_ms", "first_seen_ms", "title", "text")})
    E = lambda p: -(-p["published_ms"] // 60_000) + WAIT; due = sorted([p for p in st["pending"] if E(p) <= now], key=lambda p: p["published_ms"]); T = now // H4 * H4; is4 = T > st["close"] and now > T
    if is4:                                                                    # the close first: new volatility, ended trades, new hedge coins
        a, _ = s.near(T, (1, -1, 2, 3, -2), now); s2 = wait_quote(d, now)
        if a is None or s2 is None:
            if now - T > 30: alert(d, f"close {T} has no quotes, positions carried on"); st["close"] = T; save(d, s, st, b)
            return
        s = s2; C.s = s; C.add(T, {c: float(f"{a[i, MID]:.8g}") for c, i in s.col.items() if np.isfinite(a[i, MID])}); r = step_(d, s, C, st, b, now, True, []); st["close"] = T; save(d, s, st, b); print(time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)), "close | net bps", round(r["net"] * 1e4, 2), "| coins", r["coins"], flush=True)
    if not due: save(d, s, st, b); return
    uni = set(json.load(open(f"{K.TEXT}/universe.json"))); rows = []
    for p in due:
        st["pending"].remove(p); x = read_post(p, uni); o = {"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p["first_seen_ms"], "E": E(p), "judged": now}
        if isinstance(x, str): add_line(f"{d}/posts.jsonl", o | {"drop": x}); continue
        last = st["heads"].get(x[1]); st["heads"][x[1]] = max(p["published_ms"], last or 0)
        if last is not None and p["published_ms"] - last < 86_400_000: add_line(f"{d}/posts.jsonl", o | {"drop": "repeat"}); continue
        if now - E(p) > 15: add_line(f"{d}/posts.jsonl", o | {"drop": "too late"}); continue
        rows.append((p, x[0], x[2]))
    st["heads"] = {h: t for h, t in st["heads"].items() if t > (now - 2880) * 60_000}; save(d, s, st, b)
    if not rows: return
    sc = Scorer.__new__(Scorer); sc.d = os.path.expanduser("~/algopipe-news/model"); sc.tk = None; net = K.Joint(f"{d}/model/joint.npz"); a = s.near(now, (-1, -2), now)[0]; hl = {c for c, i in s.col.items() if np.isfinite(a[i, MID])}; mks, new = {}, []
    for p, coins, full in rows:
        if not any(c in hl and c != "BTC" for c in coins): out = [{"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p["first_seen_ms"], "E": E(p), "coin": c, "drop": "not on Hyperliquid"} for c in coins if c != "BTC"]
        else:
            B = E(p) // H4 * H4; mks[B] = mks.get(B) or bars_at(d, B); out = score(p, coins, full, mks[B], hl, sc, net)
        for o in out:
            o["judged"] = now
            if "inputs failed" in o.get("drop", ""): alert(d, f"{o['coin']}: {o['drop']}")
            if "z" in o: o["exit"] = exit_of(o["E"]); new.append({"coin": o["coin"], "z": o["z"], "E": o["E"], "exit": o["exit"], "c": s.col[o["coin"]]})
            add_line(f"{d}/posts.jsonl", o)
    if new:
        m = int(time.time()) // 60 + 1; s = wait_quote(d, m)
        if s is None: alert(d, f"no quote for minute {m}: {len(new)} trades not started"); return
        C.s = s; r = step_(d, s, C, st, b, m, False, new); save(d, s, st, b); print(time.strftime("%Y-%m-%d %H:%M", time.gmtime(m * 60)), "started", [(t["coin"], round(t["z"], 2), f"{m - t['E']} min after the decision") for t in new], "| cost bps", round(-r["cost"] * 1e4, 2), flush=True)


def verify(d):
    """Scores again from the stored texts and inputs, every step again from the stored quotes and trades."""
    from core import lines, dump, Snaps, Closes, Scorer, NC; import market as K
    P, L = lines(f"{d}/posts.jsonl"), lines(f"{d}/events.jsonl"); net = K.Joint(f"{d}/model/joint.npz"); sc = Scorer.__new__(Scorer); sc.d = os.path.expanduser("~/algopipe-news/model"); sc.tk = None; bad = []; cut = time.time() // 60 - 2 * DAY
    for x in P:
        if "score" in x and x["E"] >= cut and abs(float(net(sc.embed(x["text"]), [np.nan if v is None else v for v in x["x"]])[0]) - x["score"]) > 1e-3: bad.append(f"score differs: {x['id']} {x['coin']}")
    s = Snaps(K.SNAP); C = Closes(f"{d}/closes.jsonl", s); b = Book(NC)
    for x in L:
        new = [t | {"c": s.col[t["coin"]]} for t in x["new"]]; r = b.step(x["m"], quote(s, x["m"])[1], scaling(s, C, b, x["m"], [t["c"] for t in new]), funding(s, b.last, x["m"]), x["close"], new)
        if abs(r["net"] - x["row"]["net"]) > 1e-9 or any(abs(b.news[s.col[c]] - v) > 1e-9 for c, v in x["news"].items()): bad.append(f"step differs: {x['at']}")
    G = [x["m"] // H4 for x in L if x["close"]]; miss = [g for g in range(G[0], G[-1]) if g not in set(G)] if G else []; o = {"at": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "posts": len(P), "steps": len(L), "missed closes": len(miss), "n_bad": len(bad), "bad": bad[:20]}; dump(f"{d}/verify.json", o); print(json.dumps(o), flush=True)
    if bad: alert(d, f"verify: {len(bad)} differences, first: {bad[0]}")


def status(d):
    from core import lines, dump
    st, P, L = json.load(open(f"{d}/state.json")), lines(f"{d}/posts.jsonl"), lines(f"{d}/events.jsonl"); day = {}
    for x in L: day.setdefault(time.strftime("%Y-%m-%d", time.gmtime((x["m"] - 2) * 60)), []).append(x["row"])
    f = lambda k: np.array([sum(r[k] for r in v) for v in day.values()]); v = f("net"); n = len(v); t = float(v.mean() / v.std(ddof=1) * n ** .5) if n > 2 and v.std() > 0 else None; o = {"since": time.strftime("%Y-%m-%d %H:%M", time.gmtime(st["start"] * 60)), "days": n} | {f"{k} %": round(float(f(k).sum() * 100), 3) if n else 0 for k in ("net", "news", "hedge", "funding", "cost")} | {"t": round(t, 2) if t else None, "posts seen": len({(x["source"], x["id"]) for x in P}), "scored": sum("score" in x for x in P), "traded": sum("z" in x for x in P), "waiting": len(st["pending"]), "positions": {k: round(x, 4) for k, x in st["book"]["news"].items()}, "probation": "dropped" if t and n >= 30 and t <= -1.5 else "promoted" if t and n >= 60 and t >= 2 else "on probation", "alerts": len(lines(f"{d}/alerts.jsonl")), "verify": json.load(open(f"{d}/verify.json")) if os.path.exists(f"{d}/verify.json") else None}; dump(f"{d}/status.json", o); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    mode, args = sys.argv[1], [os.path.expanduser(x) for x in sys.argv[2:]]
    try: {"freeze": freeze, "bench": bench, "replay": replay, "init": init, "tick": tick, "verify": verify, "status": status}[mode](*args)
    except Exception as e:
        if mode in ("init", "tick", "verify", "status"): alert(args[0], f"{mode} failed: {type(e).__name__}: {e}")
        raise
