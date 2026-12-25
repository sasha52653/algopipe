"""The news_market paper book (combined_protocol.json): at each 4-hour close, new posts x live market inputs -> frozen joint net -> positions and a 20-coin hedge.
Usage: market.py init|close|status DIR   (quotes come from news_jump's recorder in ~/algopipe-news/snap)"""
import csv, glob, json, math, os, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from core import Snaps, Closes, read_post, dump, add_line, lines, ceil_min, H4, DAY, NC, MID, BID, ASK, VLM, FUND, FEE, FLOOR, CAP
import feat as X_
TEXT = os.path.expanduser("~/algopipe-research/text"); SNAP = os.path.expanduser("~/algopipe-news/snap"); SCALE, HEDGE_N, HOLD = 0.12, 20, 1440; FAPI = "https://fapi.binance.com"; COLS = ["close", "high", "low", "volume", "quote_volume", "taker_buy_volume", "trades"]; NS = 60 * 10**9
asset = lambda sym: re.sub(r"^(1000000|1000|k)(?=[A-Z0-9])", "", re.sub(r"(USDT|USDC|BUSD)$", "", sym))


def get(path, tries=4, **q):
    u = f"{FAPI}/{path}" + ("?" + urllib.parse.urlencode(q) if q else "")
    for k in range(tries):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read())
        except Exception as e:
            if getattr(e, "code", 0) == 400 and path.startswith("futures/data"): return []      # outside the 30 days kept, or never recorded: a missing input
            err = e; time.sleep((20 if getattr(e, "code", 0) in (418, 429) else 1) * (k + 1))
    raise RuntimeError(f"{u}: {err}")


class Market:
    """Binance inputs as of a 4-hour close T (minutes since the epoch). Bars of every USDT perp are kept in DIR/bars.pkl and topped up at each close."""
    def __init__(self, d): self.p = f"{d}/bars.pkl"; self.B = pd.read_pickle(self.p) if os.path.exists(self.p) else None

    def symbols(self): return sorted(s["symbol"] for s in get("fapi/v1/exchangeInfo")["symbols"] if s["quoteAsset"] == "USDT" and "PERPETUAL" in s["contractType"] and s["status"] == "TRADING")

    def fetch(self, T, n, syms):
        def one(s):
            k = [x for x in get("fapi/v1/klines", symbol=s, interval="4h", limit=n, endTime=T * 60_000 - 1) if x[6] < T * 60_000]; time.sleep(.15 if n < 100 else .45); return pd.DataFrame({"time": [(x[6] + 1) // 60_000 for x in k], "asset": asset(s), "high": [float(x[2]) for x in k], "low": [float(x[3]) for x in k], "close": [float(x[4]) for x in k], "volume": [float(x[5]) for x in k], "quote_volume": [float(x[7]) for x in k], "trades": [float(x[8]) for x in k], "taker_buy_volume": [float(x[9]) for x in k]})
        with ThreadPoolExecutor(6) as ex: return pd.concat(list(ex.map(one, syms))).drop_duplicates(["time", "asset"], keep="last")

    def update(self, T, keep=True):
        syms = self.symbols(); self.sym = {asset(s): s for s in syms}; have = self.B is not None and T > self.B.time.max(); gap = (T - self.B.time.max()) // H4 if have else 0
        if have and 0 < gap <= 40:
            known = set(self.B.asset); q = [self.fetch(T, int(gap) + 2, [s for s in syms if asset(s) in known])]; new = [s for s in syms if asset(s) not in known]; q += [self.fetch(T, 230, new)] if new else []; self.B = pd.concat([self.B] + q).drop_duplicates(["time", "asset"], keep="last")
        elif self.B is None or gap > 40 or T < self.B.time.max(): self.B = self.fetch(T, 230, syms)
        self.B = self.B[self.B.time > T - 230 * H4]
        if keep: self.B.to_pickle(self.p + ".tmp"); os.replace(self.p + ".tmp", self.p)
        self.prepare(T)

    def prepare(self, T):
        g = np.arange(T - 229 * H4, T + 1, H4); P = {c: self.B.pivot(index="time", columns="asset", values=c).reindex(g) for c in COLS}
        if not np.isfinite(P["close"]["BTC"].iloc[-1]): raise RuntimeError("the bar closing now is not there yet")
        self.F, self.sig, self.adv, self.el = X_.bars(P); self.g = g; self.C = P["close"]; self.cols = {a: i for i, a in enumerate(self.C.columns)}

    def coin(self, a, T, pubs):
        """Inputs of coin a at close T for posts published at pubs (ms)."""
        s = self.sym[a]; m = 60_000; n = len(pubs); f = get("fapi/v1/fundingRate", symbol=s, startTime=(T - 9 * DAY) * m, endTime=T * m + 30_000, limit=1000); pr = [x for x in get("fapi/v1/premiumIndexKlines", symbol=s, interval="4h", limit=60, endTime=T * m - 1) if x[6] < T * m]; q = T - 5; O, L = [], []
        for h in (0, H4, DAY, 3 * DAY, 7 * DAY):
            r = get("futures/data/openInterestHist", symbol=s, period="5m", startTime=(q - h - 60) * m, endTime=(q - h) * m, limit=30); O += [(x["timestamp"], float(x["sumOpenInterest"]), float(x["sumOpenInterestValue"])) for x in r]
        for h in (0, DAY):
            r = get("futures/data/globalLongShortAccountRatio", symbol=s, period="5m", startTime=(q - h - 60) * m, endTime=(q - h) * m, limit=30); L += [(x["timestamp"], float(x["longShortRatio"])) for x in r]
        o = pd.DataFrame(O, columns=["t", "oi", "ou"]).merge(pd.DataFrame(L, columns=["t", "ls"]), how="outer", on="t").drop_duplicates("t").sort_values("t"); ti, ci = len(self.g) - 1, self.cols[a]; b0 = np.array([p // m // H4 * H4 for p in pubs]); T_ = np.full(n, T * NS); A = X_.pick(self.F, np.full(n, ti), np.full(n, ci))
        ns = lambda v: np.asarray(v, np.int64) * 10**6; tt = ns(o.t) if len(o) else np.array([], np.int64); ox = lambda k: o[k].ffill(limit=2).to_numpy(float); D = X_.deriv(T_, b0 * NS, np.full(n, self.adv.iloc[ti, ci]), (ns([x["fundingTime"] for x in f]), np.array([float(x["fundingRate"]) for x in f])), (ns([x[6] + 1 for x in pr]), np.array([float(x[4]) for x in pr])), (tt, ox("oi"), ox("ou"), ox("ls")))
        i0 = ((b0 - self.g[0]) // H4).astype(int); vol = self.sig.iloc[:, ci].to_numpy()[i0]; adv0 = self.adv.iloc[:, ci].to_numpy()[i0]; cp, bp, v8, im = np.zeros((3, n)), np.zeros((3, n)), np.zeros(n), np.zeros(n)
        for j, p in enumerate(pubs):
            pm = ceil_min(p); k, b = (get("fapi/v1/klines", symbol=y, interval="1m", startTime=(pm - 5) * m, limit=9) for y in (s, "BTCUSDT")); cp[:, j] = float(k[0][1]), float(k[8][1]), self.C.iloc[ti, ci]; bp[:, j] = float(b[0][1]), float(b[8][1]), self.C["BTC"].iloc[ti]; assert k[0][0] == (pm - 5) * m and k[8][0] == (pm + 3) * m
            u = np.array([[float(x[7]), float(x[5]), float(x[9])] for x in k[:8]]).sum(0); v8[j] = np.log((u[0] + 1) / (adv0[j] * 8 / 1440 + 1)); im[j] = 2 * u[2] / u[1] - 1 if u[1] > 0 else np.nan
        W = X_.post(np.array(pubs) * 10**6, T_, vol, cp, bp, v8, im); return pd.concat([A, D, W], axis=1), adv0, vol


class Joint:
    """The frozen net in numpy: both blocks to 24 numbers, joined, one hidden layer; 5 seeds averaged."""
    def __init__(self, path): z = np.load(path, allow_pickle=False); self.z = {k: z[k] for k in z.files}; self.cut = float(self.z["cut"]); self.names = [str(x) for x in self.z["names"]]

    def __call__(self, e, M):
        z = self.z; x = ((np.atleast_2d(e).astype(float) - z["xmu"]) / z["xsd"]).astype(np.float32); m = np.nan_to_num(np.clip((np.atleast_2d(M).astype(float) - z["zmu"]) / z["zsd"], -5, 5)).astype(np.float32); g = lambda v: v * .5 * (1 + np.vectorize(math.erf)(v / 2 ** .5)); p = 0
        for s in range(int(z["seeds"])): h = np.concatenate([g(m @ z[f"aw_{s}"].T + z[f"ab_{s}"]), g(x @ z[f"bw_{s}"].T + z[f"bb_{s}"])], 1); h = g(h @ z[f"hw_{s}"].T + z[f"hb_{s}"]); p = p + (h @ z[f"ow_{s}"].T + z[f"ob_{s}"])[:, 0]
        return (p / int(z["seeds"]) - z["m"]) / z["s"]


def recent_posts(T, now_ms, source=None):
    """Posts published in the 28 hours before T that were seen by now, oldest first, with the headline rule applied: [(post, coins, text)] for those entering at T, and the reasons for the others."""
    ps = []
    for f in sorted(glob.glob(f"{TEXT}/raw/*.jsonl")) if source is None else []:
        with open(f, "rb") as h: h.seek(max(os.path.getsize(f) - 4_000_000, 0)); b = h.read().split(b"\n")[0 if os.path.getsize(f) <= 4_000_000 else 1:]
        for x in b:
            if x.strip():
                try: p = json.loads(x)
                except ValueError: continue
                if p.get("first_seen_ms") and p["first_seen_ms"] <= now_ms: ps.append(p)
    ps = [p for p in (ps if source is None else source) if (T - 1680) * 60_000 <= p["published_ms"] <= (T - 3) * 60_000]; return sorted({(p["source"], p["id"]): p for p in ps[::-1]}.values(), key=lambda p: p["published_ms"])


def entering(ps, T, uni):
    last, out, drop = {}, [], []
    for p in ps:
        x = read_post(p, uni); mine = p["published_ms"] > (T - H4 - 3) * 60_000
        if isinstance(x, str): drop += [(p, x)] if mine else []; continue
        coins, head, full = x; prev = last.get(head); last[head] = p["published_ms"]
        if mine: (drop.append((p, "repeat")) if prev is not None and p["published_ms"] - prev < 86_400_000 else out.append((p, coins, full)))
    return out, drop


class Book:
    LED = ["time", "news", "hedge", "funding", "cost", "net", "net_market_hedge", "net_btc_hedge", "size", "coins", "posts"]
    def __init__(self, d, snaps, closes): self.d, self.s, self.c = d, snaps, closes

    def decide(self, T, now, traded, fill=None):
        """traded: [(coin, z, entry)] still running at T. Fills at the first quote after now."""
        s = self.s; a, ta = s.near(T, (1, -1, 2, 3, -2), now); q, tq = s.near(fill or now, (1, 2, 3, 4, 5), 10**12)
        if a is None or q is None: raise RuntimeError("no quotes at the close")
        self.c.add(T, {c: float(f"{a[i, MID]:.8g}") for c, i in s.col.items() if np.isfinite(a[i, MID])}); live = {}
        for c, z, e in traded: live.setdefault(c, []).append(z)
        news = {}
        for c, z in live.items():
            v = self.c.vol(c, T)
            if v and c in s.col and np.isfinite(a[s.col[c], MID]): news[c] = SCALE * float(np.mean(z)) * min(.01 / v, CAP)
        vol = np.where(np.isfinite(a[:, MID]) & (np.nan_to_num(a[:, VLM]) >= FLOOR), np.nan_to_num(a[:, VLM]), 0); top = [i for i in np.argsort(-vol)[:HEDGE_N] if vol[i] > 0]; net = sum(news.values()); hedge = {s.coins[i]: -net / len(top) for i in top} if abs(net) > 1e-12 else {}; prev = lines(f"{self.d}/decisions.jsonl")[-1:] ; row = dict.fromkeys(self.LED[1:], 0.0); P = prev[0] if prev else None; tot = lambda n, h: {c: n.get(c, 0) + h.get(c, 0) for c in set(n) | set(h)}; old = tot(P["news"], P["hedge"]) if P else {}; new = tot(news, hedge); ret = {}
        n0 = sum(P["news"].values()) if P else 0.0; alt = {"mk": 0.0, "btc": 0.0}
        if P and old:
            h, _ = s.near(P["T"], (1, -1, 2, 3, -2), now); fund = np.zeros(NC)
            for t in range(P["T"] + 60, T + 1, 60):
                f, _ = s.near(t - 1, (-1, -2, 1), now); fund += np.nan_to_num(f[:, FUND]) if f is not None else 0
            r = a[:, MID] / h[:, MID] - 1; r = np.where(np.isfinite(r), r, 0.0)
            for c, w in old.items(): i = s.col[c]; ret[c] = r[i]; row["funding"] -= w * fund[i]
            row["news"] = sum(w * ret[c] for c, w in P["news"].items()); row["hedge"] = sum(w * ret[c] for c, w in P["hedge"].items()); el = (np.nan_to_num(h[:, VLM]) >= FLOOR) & np.isfinite(h[:, MID]) & np.isfinite(a[:, MID]); b = s.col["BTC"]; fn = -sum(w * fund[s.col[c]] for c, w in P["news"].items()); mk, mf = float(np.clip(r[el], -.9, 3).mean()), float(fund[el].mean()); alt = {"mk": row["news"] + fn - n0 * mk + n0 * mf, "btc": row["news"] + fn - n0 * r[b] + n0 * fund[b]}; al = {"mk": mk, "btc": float(r[b])}
        else: al = {"mk": 0.0, "btc": 0.0}
        def trade(o, n):
            c_, fl = 0.0, {}
            for c in sorted(set(o) | set(n)):
                i = s.col[c]; d = n.get(c, 0.0) - o.get(c, 0.0) * (1 + ret.get(c, 0.0))
                if abs(d) < 1e-9: continue
                px = q[i, ASK if d > 0 else BID]; px = px if np.isfinite(px) else q[i, MID]; ok = np.isfinite(px) and np.isfinite(a[i, MID]); c_ += abs(d) * FEE + (d * (px / a[i, MID] - 1) if ok else abs(d) * 25e-4); fl[c] = [round(d, 8), float(px) if ok else None]
            return c_, fl
        c_all, fills = trade(old, new); c_news, _ = trade(P["news"] if P else {}, news); row["cost"] = -c_all; row["net"] = row["news"] + row["hedge"] + row["funding"] - c_all
        for k, nm in (("mk", "net_market_hedge"), ("btc", "net_btc_hedge")): row[nm] = alt[k] - c_news - 5e-4 * abs(net - n0 * (1 + al[k]))
        row["size"] = sum(map(abs, news.values())); row["coins"] = len(news); row["posts"] = len(traded); f = f"{self.d}/ledger.csv"; fresh = not os.path.exists(f); add_line(f"{self.d}/decisions.jsonl", {"T": T, "decided": now, "prices_at": [ta, tq], "news": news, "hedge": hedge, "fills": fills})
        with open(f, "a", newline="") as h_: w = csv.writer(h_); fresh and w.writerow(self.LED); w.writerow([str(np.datetime64(T, "m")).replace("T", " ")] + [f"{row[k]:.10g}" for k in self.LED[1:]])
        return news


def running(posts, T): return [(x["coin"], x["z"], x["entry"]) for x in posts if "z" in x and x["entry"] <= T < x["entry"] + HOLD]


def score_posts(d, T, rows, mk, scorer, net, hl, log=print):
    """One line per post and coin entering at T: inputs, score and, above the cut, the traded size z."""
    from embed import mask_for
    by, out = {}, []
    for p, coins, full in rows:
        for c in coins:
            if c != "BTC": by.setdefault(c, []).append((p, coins, full))
    def base(p, c, coins): return {"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p.get("first_seen_ms"), "coin": c, "coins": coins, "entry": T}
    def inputs(c):
        why = "not on Hyperliquid" if hl is not None and c not in hl else "no Binance perp" if c not in mk.cols or c not in mk.sym else None
        if why: return why, None
        try: return None, mk.coin(c, T, [p["published_ms"] for p, _, _ in by[c]])
        except Exception as e: return f"inputs failed: {type(e).__name__}: {str(e)[:120]}", None
    with ThreadPoolExecutor(6) as ex: got = dict(zip(by, ex.map(inputs, by)))
    for c, L in by.items():
        why, g = got[c]
        if g is not None: F, adv0, vol = g
        for j, (p, coins, full) in enumerate(L):
            o = base(p, c, coins)
            if why or not (adv0[j] >= FLOOR and vol[j] > 0): out.append(o | {"drop": why or "too little volume"}); continue
            t = mask_for(full[:1200], coins, c); x = F.iloc[j]; sc = float(net(scorer.embed(t), x[net.names].to_numpy(float))[0]); o |= {"text": t, "score": sc, "jump": float(x.jump), "adv": float(adv0[j]), "x": [None if not np.isfinite(v) else round(float(v), 6) for v in x[net.names]]}
            if abs(sc) >= net.cut: o["z"] = float(np.clip(sc, -3, 3))
            out.append(o)
    return out


def alert(d, msg): add_line(f"{d}/alerts.jsonl", {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "msg": msg[:500]}); print(time.strftime("%H:%M:%S", time.gmtime()), "ALERT", msg[:500], flush=True)


def parts(d):
    from core import Scorer
    s = Snaps(SNAP); sc = Scorer.__new__(Scorer); sc.d = os.path.expanduser("~/algopipe-news/model"); sc.tk = None; return s, Closes(f"{d}/closes.jsonl", s), sc, Joint(f"{d}/model/joint.npz")


def init(d):
    import hashlib, shutil
    assert not os.path.exists(f"{d}/start.json"), "already started"; man = json.load(open(f"{d}/model/manifest.json"))["sha256"]; assert all(hashlib.sha256(open(os.path.expanduser(f), "rb").read()).hexdigest() == h for f, h in man.items()), "model files changed"
    now = int(time.time()) // 60; T = now // H4 * H4; m = Market(d); m.update(T); shutil.copy2(os.path.expanduser("~/algopipe-news/closes.jsonl"), f"{d}/closes.jsonl"); dump(f"{d}/start.json", {"start": now, "last_close_before": T, "code": open(f"{d}/code_commit").read().strip()}); print("start", time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)), "bars", len(m.g), "coins", len(m.cols), "closes", len(lines(f"{d}/closes.jsonl")))


def close(d):
    t0 = time.time(); now = int(t0) // 60; T = now // H4 * H4; st = json.load(open(f"{d}/start.json")); done = {x["T"] for x in lines(f"{d}/decisions.jsonl")}
    if T in done or T <= st["last_close_before"]: return
    if now - T > 60: alert(d, f"close {T} skipped: {now - T} minutes late"); return
    while time.time() < T * 60 + 62: time.sleep(1)                              # posts of the last minutes and the closed bars arrive first
    s, C, sc, net = parts(d); mk = Market(d)
    for k in range(8):
        try: mk.update(T); break
        except RuntimeError as e:
            if k == 7: raise
            print("retry bars:", e, flush=True); time.sleep(10)
    log_ = lines(f"{d}/posts.jsonl"); raw = open(f"{TEXT}/universe.json").read(); a, _ = s.near(T, (1, -1, 2), now + 2); hl = {c for c, i in s.col.items() if np.isfinite(a[i, MID])}
    if not any(x["entry"] == T for x in log_):
        ps = recent_posts(T, int(time.time() * 1000)); rows, drop = entering(ps, T, set(json.loads(raw))); keep = [r for r in rows if r[0]["published_ms"] >= st["start"] * 60_000]; new = score_posts(d, T, keep, mk, sc, net, hl) + [{"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p["first_seen_ms"], "entry": T, "drop": w} for p, w in drop if p["published_ms"] >= st["start"] * 60_000]
        for x in new: add_line(f"{d}/posts.jsonl", x)
        log_ += new; bad = [x for x in new if "inputs failed" in x.get("drop", "")]
        if bad: alert(d, f"{len(bad)} posts without inputs, first: {bad[0]['coin']} {bad[0]['drop']}")
    fill = int(time.time()) // 60 + 1
    while time.time() < fill * 60 + 5: time.sleep(1)
    news = Book(d, Snaps(SNAP), C).decide(T, fill - 1, running(log_, T), fill); mine = [x for x in log_ if x["entry"] == T]; print(time.strftime("%Y-%m-%d %H:%M", time.gmtime(T * 60)), f"posts {len(mine)}, scored {sum('score' in x for x in mine)}, traded {sum('z' in x for x in mine)}, filled {fill - T} min after the close, {time.time() - t0:.0f} s | positions", {k: round(v, 4) for k, v in news.items()}, flush=True)


def verify(d):
    """Scores again from the stored text and inputs, positions and ledger again from the stored quotes and posts."""
    import tempfile, shutil
    s, C, sc, net = parts(d); P, D = lines(f"{d}/posts.jsonl"), lines(f"{d}/decisions.jsonl"); st = json.load(open(f"{d}/start.json")); bad = []; cut = int(time.time() // 60) - 2 * DAY
    for x in P:
        if "score" in x and x["entry"] >= max(cut, st.get("model_from", 0)) and abs(float(net(sc.embed(x["text"]), [np.nan if v is None else v for v in x["x"]])[0]) - x["score"]) > 1e-3: bad.append(f"score differs: {x['id']} {x['coin']}")
    tmp = tempfile.mkdtemp(); C2 = Closes(f"{tmp}/closes.jsonl", s); [C2.add(x["t"], x["mid"], False) for x in lines(f"{d}/closes.jsonl") if x["t"] <= st["last_close_before"]]; b = Book(tmp, s, C2)
    for x in D:
        n = b.decide(x["T"], x["decided"], running(P, x["T"]), x["decided"] + 1)
        if set(n) != set(x["news"]) or any(abs(n[c] - x["news"][c]) > 1e-9 for c in n): bad.append(f"positions differ: {x['T']}")
    if D and open(f"{d}/ledger.csv").read() != open(f"{tmp}/ledger.csv").read(): bad.append("ledger differs")
    shutil.rmtree(tmp); T = [x["T"] for x in D]; gaps = [t for t in range(T[0], T[-1], H4) if t not in set(T)] if T else []; o = {"at": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "posts": len(P), "decisions": len(D), "missed closes": len(gaps), "n_bad": len(bad), "bad": bad[:20]}; dump(f"{d}/verify.json", o); print(json.dumps(o), flush=True)
    if bad: alert(d, f"verify: {len(bad)} differences, first: {bad[0]}")


def status(d):
    st = json.load(open(f"{d}/start.json")); L = list(csv.DictReader(open(f"{d}/ledger.csv"))) if os.path.exists(f"{d}/ledger.csv") else []; P = lines(f"{d}/posts.jsonl"); D = lines(f"{d}/decisions.jsonl"); day = {}
    for x in L: day.setdefault(str(np.datetime64(x["time"], "m") - 1)[:10], []).append(x)
    q = lambda k: np.array([sum(float(x[k]) for x in v) for v in day.values()]); v = q("net"); n = len(v); t = float(v.mean() / v.std(ddof=1) * n ** .5) if n > 2 and v.std() > 0 else None; r = {"min_days": 30, "drop_t": -1.5, "promote_days": 60, "promote_t": 2.0}
    o = {"since": time.strftime("%Y-%m-%d %H:%M", time.gmtime(st["start"] * 60)), "days": n, "closes": len(L)} | {f"{k} %": round(float(q(k).sum() * 100), 3) if n else 0 for k in Book.LED[1:8]} | {"t": round(t, 2) if t else None, "posts scored": sum("score" in x for x in P), "traded": sum("z" in x for x in P), "positions": {k: round(x, 4) for k, x in D[-1]["news"].items()} if D else {}, "probation": "dropped" if t and n >= r["min_days"] and t <= r["drop_t"] else "promoted" if t and n >= r["promote_days"] and t >= r["promote_t"] else "on probation", "alerts": len(lines(f"{d}/alerts.jsonl")), "verify": json.load(open(f"{d}/verify.json")) if os.path.exists(f"{d}/verify.json") else None}; dump(f"{d}/status.json", o); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    d_ = os.path.expanduser(sys.argv[2])
    try: {"init": init, "close": close, "verify": verify, "status": status}[sys.argv[1]](d_)
    except Exception as e: alert(d_, f"{sys.argv[1]} failed: {type(e).__name__}: {e}"); raise
