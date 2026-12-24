"""Score candidate Telegram channels on three weeks of posts against the sources in use: posts about a tradable coin, price jumps at the post, news our sources did not have, lead time. Scoring only.
Usage: tg_score.py PROBE_DIR"""
import glob, io, json, os, re, sys, time, urllib.error, urllib.request, zipfile; from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path[:0] = [os.path.expanduser("~/algopipe-research/text/code")]; from textsrc import coins_in
O = os.path.expanduser(sys.argv[1]); TX = os.path.expanduser("~/algopipe-research/text"); K = os.path.expanduser("~/algopipe-research/events/klines"); uni = set(json.load(open(f"{TX}/universe.json"))); MIN = 60_000; now = time.time() * 1000; LO, HI = now - 21 * 864e5, (int(now // 864e5)) * 864e5 - 65 * MIN; KO, ZH = re.compile("[\uac00-\ud7af]"), re.compile("[\u4e00-\u9fff]")
import hashlib; hl = json.load(open(os.path.expanduser("~/algopipe-news/snap/coins.json"))); hl = set(hl if isinstance(hl, list) else hl.get("coins", hl.keys())); hl = {re.sub(r"^k(?=[A-Z])", "", str(x)) for x in hl}
def rows(ps, own):
    o, seen = [], {}
    for p in sorted(ps, key=lambda q: q["published_ms"]):
        if not LO <= p["published_ms"] <= HI: continue
        full = ((p.get("title") or "") + "\n" + (p.get("text") or "")).strip(); c = coins_in(full, p["source"].split(":")[0], uni); o.append((p["source"], p["published_ms"], None, full))
        if 1 <= len(c) <= 5 and c != ["BTC"]:
            for x in c:
                if x in hl and x != "BTC" and p["published_ms"] - seen.get((p["source"], x, full[:60]), 0) > 3 * 36e5: seen[(p["source"], x, full[:60])] = p["published_ms"]; o.append((p["source"], p["published_ms"], x, full))
    return pd.DataFrame(o, columns=["s", "t", "c", "x"])
cur = rows([json.loads(l) for f in glob.glob(f"{TX}/raw/*.jsonl") for l in open(f)], True); cur = cur.drop_duplicates(["s", "t", "c", "x"]); cand = rows([json.loads(l) for f in glob.glob(f"{O}/raw/*.jsonl") for l in open(f)], False); al = pd.concat([cur.assign(own=True), cand.assign(own=False)], ignore_index=True); q = al[al.c.notna()].reset_index(drop=True); print("posts", len(al[al.c.isna()]), "coin posts", len(q), "coins", q.c.nunique(), flush=True)
raw4 = sorted(glob.glob(os.path.expanduser("~/algopipe-research/btstore/snapshots/research-20261212-spot/raw/binance_archive/bars/4h/2026-1*.parquet"))); b = pd.concat([pd.read_parquet(f, columns=["time", "instrument", "close"]) for f in raw4]); b = b[~b.instrument.str.contains("BUSD|USDC$|_")]; b["sym"] = b.instrument.str.split(":").str[2]; b["c"] = b.sym.str.replace("USDT$", "", regex=True).str.replace("^1000000|^10000|^1000", "", regex=True); sym = b.drop_duplicates("c", keep="last").set_index("c").sym.to_dict(); vol = b.sort_values("time").groupby("c").close.apply(lambda v: v.pct_change().tail(180).std()).to_dict(); q["ok"] = q.c.isin(sym); day = lambda t: f"{pd.Timestamp(int(t), unit='ms'):%Y-%m-%d}"
rg = np.random.default_rng(0); rnd = q[q.ok].sample(min(1500, int(q.ok.sum())), random_state=0).copy(); rnd["t"] = rg.integers(int(LO), int(HI), len(rnd)); rnd["s"] = "random times"; rnd["own"] = True; Z = pd.concat([q[q.ok], rnd], ignore_index=True); want = {(sym[c], day(t + d * MIN)) for c, t in zip(Z.c, Z.t) for d in (-35, 65)} | {("BTCUSDT", day(t + d * MIN)) for t in Z.t for d in (-35, 65)}; miss = [w for w in want if not os.path.exists(f"{K}/{w[0]}-{w[1]}.parquet")]; print("coin-days", len(want), "to fetch", len(miss), flush=True)
def get(w):
    for _ in range(2):
        try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{w[0]}/1m/{w[0]}-1m-{w[1]}.zip", timeout=30).read())); x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1], low_memory=False); x = x[pd.to_numeric(x[0], errors="coerce").notna()].astype({0: "int64", 1: float}); pd.DataFrame({"time": pd.to_datetime(x[0], unit="ms").astype("datetime64[ms]"), "open": x[1]}).to_parquet(f"{K}/{w[0]}-{w[1]}.parquet"); return 1
        except urllib.error.HTTPError as e:
            if e.code == 404: return 0
        except Exception: pass
    return -1
with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); print("fetched", r.count(1), "missing", r.count(0), "failed", r.count(-1), flush=True)
C = {}
def px(s, t):
    k = (s, day(t))
    if k not in C: f = f"{K}/{k[0]}-{k[1]}.parquet"; C[k] = (lambda d: dict(zip(d.time.astype("datetime64[ms]").astype("int64").to_numpy(), d.open.to_numpy(float))))(pd.read_parquet(f)) if os.path.exists(f) else {}
    return C[k].get(int(t), np.nan)
def mv(c, m, a, b_): return (px(sym[c], m + b_ * MIN) / px(sym[c], m + a * MIN)) - (px("BTCUSDT", m + b_ * MIN) / px("BTCUSDT", m + a * MIN))
m = (-(-Z.t // MIN) * MIN).astype("int64"); Z["j"] = [mv(c, t, -5, 3) for c, t in zip(Z.c, m)]; Z["pre"] = [mv(c, t, -35, -5) for c, t in zip(Z.c, m)]; Z["aft"] = [mv(c, t, 3, 60) for c, t in zip(Z.c, m)]; Z["v"] = Z.c.map(vol); Z["u"] = (Z.j / (Z.v * (8 / 240) ** .5)).abs(); Z["pu"] = (Z.pre / (Z.v * (30 / 240) ** .5)).abs()
ow = {c: np.sort(g.t.to_numpy()) for c, g in q[q.own].groupby("c")}
def novel(c, t): a = ow.get(c, np.array([])); return not ((a >= t - 6 * 36e5) & (a <= t + 36e5)).any()
def lead(c, t):                                                            # minutes to the nearest later-or-earlier post of our sources on the same coin within 3 hours
    a = ow.get(c, np.array([])); a = a[np.abs(a - t) <= 3 * 36e5]; return (a[np.abs(a - t).argmin()] - t) / MIN if len(a) else np.nan
Z["new"] = [novel(c, t) for c, t in zip(Z.c, Z.t)]; Z["lead"] = [lead(c, t) for c, t in zip(Z.c, Z.t)]; J = Z[Z.u >= 2]; oj = {c: np.sort(g.t.to_numpy()) for c, g in J[J.own & (J.s != "random times")].groupby("c")}; J = J.assign(newj=[not (np.abs(oj.get(c, np.array([-1e18])) - t) <= 36e5).any() for c, t in zip(J.c, J.t)]); D = 20; n = al[al.c.isna()]; kor = n.groupby("s").x.apply(lambda v: v.str.contains(KO).mean()); zh = n.groupby("s").x.apply(lambda v: v.str.contains(ZH).mean())
T = pd.DataFrame({"own": al.groupby("s").own.first(), "posts/day": n.groupby("s").size() / D, "coin posts/day": q.groupby("s").size() / D, "coins": q.groupby("s").c.nunique(), "ETH/SOL/XRP share": q.groupby("s").c.apply(lambda v: v.isin(["ETH", "SOL", "XRP"]).mean()), "jump share": Z[Z.u.notna()].groupby("s").u.apply(lambda v: (v >= 2).mean()), "jumps/week": J.groupby("s").size() / D * 7, "jumps ours missed/week": J.groupby("s").newj.sum() / D * 7, "moved before": J.groupby("s").pu.apply(lambda v: (v >= 2).mean()), "new coin posts": Z.groupby("s").new.mean(), "median lead, min": Z.groupby("s").lead.median(), "korean": kor, "chinese": zh}).fillna({"own": True}); T = T.sort_values(["own", "jumps/week"], ascending=[True, False]).round(2); pd.set_option("display.width", 260); print(T.to_string())
J.sort_values("u", ascending=False).to_parquet(f"{O}/jumps.parquet"); Z.to_parquet(f"{O}/scored.parquet"); print("\nbiggest jumps our sources did not have:"); jj = J[~J.own & J.newj].sort_values("u", ascending=False).drop_duplicates(["c"]).head(25); [print(f"  {pd.Timestamp(int(r.t), unit='ms'):%d %b %H:%M} {r.s[3:]:20s} {r.c:8s} {r.j * 100:+.1f}% in 8 min, then {r.aft * 100:+.1f}% in the next hour | {r.x[:110]!r}") for r in jj.itertuples()]; print("SCORE DONE")
