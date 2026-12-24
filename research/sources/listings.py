"""listings_protocol.json. Usage: listings.py TEXT_MORE_DIR"""
import glob, io, json, os, re, sys, urllib.error, urllib.request, zipfile; from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyarrow.parquet as pq
O = os.path.expanduser(sys.argv[1]); H = os.path.expanduser("~/algopipe-research"); K = f"{H}/events/klines"; RAW = f"{H}/btstore/snapshots/research-20261212-spot/raw"; E = f"{H}/text/embed"; MIN = 60_000; DAY = 1440 * MIN
L = {}
for l in open(f"{O}/raw/tg__NewListingsFeed.jsonl"): x = json.loads(l); L[x["id"]] = x
def group(s):
    s = s.lower()
    if "bithumb" in s: return "bithumb"
    if "upbit" in s: return "upbit"
    if "robinhood" in s or ("coinbase" in s and "international" not in s and "futures" not in s): return "us"
    for k in ("binance alpha", "binance futures", "binance spot", "bybit", "okx"):
        if k in s: return k
b = pd.concat([pq.read_table(f, columns=["time", "instrument", "quote_volume"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet")) if os.path.basename(f) >= "2024-02"]); b = b[~b.instrument.str.contains("BUSD|USDC$|_")]; b["sym"] = b.instrument.str.split(":").str[2]; b["c"] = b.sym.str.replace("USDT$", "", regex=True).str.replace("^1000000|^10000|^1000", "", regex=True); fst = b.groupby("c").time.min().to_dict(); sym = b.drop_duplicates("c", keep="last").set_index("c").sym.to_dict()
ev, last = [], {}
for x in sorted(L.values(), key=lambda q: q["published_ms"]):
    s = x["text"].split("\n")[0]; g = group(s); t = x["published_ms"]
    if g is None or t >= pd.Timestamp("2026-12-22").value // 10**6: continue
    for c in dict.fromkeys(z.upper() for z in re.findall(r"\$([A-Za-z0-9]{2,15})", s)):
        if c in ("BTC", "ETH") or c not in fst or fst[c] // 10**6 > t - DAY: continue
        if t - last.get((g, c), 0) > 7 * DAY: ev.append((g, c, t, s[:80], bool(x["edited"])))
        last[(g, c)] = t
V = pd.DataFrame(ev, columns=["g", "c", "t", "s", "edited"]); print("events with a perp trading 24h before", V.g.value_counts().to_dict(), flush=True); day = lambda t: f"{pd.Timestamp(int(t), unit='ms'):%Y-%m-%d}"; want = {(s, day(t + d)) for c, t in zip(V.c, V.t) for s in (sym[c], "BTCUSDT") for d in (-5 * MIN, 0, 3 * MIN + 1440 * MIN, 244 * MIN)}; miss = [w for w in want if not os.path.exists(f"{K}/{w[0]}-{w[1]}.parquet")]
def get(w):
    for _ in range(3):
        try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{w[0]}/1m/{w[0]}-1m-{w[1]}.zip", timeout=30).read())); x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1], low_memory=False); x = x[pd.to_numeric(x[0], errors="coerce").notna()].astype({0: "int64", 1: float}); pd.DataFrame({"time": pd.to_datetime(x[0], unit="ms").astype("datetime64[ms]"), "open": x[1]}).to_parquet(f"{K}/{w[0]}-{w[1]}.parquet"); return 1
        except urllib.error.HTTPError as e:
            if e.code == 404: return 0
        except Exception: pass
    return -1
with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); print("coin-days", len(want), "fetched", r.count(1), "not there", r.count(0), "failed", r.count(-1), flush=True)
C = {}
def px(s, t):
    k = (s, day(t))
    if k not in C: f = f"{K}/{k[0]}-{k[1]}.parquet"; C[k] = (lambda d: dict(zip(d.time.astype("datetime64[ms]").astype("int64").to_numpy(), d.open.to_numpy(float))))(pd.read_parquet(f)) if os.path.exists(f) else {}
    return C[k].get(int(t), np.nan)
rel = lambda c, i, j: ((px(sym[c], j) / px(sym[c], i) - 1) - (px("BTCUSDT", j) / px("BTCUSDT", i) - 1)) * 1e4
nm = json.load(open(f"{E}/hlmin/names.json")); VL = np.load(f"{E}/hlmin/vol24.npy", mmap_mode="r"); b0 = pd.Timestamp("2023-11-15").value // 10**6
def on_hl(c, t): h = min((t - b0) // (60 * MIN), len(VL) - 1); return c in nm and np.nan_to_num(np.nanmax(np.nan_to_num(np.array(VL[max(h - 48, 0):h + 1, nm.index(c)], float)))) >= 2e5
for dl in (60, 180):
    e = (-(-(V.t + dl * 1000) // MIN) * MIN).astype("int64"); V[f"pre{dl}"] = [rel(c, t // MIN * MIN - 5 * MIN, i) for c, t, i in zip(V.c, V.t, e)]
    for h in (1, 4, 24): V[f"r{dl}_{h}"] = [rel(c, i, i + h * 60 * MIN) for c, i in zip(V.c, e)]
V["hl"] = [on_hl(c, t) for c, t in zip(V.c, V.t)]; V["d"] = V.t // DAY; mid = pd.Timestamp("2025-08-01").value // 10**6
def cl(v, d):
    m = np.isfinite(v); v, d = np.asarray(v)[m], np.asarray(d)[m]
    if len(v) < 8: return None
    mu = v.mean(); q = pd.Series(v - mu).groupby(d).sum(); return round(float(mu)), round(float(mu / (np.sqrt((q ** 2).sum()) / len(v))), 2), len(v)
def row(q, k): v = q[k] - 40; o = np.sort(v[np.isfinite(v)]); return {"net": cl(v, q.d), "1st half": cl(v[q.t < mid], q.d[q.t < mid]), "2nd half": cl(v[q.t >= mid], q.d[q.t >= mid]), "on HL": cl(v[q.hl], q.d[q.hl]), "median": round(float(np.median(o))) if len(o) else None, "win": round(float((o > 0).mean()), 2) if len(o) else None, "without best 3": round(float(o[:-3].mean())) if len(o) > 8 else None}
out = {}
for g in ("bithumb", "us", "upbit", "binance spot", "binance futures", "binance alpha", "bybit", "okx"):
    q = V[V.g == g]; print(f"\n== {g}: {int(q.r60_1.notna().sum())} priced | already moved by the entry, median and mean bps: after 60s {np.nanmedian(q.pre60):.0f} / {np.nanmean(q.pre60):.0f}, after 180s {np.nanmedian(q.pre180):.0f} / {np.nanmean(q.pre180):.0f}")
    for dl in (60, 180):
        for h in (1, 4, 24): out[f"{g} {dl}s {h}h"] = o = row(q, f"r{dl}_{h}"); print(f"   entry {dl:3d}s hold {h:2d}h", o)
def verdict(o): return bool(o["net"] and o["net"][0] > 0 and o["net"][1] >= 2.24 and o["1st half"] and o["1st half"][0] > 0 and o["2nd half"] and o["2nd half"][0] > 0 and o["without best 3"] > 0 and o["on HL"] and o["on HL"][2] >= 20 and o["on HL"][0] > 0)
for g in ("bithumb", "us"): print(g, "| fast (60 s):", "TRADEABLE FAST" if verdict(out[f"{g} 60s 1h"]) else "FAIL", "| now (180 s):", "TRADEABLE NOW" if verdict(out[f"{g} 180s 1h"]) else "FAIL")
u = V[V.g == "us"]; [print("  ", k, row(u[u.s.str.lower().str.contains(p)], "r60_1")) for k, p in (("Coinbase roadmap", "roadmap"), ("Coinbase listed", "listed on coinbase"), ("Robinhood", "robinhood"))]; V.to_parquet(f"{O}/listings.parquet"); json.dump(out, open(f"{O}/listings.json", "w"), indent=1, default=str); print("LISTINGS DONE")
