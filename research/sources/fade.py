"""listings_protocol.json, amendment 1. Usage: fade.py TEXT_MORE_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); s = open(f"{here}/listings.py").read(); a = s.index("ev, last = [], {}"); exec(s[:a]); q7 = b.sort_values("time").groupby("c")[["time", "quote_volume"]].apply(lambda g: (g.time.to_numpy() // 10**6, np.r_[0, np.cumsum(g.quote_volume.to_numpy())])).to_dict() if False else None
V = pd.read_parquet(f"{O}/listings.parquet"); W = V[(V.g == "upbit") & V.hl & V.r180_4.notna()].copy()
bb = pd.concat([pq.read_table(f, columns=["time", "instrument", "quote_volume"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet"))]); bb = bb[~bb.instrument.str.contains("BUSD|USDC$|_")]; bb["sym"] = bb.instrument.str.split(":").str[2]; bb["c"] = bb.sym.str.replace("USDT$", "", regex=True).str.replace("^1000000|^10000|^1000", "", regex=True); bb["t"] = bb.time // 10**6; bb = bb.sort_values("t"); G = {c: (g.t.to_numpy(), g.quote_volume.to_numpy(float)) for c, g in bb.groupby("c")}; sym = bb.drop_duplicates("c", keep="last").set_index("c").sym.to_dict(); fst = {c: g[0][0] for c, g in G.items()}
def adv(c, t): x, v = G[c]; i = np.searchsorted(x, t, "right"); return float(v[max(i - 42, 0):i].mean() * 6) if i else np.nan
W["adv"] = [adv(c, t) for c, t in zip(W.c, W.t)]; thr = float(W.adv.quantile(.25)); allu = V[(V.g == "upbit") & V.r180_4.notna()].copy(); allu["adv"] = [adv(c, t) for c, t in zip(allu.c, allu.t)]; print("volume threshold $M", round(thr / 1e6, 1), "| 2024-26 Upbit events above it", int((allu.adv >= thr).sum()), "of", len(allu))
# helpers from listings.py
i0 = s.index("def get(w):"); i1 = s.index("with ThreadPoolExecutor"); exec(s[i0:i1]); day = lambda t: f"{pd.Timestamp(int(t), unit='ms'):%Y-%m-%d}"; i2 = s.index("C = {}\ndef px"); i3 = s.index("nm = json.load"); exec(s[i2:i3]); i4 = s.index("def cl(v, d):"); i5 = s.index("def row(q, k)"); exec(s[i4:i5])
sh = lambda q, k: -(q[k]) - 40; st = lambda v, d: "too few" if np.isfinite(v).sum() < 4 else {"net": cl(v, d), "median": round(float(np.nanmedian(v))), "win": round(float((v[np.isfinite(v)] > 0).mean()), 2), "without best 3": round(float(np.sort(v[np.isfinite(v)])[:-3].mean())), "worst 3": [round(float(x)) for x in np.sort(v[np.isfinite(v)])[:3]]}
print("seen, 2024-26, above the threshold, sell after 180 s, 4h:", st(sh(allu[allu.adv >= thr], "r180_4").to_numpy(), allu[allu.adv >= thr].d.to_numpy()), "\n   below it:", st(sh(allu[allu.adv < thr], "r180_4").to_numpy(), allu[allu.adv < thr].d.to_numpy()))
ev, last = [], {}; TK = re.compile(r"\(([A-Z0-9]{2,12})\)"); lo, hi = pd.Timestamp("2021-01-01").value // 10**6, pd.Timestamp("2024-03-16").value // 10**6
U = [json.loads(l) for l in open(f"{H}/text/raw/upbit__trade.jsonl")]
for x in sorted(U, key=lambda z: z["published_ms"]):
    t, h_ = x["published_ms"], x["title"]
    if not lo <= t < hi or not re.search(r"원화|KRW", h_) or not re.search(r"디지털\s*자산\s*추가|신규\s*거래지원|마켓\s*추가|상장", h_) or re.search(r"종료|유의|연기|변경|해제", h_): continue
    for c in dict.fromkeys(TK.findall(h_)):
        if c in ("BTC", "ETH", "KRW", "USDT") or c not in fst or fst[c] > t - DAY: continue
        if t - last.get(c, 0) > 7 * DAY: ev.append((c, t, h_[:70]))
        last[c] = t
N_ = pd.DataFrame(ev, columns=["c", "t", "s"]); N_["d"] = N_.t // DAY; N_["adv"] = [adv(c, t) for c, t in zip(N_.c, N_.t)]; print("check events with a perp", len(N_), "above the threshold", int((N_.adv >= thr).sum()), "by year", pd.to_datetime(N_.t, unit="ms").dt.year.value_counts().sort_index().to_dict()); want = {(z, day(t + k)) for c, t in zip(N_.c, N_.t) for z in (sym[c], "BTCUSDT") for k in (-5 * MIN, 0, 244 * MIN, 1444 * MIN)}; miss = [w for w in want if not os.path.exists(f"{K}/{w[0]}-{w[1]}.parquet")]
with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); print("coin-days fetched", r.count(1), "not there", r.count(0), "failed", r.count(-1), flush=True)
for dl in (3, 15, 60):
    e = (-(-(N_.t + 180_000) // MIN) * MIN).astype("int64") + (dl - 3) * MIN
    for h in (1, 4, 12, 24): N_[f"s{dl}_{h}"] = [-rel(c, i, i + h * 60 * MIN) - 40 for c, i in zip(N_.c, e)]
N_["pre"] = [rel(c, t // MIN * MIN - 5 * MIN, -(-(t + 180_000) // MIN) * MIN) for c, t in zip(N_.c, N_.t)]; Q = N_[N_.adv >= thr]; j = st(Q.s3_4.to_numpy(), Q.d.to_numpy()); print("\nCHECK 2021-01 to 2024-03, above the threshold, sell after 180 s, 4h:", j, "| jump before entry, median", round(float(Q.pre.median()))); ok = j["net"] and j["net"][2] >= 20 and j["net"][0] > 0 and j["net"][1] >= 1.65 and j["without best 3"] > 0; print("verdict:", "CONFIRMED" if ok else "NOT CONFIRMED")
for k in ("s3_1", "s3_12", "s3_24", "s15_4", "s60_4"): print("  ", k, st(Q[k].to_numpy(), Q.d.to_numpy()))
Y = pd.to_datetime(Q.t, unit="ms").dt.year; print("   by year", {int(y): cl(Q.s3_4[Y == y].to_numpy(), Q.d[Y == y].to_numpy()) or (round(float(Q.s3_4[Y == y].mean())), int((Y == y).sum())) for y in sorted(Y.unique())}); print("   below the threshold", st(N_[N_.adv < thr].s3_4.to_numpy(), N_[N_.adv < thr].d.to_numpy()))
# 2024-26 at Hyperliquid quotes
nm = json.load(open(f"{E}/hlmin/names.json")); mid, bid, ask = (np.load(f"{E}/hlmin/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); b0 = pd.Timestamp("2023-11-15").value // 10**6; jb = nm.index("BTC"); f = pd.concat([pq.read_table(x, columns=["time", "instrument", "rate"]).to_pandas() for x in sorted(glob.glob(f"{RAW}/hyperliquid_api/funding/**/*.parquet", recursive=True))]) if glob.glob(f"{RAW}/hyperliquid_api/funding/**/*.parquet", recursive=True) else None
if f is not None: f["c"] = f.instrument.str.split(":").str[-1].str.replace(r"^k(?=[A-Z])", "", regex=True); f["t"] = (f.time if f.time.dtype == np.int64 else pd.to_datetime(f.time).astype("datetime64[ns]").astype("int64")) // 10**6; FU = {c: (g.t.to_numpy(), g.rate.to_numpy(float)) for c, g in f.sort_values("t").groupby("c")}
print("\nHyperliquid bid and ask, 9 bps fees on the coin and 9 on the hedge, funding received or paid:")
for dl in (3, 15, 60):
    for h in (1, 4, 12, 24):
        o, dd, fd = [], [], []
        for c, t in zip(W.c, W.t):
            i = int(-(-(t + dl * MIN - b0) // MIN)); k = i + h * 60; jc = nm.index(c); q = lambda A, m, z: next((float(A[m + n, z]) for n in range(3) if m + n < len(A) and np.isfinite(A[m + n, z])), np.nan); en, ex_ = q(bid, i, jc), q(ask, k, jc); g = 1 - ex_ / en; hb = q(ask, k, jb) / q(ask, i, jb) - 1; ft = 0.0
            if f is not None and c in FU: x, v = FU[c]; ft = float(v[(x > b0 + i * MIN) & (x <= b0 + k * MIN)].sum())
            o.append((g + hb + ft) * 1e4 - 18); dd.append(t // DAY); fd.append(ft * 1e4)
        print(f"   sell after {dl:2d} min, {h:2d}h:", st(np.array(o), np.array(dd)), "| funding", round(float(np.mean(fd))))
print("FADE DONE")
