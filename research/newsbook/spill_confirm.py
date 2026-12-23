"""spill_protocol.json amendment 2, on 2020-10 to 2023-11. Usage: spill_confirm.py EMBED_DIR"""
import io, os, sys, urllib.request, urllib.error, zipfile; from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; s = open(f"{here}/spill.py").read().split('{"prep": prep, "events"')[0]; sys.argv = ["spill.py", "none", E_]; exec(compile(s, "spill.py", "exec"), globals()); rows_()
CUT = pd.Timestamp("2023-11-15").value; Q = np.load(f"{OUT}/i.npz"); I = Q["I"]; k = np.flatnonzero((np.abs(jump[I]) >= 2) & (pub[I] < CUT)); I, pl, rho, Bn = I[k], Q["placebo"][k], Q["rho"][k], Q["B"][k]
par = {}                                                                    # a placebo coin counts for the group of the related coin it was matched to
for i, r, p, x in zip(I, Q["rank"][k], pl, rho):
    if p == 0: par[(i, r)] = x
rg_ = np.array([par.get((i, r), np.nan) for i, r in zip(I, Q["rank"][k])]); m0 = pm[I]; sg = np.sign(jump[I]); day = pub[I] // DAY; yr = year[I]; HZ = (60, 120, 240); OFF = [-5, 3, 4] + [4 + h for h in HZ]
q = pd.concat([pq.read_table(f, columns=["time", "instrument", "quote_volume"]).to_pandas() for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet")) if "2024" not in f and "2025" not in f and "2026" not in f]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); sym = {asset_of(i, {}): i.split(":")[2] for i in q.instrument.unique()}; q = q.drop_duplicates(["time", "asset"], keep="last"); V = q.pivot(index="time", columns="asset", values="quote_volume").rolling(42, min_periods=42).mean(); b0 = m0 // H4 * H4; TOP = {t: V.loc[t].dropna().sort_values().index[-20:].tolist() for t in np.unique(b0) if t in V.index}
want = {}                                                                   # (symbol, day) -> cached or archived
fday = lambda t: f"{pd.Timestamp(t):%Y-%m-%d}"; arch = {os.path.basename(f)[:10] for f in glob.glob(f"{N.RAW}/binance_archive/bars/1m/*.parquet")}
for t, b, c in zip(m0, b0, Bn):
    for d in {fday(t - 5 * MIN), fday(t + 244 * MIN)}:
        for x in [c] + TOP.get(b, []):
            if d not in arch: want[(sym[x], d)] = 1
miss = [w for w in want if not os.path.exists(f"{K}/{w[0]}-{w[1]}.parquet")]; print("jumps", len(np.unique(I)), "pairs", len(I), "| coin-days needed outside the archive", len(want), "to download", len(miss), flush=True)
def get(w):
    try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{w[0]}/1m/{w[0]}-1m-{w[1]}.zip", timeout=30).read()))
    except urllib.error.HTTPError as e: return 0 if e.code == 404 else -1
    except Exception: return -1
    x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1], low_memory=False); x = x[pd.to_numeric(x[0], errors="coerce").notna()].astype({0: "int64", 1: float}); pd.DataFrame({"time": pd.to_datetime(x[0], unit="ms").astype("datetime64[ms]"), "open": x[1]}).to_parquet(f"{K}/{w[0]}-{w[1]}.parquet"); return 1
with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); again = [w for w, x in zip(miss, r) if x < 0]; r2 = list(ex.map(get, again))
print("downloaded", sum(x == 1 for x in r + r2), "not in the archive", sum(x == 0 for x in r + r2), "failed", sum(x < 0 for x in r2), round(time.time() - T00), "s", flush=True); cache = {}
def series(x, d):
    if d in arch:
        if d not in cache: t_ = pq.read_table(f"{N.RAW}/binance_archive/bars/1m/{d}.parquet", columns=["time", "instrument", "close"]).to_pandas(); t_ = t_[~t_.instrument.str.contains("BUSD|USDC$|_")]; t_["asset"] = t_.instrument.map({i: asset_of(i, {}) for i in t_.instrument.unique()}); cache.clear() if len(cache) > 400 else None; cache[d] = {c: pd.Series(g.close.to_numpy(float), index=g.time.astype("int64").to_numpy()) for c, g in t_.groupby("asset")}      # stamped at its end: the price at that minute
        return cache[d].get(x)
    f = f"{K}/{sym[x]}-{d}.parquet"
    if (x, d) not in cache: cache[(x, d)] = (lambda k_: pd.Series(k_.open.to_numpy(float), index=k_.time.astype("datetime64[ns]").astype("int64").to_numpy()))(pd.read_parquet(f)) if os.path.exists(f) else None      # stamped at its start: the open is the price at that minute
    return cache[(x, d)]
def px(x, t): z = series(x, fday(t)); return float(z.get(t, np.nan)) if z is not None else np.nan
o = np.argsort(m0); g_ = {h: np.full(len(I), np.nan) for h in HZ}; dur = np.full(len(I), np.nan); hc = {}
for i in o:
    t = m0[i]
    if b0[i] not in TOP: continue
    if t not in hc: P = np.array([[px(x, t + z * MIN) for z in OFF] for x in TOP[b0[i]]]); hc[t] = {"d": np.nanmean(P[:, 1] / P[:, 0] - 1), **{h: np.nanmean(P[:, 3 + n] / P[:, 2] - 1) for n, h in enumerate(HZ)}}
    p = [px(Bn[i], t + z * MIN) for z in OFF]; dur[i] = sg[i] * (p[1] / p[0] - 1 - hc[t]["d"]) * 1e4
    for n, h in enumerate(HZ): g_[h][i] = np.clip(sg[i] * (p[3 + n] / p[2] - 1 - hc[t][h]) * 1e4, -3000, 3000)
def cl(v, m, c=0, d_=None):
    m = m & np.isfinite(v); v, d = v[m] - c, (day if d_ is None else d_)[m]
    if len(v) < 20: return None
    mu = v.mean(); e = pd.Series(v - mu).groupby(d).sum(); return round(float(mu), 1), round(float(mu / (np.sqrt((e ** 2).sum()) / len(v))), 2), len(v), len(np.unique(d))
r0 = pl == 0; up = sg > 0; J = r0 & up & (rho >= .25); PLC = ~r0 & up & (rg_ >= .25); print("prices found", round(float(np.isfinite(g_[240]).mean()), 3)); print("(mean bps, t, pairs, days)")
for lab, m in {"RULE: up, corr 0.25+": J, "placebo of the rule": PLC, "up, corr 0.4+": r0 & up & (rho >= .4), "up, corr 0.15-0.25": r0 & up & (rho < .25), "down, corr 0.25+": r0 & ~up & (rho >= .25), "rule 2020-21": J & (yr <= 2021), "rule 2022": J & (yr == 2022), "rule 2023": J & (yr == 2023), "rule, A = ETH": J & (a[I] == "ETH")}.items(): print(f"  {lab:22s} during {cl(dur, m)} | gross", {h: cl(g_[h], m) for h in HZ}, "| net 4h", cl(g_[240], m, 25), flush=True)
f = np.load(f"{OUT}/fast.npz"); j2 = jump[f["I"]]; m2 = (f["pl"] == 0) & (f["rho"] >= .25) & (j2 > 0); pool = cl(np.r_[g_[240][J] - 25, f["n240"][m2]], np.ones(int(J.sum() + m2.sum()), bool), 0, np.r_[day[J], f["day"][m2]]); x, y_, z_ = cl(g_[240], J), cl(g_[240], PLC), cl(g_[240], J, 25); conf = x[1] >= 1.65 and x[0] > (y_[0] if y_ else 0); trade = conf and z_[0] > 0 and pool[1] >= 1.96; print("pooled net, both samples", pool, "| verdict:", "TRADEABLE" if trade else "CONFIRMED, not tradeable" if conf else "NOT CONFIRMED"); print("CONFIRM DONE")
