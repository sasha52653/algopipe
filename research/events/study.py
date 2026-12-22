"""Announcement event study (protocol.json, frozen before any run). Usage: study.py OUT_DIR"""
import glob, io, json, os, re, sys, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
H = os.path.expanduser("~/algopipe-research"); RAW = f"{H}/btstore/snapshots/research-20261212-spot/raw"
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "protocol.json")))
HOLDS = P["holds_hours"]; MID, END = map(pd.Timestamp, P["split"]["second"]); START = pd.Timestamp(P["split"]["first"][0])
DIR = {"upbit_krw_listing": 1, "binance_spot_listing": 1, "bybit_perp_listing": 1, "binance_delist": -1, "bybit_delist": -1, "warning_tags": -1}


def base_of(sym):
    b = re.sub(r"(USDT|USDC|BUSD)$", "", sym); m = re.match(r"^(?:1000+|1M)([A-Z0-9]+)$", b)
    return m.group(1) if m else (b[1:] if b.startswith("k") and b[1:].isupper() else b)


def naive(x):
    return pd.to_datetime(x, utc=True).dt.tz_localize(None).astype("datetime64[ns]")


def family(r):
    t = r.title.lower()
    if r.venue == "upbit":
        if r.kind == "spot_listing": return "upbit_krw_listing" if "krw" in t or "원화" in t else None
        return "warning_tags" if r.kind in ("delist", "monitoring") else None
    if r.venue == "binance":
        if r.kind == "spot_listing": return "binance_spot_listing"
        if r.kind == "monitoring": return "warning_tags"
        if r.kind == "delist" and t.startswith("binance will delist") and not re.search(r"futures|margin|pair|earn|loan|convert|perpetual", t): return "binance_delist"
    if r.venue == "bybit":
        return {"perp_listing": "bybit_perp_listing", "delist": "bybit_delist"}.get(r.kind)


def events():
    d = pd.read_parquet(f"{H}/text/items.parquet"); d = d[(d.venue != "tg") & d.time_ok & (d.coins.str.len() > 0)].copy()
    d["published"] = d.published.astype("datetime64[ns]"); d["family"] = [family(r) for r in d.itertuples()]
    e = d[d.family.notna() & (d.published >= START) & (d.published < END)].explode("coins").rename(columns={"coins": "coin"})
    e = e[~e.coin.isin(["BTC", "ETH"])].sort_values("published"); keep, last = [], {}
    for r in e.itertuples():
        k = (r.family, r.coin); ok = k not in last or r.published - last[k] > pd.Timedelta(days=7); keep.append(ok)
        if ok: last[k] = r.published
    return e[keep][["family", "coin", "venue", "published", "title"]].reset_index(drop=True)


def fetch_day(job):
    """One symbol-day of 1m klines from data.binance.vision (404 -> empty), cached."""
    sym, day, cache = job; f = f"{cache}/{sym}-{day}.parquet"
    if os.path.exists(f): return f
    url = f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/1m/{sym}-1m-{day}.zip"
    for k in range(5):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=30).read())); t = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1], dtype=str)
            t = t[t[0].str.isdigit()]; r = pd.DataFrame({"time": pd.to_datetime(t[0].astype("int64"), unit="ms"), "open": t[1].astype(float)}); break
        except urllib.error.HTTPError as x:
            if x.code == 404: r = pd.DataFrame({"time": pd.to_datetime([]), "open": np.array([], float)}); break
            time.sleep(2 ** k)
        except Exception: time.sleep(2 ** k)
    else: raise RuntimeError(url)
    r.to_parquet(f + ".tmp"); os.replace(f + ".tmp", f); return f


def extra_prices(e, have, cols, out):
    """Event days for coins outside the 1m panel (the panel holds only the most liquid ~150)."""
    cache = f"{out}/klines"; os.makedirs(cache, exist_ok=True); D = pd.Timedelta
    b = pd.concat([pq.read_table(f, columns=["time", "instrument", "quote_volume"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet")) if f[-15:-8] >= "2022-12"])
    b = b[b.instrument.str.endswith("USDT")]; b["time"] = naive(b.time); b["sym"] = b.instrument.str.split(":").str[2]; b["coin"] = b.sym.map(base_of)
    g = {c: x for c, x in b.groupby("coin")}; jobs, want = set(), {}
    for r in e.itertuples():
        if r.coin not in g: continue
        x = g[r.coin]; x = x[(x.time >= r.published - D("32h")) & (x.time <= r.published)]
        if x.empty: continue
        ts = [getattr(r, c) for c in cols]
        if all((t, r.coin) in have for t in ts): continue
        sym = x.groupby("sym").quote_volume.sum().idxmax(); want.setdefault((sym, r.coin), set()).update(ts)
        jobs |= {(sym, f"{t:%Y-%m-%d}", cache) for t in ts}
    print("extra symbol-days", len(jobs), "symbols", len(want), flush=True)
    with ThreadPoolExecutor(8) as ex: files = dict(zip(jobs, ex.map(fetch_day, jobs)))
    o = []
    for (sym, coin), ts in want.items():
        k = pd.concat([pd.read_parquet(files[(sym, d, cache)]) for d in sorted({f"{t:%Y-%m-%d}" for t in ts})]); k["time"] = k.time.astype("datetime64[ns]")
        o.append(k[k.time.isin(list(ts))].assign(coin=coin))
    return pd.concat(o)


def main(out):
    os.makedirs(out, exist_ok=True); e = events(); D = pd.Timedelta
    e["pre"] = e.published.dt.floor("min") - D("5min"); e["day_before"] = e.published.dt.floor("min") - D("24h")
    e["in180"] = (e.published + D("180s")).dt.ceil("min"); e["in60"] = (e.published + D("60s")).dt.ceil("min")
    cols = ["pre", "day_before", "in180", "in60"]
    for a in ("in180", "in60"):
        for h in HOLDS: e[f"{a}_{h}"] = e[a] + D(hours=h); cols.append(f"{a}_{h}")
    need = pd.DatetimeIndex(np.unique(e[cols].values.ravel())); parts = []
    lab = need + D("1min")                                 # the panel stamps a 1m bar at its END: the open at T is in the bar stamped T + 1 min
    for day, ts in lab.to_series().groupby(lab.floor("D")):
        f = f"{RAW}/binance_archive/bars/1m/{day:%Y-%m-%d}.parquet"
        if not os.path.exists(f): print("missing day", day); continue
        t = pq.read_table(f, columns=["time", "instrument", "open"]); ty = t.schema.field("time").type
        w = pd.DatetimeIndex(ts.values); w = w.tz_localize("UTC") if getattr(ty, "tz", None) else w
        t = t.filter(pc.is_in(t["time"], value_set=pa.array(w).cast(ty))).to_pandas()
        parts.append(t.assign(time=naive(t.time) - D("1min")))
    p = pd.concat(parts); p = p[p.instrument.str.startswith("binance:perp:") & p.instrument.str.endswith("USDT")]
    p["coin"] = p.instrument.str.split(":").str[2].map(base_of)
    p = p[["time", "coin", "open"]]; x = extra_prices(e, set(zip(p.time, p.coin)), cols, out)
    p = pd.concat([p, x])
    px = p.pivot_table(index="time", columns="coin", values="open", aggfunc="first").sort_index()
    print("price matrix", px.shape, "events before price filter", e.family.value_counts().to_dict())
    get = lambda col: np.array([px.at[t, c] if t in px.index and c in px.columns else np.nan for t, c in zip(e[col], e.coin)])
    btc = lambda col: px["BTC"].reindex(e[col]).values
    ok = np.isfinite(get("day_before")) & np.isfinite(get("in180")); e["priced"] = ok
    print("priced", e[ok].family.value_counts().to_dict())
    # funding
    fl = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{RAW}/binance_archive/funding/-/*.parquet")) if f[-15:-8] >= "2022-12"])
    print("funding columns", list(fl.columns)); val = [c for c in fl.columns if "rate" in c.lower() or c == "value"][0]
    fl["time"] = naive(fl.time); fl = fl[fl.instrument.str.endswith("USDT")]; fl["coin"] = fl.instrument.str.split(":").str[2].map(base_of)
    fd = {c: (g.time.values, np.r_[0, np.cumsum(g[val].values)]) for c, g in fl.sort_values("time").groupby("coin")}
    def fund(c, a, b):
        if c not in fd: return 0.0
        t, s = fd[c]; i, j = np.searchsorted(t, [np.datetime64(a), np.datetime64(b)], side="right"); return s[j] - s[i]
    # Hyperliquid tradability
    hl = pd.concat([pq.read_table(f, columns=["time", "instrument", "volume"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/hyperliquid_s3/bars/4h/*.parquet"))])
    hl = hl[hl.volume > 0]; hl["time"] = naive(hl.time); hl["coin"] = hl.instrument.str.split(":").str[2].map(base_of)
    ht = {c: np.sort(g.time.values) for c, g in hl.groupby("coin")}
    e["on_hl"] = [c in ht and (np.searchsorted(ht[c], np.datetime64(t)) - np.searchsorted(ht[c], np.datetime64(t - D("24h")))) > 0 for c, t in zip(e.coin, e.published)]
    sgn = e.family.map(DIR).values; e["pre_move"] = sgn * ((get("in180") / get("pre")) - btc("in180") / btc("pre"))
    for a in ("in180", "in60"):
        for h in HOLDS:
            x = f"{a}_{h}"; rc, rb = get(x) / get(a) - 1, btc(x) / btc(a) - 1
            fr = np.array([fund(c, s, t) for c, s, t in zip(e.coin, e[a], e[x])])
            e[f"g_{x}"] = sgn * (rc - rb); e[f"n_{x}"] = sgn * (rc - rb - fr) - 0.004
            alt = (px.reindex(e[x]).values / px.reindex(e[a]).values - 1); e[f"alt_{x}"] = sgn * (rc - np.nanmean(alt, axis=1))
    e[ok].to_parquet(f"{out}/events.parquet"); v = e[ok]
    def st(s, x):
        r = s[["published", f"n_{x}", f"g_{x}", f"alt_{x}"]].dropna()
        if len(r) < 3: return {"n": len(r)}
        n = r[f"n_{x}"]; m = n.groupby(r.published.dt.floor("D")).mean()
        return {"n": len(r), "days": len(m), "net_bps": round(n.mean() * 1e4), "t": round(float(m.mean() / (m.std() / len(m) ** .5)), 2), "gross_bps": round(r[f"g_{x}"].mean() * 1e4),
                "vs_alts_bps": round(r[f"alt_{x}"].mean() * 1e4), "median_net": round(n.median() * 1e4), "win": round(float((n > 0).mean()), 2),
                "ex_top3": round(n.sort_values().iloc[:-3].mean() * 1e4) if len(r) > 5 else None, "net80": round(n.mean() * 1e4 - 40)}
    res = {}
    for f in DIR:
        s = v[v.family == f]; a, b, h_ = s[s.published < MID], s[s.published >= MID], s[s.on_hl]
        r = {"pre_move_bps_mean_median": [round(s.pre_move.mean() * 1e4), round(s.pre_move.median() * 1e4)], "holds": {}}
        for h in HOLDS:
            x = f"in180_{h}"; r["holds"][h] = {"first": st(a, x), "second": st(b, x), "hl": st(h_, x), "all": st(s, x), "fast60_all": st(s, f"in60_{h}")}
        best = max(HOLDS, key=lambda h: r["holds"][h]["first"].get("t", -99)); q = r["holds"][best]
        c1 = q["first"].get("t", -9) >= 2 and q["first"]["n"] >= 20; c2 = q["second"].get("t", -9) >= 1.65 and q["second"]["n"] >= 20 and q["second"]["net_bps"] > 0
        c3 = q["hl"].get("net_bps", -9) > 0 and q["hl"]["n"] >= 20
        r.update(chosen_hold=best, first_ok=c1, second_ok=c2, hl_ok=c3, passed=bool(c1 and c2 and c3)); res[f] = r
    json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=lambda o: o.item())
    for f, r in res.items():
        print(f"\n== {f} dir {DIR[f]} pre-move {r['pre_move_bps_mean_median']} chosen {r['chosen_hold']}h first {r['first_ok']} second {r['second_ok']} hl {r['hl_ok']} PASS {r['passed']}")
        for h, q in r["holds"].items():
            for k, z in q.items(): print(f"  {h:>2}h {k:10s}", " ".join(f"{a}={b}" for a, b in z.items()))


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
