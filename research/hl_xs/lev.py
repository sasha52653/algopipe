"""Test 4: leverage the HL top-5 book survives, re-marking its worst days and max-drawdown episode at 1-minute resolution
(Binance 1m prices of the same coins). Maintenance margin per coin = 1/(2 x HL max leverage).  -> out/results_valid_leverage.json"""
import io, json, os, urllib.request, zipfile, concurrent.futures as cf
import numpy as np, pandas as pd
MP = {k: v["symbol"] for k, v in json.load(open("data/bnc/map.json")).items() if v}
W = json.load(open("out/valid/worst.json")); book = json.load(open("out/results_hlbook.json"))["book"]
os.makedirs("data/m1lev", exist_ok=True)
def get1m(sym, day):
    p = f"data/m1lev/{sym}_{day}.csv"
    if os.path.exists(p): return pd.read_csv(p, index_col=0, parse_dates=True)["c"].astype(float)
    try: b = urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/1m/{sym}-1m-{day}.zip", timeout=60).read()
    except Exception: pd.DataFrame({"c": []}).to_csv(p); return pd.Series(dtype=float)
    z = zipfile.ZipFile(io.BytesIO(b)); d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    s = pd.Series(d[4].values, index=pd.to_datetime(d[0].values + 60000, unit="ms", utc=True), name="c")      # close time of each minute
    s.to_frame().to_csv(p); return s
pos = {pd.Timestamp(t): v for t, v in W["positions"].items()}
coins = sorted({c for v in pos.values() for c in v}); days = W["days"]
jobs = [(MP[c], d) for c in coins if c in MP for d in days]
with cf.ThreadPoolExecutor(16) as ex: px = dict(zip(jobs, ex.map(lambda j: get1m(*j), jobs)))
m1 = {c: pd.concat([px[(MP[c], d)] for d in days if (MP[c], d) in px]).sort_index() for c in coins if c in MP}
path4 = pd.Series({pd.Timestamp(t): v for t, v in W["path_4h"].items()}).sort_index()
mmr = {c: 1 / (2 * (book.get(c, {}).get("maxLev") or 5)) for c in coins}
rows, cover = [], []
bars = sorted(pos)
for t in bars:
    w = pos[t]; nxt = t + pd.Timedelta(hours=4)
    base = path4.get(t, np.nan)
    if not np.isfinite(base): continue
    mins = pd.date_range(t + pd.Timedelta(minutes=1), nxt, freq="1min")
    pnl = np.zeros(len(mins)); g_cov = 0.0; frac = np.arange(1, len(mins) + 1) / len(mins)
    for c, wt in w.items():
        c4 = W["close_4h"].get(c, {}); h0, h1 = c4.get(str(t)), c4.get(str(nxt))
        r_hl = (h1 / h0 - 1) if h0 and h1 else 0.0
        s = m1.get(c); use = False
        if s is not None and not s.empty:
            s0, s1 = s.asof(t), s.asof(nxt); seg = s.reindex(mins).ffill()
            use = bool(np.isfinite(s0) and np.isfinite(s1) and not seg.isna().any() and abs((s1 / s0 - 1) - r_hl) < 0.02)
        if use:
            pnl += wt * (seg.values.astype(float) / float(s0) - 1); g_cov += abs(wt)          # Binance minute path, only where it agrees with HL over the bar
        else:
            pnl += wt * r_hl * frac                                      # otherwise: HL bar return spread evenly over the bar
    cover.append(g_cov / max(sum(abs(v) for v in w.values()), 1e-12))
    m = sum(abs(wt) * mmr[c] for c, wt in w.items())
    rows.append(pd.DataFrame({"path": base + pnl, "m": m}, index=mins))
P1 = pd.concat(rows).sort_index(); P1 = P1[~P1.index.duplicated()]
peak4 = path4.cummax()
P1["peak"] = np.maximum(peak4.reindex(P1.index, method="ffill").values, P1["path"].groupby(P1.index.floor("1D")).cummax().values)
P1["dd"] = P1["path"] - P1["peak"]
m_avg = float(P1["m"].mean())
dd4 = path4 - peak4
res = {"episode": [W["peak"], W["trough"]], "worst_days": W["worst_days"], "minute_coverage_of_gross": round(float(np.mean(cover)), 3),
       "avg_maintenance_fraction_of_gross": round(m_avg, 4),
       "max_dd_4h_whole_window_pct": round(float(-dd4.min() * 100), 1),
       "max_dd_1m_on_these_days_pct": round(float(-P1["dd"].min() * 100), 1)}
res["max_leverage_4h"] = round(float(1 / (m_avg - dd4.min())), 2)
res["max_leverage_1m"] = round(float((1 / (P1["m"] - P1["dd"])).min()), 2)
day_worst = {}
for d in W["worst_days"]:
    d0 = pd.Timestamp(d, tz="UTC") - pd.Timedelta(hours=4); d1 = d0 + pd.Timedelta(days=1)      # the 6 bars whose closes fall on that date
    x = P1[(P1.index > d0) & (P1.index <= d1)]; y = path4[(path4.index > d0) & (path4.index <= d1)]; base = path4.asof(d0)
    if len(x) and len(y) and np.isfinite(base):
        day_worst[d] = {"day_pnl_pct": round(float((y.iloc[-1] - base) * 100), 2), "low_4h_closes_pct": round(float((y.min() - base) * 100), 2),
                        "low_1m_pct": round(float((x["path"].min() - base) * 100), 2)}
res["worst_days_detail"] = day_worst
json.dump(res, open("out/results_valid_leverage.json", "w"), indent=1); print(json.dumps(res, indent=1))
