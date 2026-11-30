"""Binance USD-M public archive -> 4h bars aligned to the HL panel.

  python3 bnc.py map       # match HL names to Binance symbols, validated against HL prices
  python3 bnc.py klines    # 4h klines (taker buy volume, trade count)
  python3 bnc.py metrics   # 5-min OI / long-short ratios, reduced to 4h bars on the fly

Output: data/bnc/{klines,metrics}/{HLNAME}.csv, data/bnc/map.json
"""
import concurrent.futures as cf, csv, datetime as dt, io, json, os, sys, time, urllib.error, urllib.request, zipfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "bnc")
BASE = "https://data.binance.vision/data/futures/um"
START, END = dt.date(2024, 8, 1), dt.date(2026, 11, 25)


def fetch(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + 2 * i)
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def unzip_csv(blob):
    z = zipfile.ZipFile(io.BytesIO(blob))
    txt = z.read(z.namelist()[0]).decode()
    rows = list(csv.reader(io.StringIO(txt)))
    if rows and not rows[0][0].replace(".", "").isdigit():
        rows = rows[1:]                                   # some files have a header, older ones do not
    return rows


def months():
    m, out = dt.date(START.year, START.month, 1), []
    while m <= END:
        out.append(m.strftime("%Y-%m"))
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return out


def kline_urls(sym):
    mm = months()
    full = [m for m in mm if m < END.strftime("%Y-%m")]
    u = [f"{BASE}/monthly/klines/{sym}/4h/{sym}-4h-{m}.zip" for m in full]
    d = dt.date(END.year, END.month, 1)
    while d <= END:
        u.append(f"{BASE}/daily/klines/{sym}/4h/{sym}-4h-{d.isoformat()}.zip"); d += dt.timedelta(1)
    return u


def klines_for(sym, threads=8):
    with cf.ThreadPoolExecutor(threads) as ex:
        blobs = list(ex.map(fetch, kline_urls(sym)))
    rows = [r for b in blobs if b for r in unzip_csv(b)]
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[:, :11].astype(float)
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote"]
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df["t"] = pd.to_datetime(df["open_time"].astype("int64") + 4 * 3600 * 1000, unit="ms", utc=True)    # bar CLOSE time, like the HL panel
    return df.set_index("t")


def hl_names():
    import study as S
    P = S.Panel("native", "4h")
    names = [a for a in P.assets if P.elig[a].any()] + [P.factor]
    return P, names


def cmd_map():
    P, names = hl_names()
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for k, n in enumerate(names):
        base = n[1:] if n.startswith("k") and n[1:].isupper() else n
        cands = [f"{n}USDT", f"1000{base}USDT", f"{base}USDT", f"1000000{base}USDT"]
        cands = list(dict.fromkeys(cands))
        best = None
        for c in cands:
            kl = klines_for(c, threads=16)
            if kl is None or len(kl) < 60:
                continue
            hl = P.close[n].dropna()
            j = kl["close"].reindex(hl.index).dropna()
            if len(j) < 60:
                continue
            ratio = (j / hl.reindex(j.index)).values
            r1 = np.log(j).diff().dropna(); r2 = np.log(hl.reindex(j.index)).diff().dropna()
            ix = r1.index.intersection(r2.index)
            corr = float(np.corrcoef(r1[ix], r2[ix])[0, 1])
            disp = float(np.std(np.log(ratio)))
            cand = dict(symbol=c, scale=float(np.median(ratio)), ret_corr=round(corr, 3), log_ratio_std=round(disp, 4), overlap_bars=int(len(ix)))
            if corr > 0.9 and disp < 0.05 and (best is None or cand["overlap_bars"] > best["overlap_bars"]):
                best = cand
            if best:
                break
        res[n] = best
        print(k + 1, len(names), n, best, flush=True)
        json.dump(res, open(f"{OUT}/map.json", "w"), indent=1)
    ok = {k: v for k, v in res.items() if v}
    print("MAP DONE", len(ok), "of", len(res), flush=True)


def cmd_klines():
    m = {k: v for k, v in json.load(open(f"{OUT}/map.json")).items() if v}
    os.makedirs(f"{OUT}/klines", exist_ok=True)
    for k, (n, v) in enumerate(m.items()):
        path = f"{OUT}/klines/{n}.csv"
        if os.path.exists(path):
            continue
        df = klines_for(v["symbol"], threads=16)
        df.to_csv(path)
        print(k + 1, len(m), n, len(df), flush=True)
    print("KLINES DONE", flush=True)


def reduce_metrics(rows):
    """5-min rows -> last observation per 4h bar (bar close = ceil to 4h), plus bar mean of the taker ratio."""
    df = pd.DataFrame(rows, columns=["create_time", "symbol", "oi", "oi_value", "top_ls_acct", "top_ls_pos", "ls_acct", "taker_ratio"])
    df["ts"] = pd.to_datetime(df["create_time"], utc=True, format="mixed")
    for c in ("oi", "oi_value", "top_ls_acct", "top_ls_pos", "ls_acct", "taker_ratio"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t"] = df["ts"].dt.ceil("4h")                       # an observation stamped exactly at a bar close belongs to that bar
    g = df.sort_values("ts").groupby("t")
    out = g[["oi", "oi_value", "top_ls_acct", "top_ls_pos", "ls_acct"]].last()
    out["taker_ratio_mean"] = g["taker_ratio"].mean()
    out["n_obs"] = g.size()
    return out


def metrics_for(sym):
    days, d = [], START
    while d <= END:
        days.append(d.isoformat()); d += dt.timedelta(1)
    urls = [f"{BASE}/daily/metrics/{sym}/{sym}-metrics-{x}.zip" for x in days]
    with cf.ThreadPoolExecutor(24) as ex:
        blobs = list(ex.map(fetch, urls))
    rows = [r for b in blobs if b for r in unzip_csv(b)]
    return reduce_metrics(rows) if rows else None


def cmd_metrics():
    m = {k: v for k, v in json.load(open(f"{OUT}/map.json")).items() if v}
    os.makedirs(f"{OUT}/metrics", exist_ok=True)
    for k, (n, v) in enumerate(m.items()):
        path = f"{OUT}/metrics/{n}.csv"
        if os.path.exists(path):
            continue
        t = time.time()
        df = metrics_for(v["symbol"])
        (df if df is not None else pd.DataFrame()).to_csv(path)
        print(k + 1, len(m), n, 0 if df is None else len(df), round(time.time() - t, 1), "s", flush=True)
    print("METRICS DONE", flush=True)


if __name__ == "__main__":
    {"map": cmd_map, "klines": cmd_klines, "metrics": cmd_metrics}[sys.argv[1]]()
