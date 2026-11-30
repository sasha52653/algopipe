"""Binance 5-minute klines -> per-4h-bar intrabar statistics, for the coin-months the models use (+1 month lookback).
Resumable; nothing but the 4h reduction is stored.  -> data/bhist/k5/{SYM}.csv

  python3 b5m.py PART NPARTS
"""
import concurrent.futures as cf, datetime as dt, io, json, os, sys, time, zipfile
import numpy as np, pandas as pd
from bnc import fetch

HERE = os.path.dirname(os.path.abspath(__file__))
BH = os.path.join(HERE, "data", "bhist")
BASE = "https://data.binance.vision/data/futures/um"
LAST = dt.date(2026, 11, 25)
COLS = ["rv", "rmax", "rv_up", "r3", "vmax_share", "absimb", "vwap_dev", "eff", "n"]


def needed():
    need = {}
    z = np.load(f"{BH}/rows_binance.npz", allow_pickle=False)
    df = pd.DataFrame({"sym": z["sym"], "m": pd.to_datetime(z["t"], utc=True).strftime("%Y-%m")}).drop_duplicates()
    for s, g in df.groupby("sym"):
        need.setdefault(s, set()).update(g["m"])
    h = np.load(f"{BH}/rows_hl_v2.npz", allow_pickle=False)
    mp = {k: v["symbol"] for k, v in json.load(open(f"{HERE}/data/bnc/map.json")).items() if v}
    dh = pd.DataFrame({"sym": h["sym"], "m": pd.to_datetime(h["t"], utc=True).strftime("%Y-%m")}).drop_duplicates()
    for s, g in dh.groupby("sym"):
        if s in mp:
            need.setdefault(mp[s], set()).update(g["m"])
    out = {}
    for s, ms in need.items():
        full = set(ms)
        for m in ms:                                   # previous month, for rolling windows
            y, mo = int(m[:4]), int(m[5:])
            full.add(f"{y - (mo == 1)}-{(mo - 2) % 12 + 1:02d}")
        out[s] = sorted(x for x in full if x >= "2020-01")
    return out


def urls(sym, month):
    if month < LAST.strftime("%Y-%m"):
        return [f"{BASE}/monthly/klines/{sym}/5m/{sym}-5m-{month}.zip"]
    d, o = dt.date(LAST.year, LAST.month, 1), []
    while d <= LAST:
        o.append(f"{BASE}/daily/klines/{sym}/5m/{sym}-5m-{d.isoformat()}.zip"); d += dt.timedelta(1)
    return o


def parse(blob):
    z = zipfile.ZipFile(io.BytesIO(blob))
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[0, 1, 4, 5, 7, 9], low_memory=False)
    if not str(df.iloc[0, 0]).replace(".", "").isdigit():
        df = df.iloc[1:]
    a = df.to_numpy(dtype=float)
    if a[0, 0] > 1e14:
        a[:, 0] /= 1000.0
    return a                                            # open_time ms, open, close, volume, quote volume, taker buy volume


def reduce(a):
    a = a[np.argsort(a[:, 0])]
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
    bar = (a[:, 0] // (4 * 3600 * 1000) + 1).astype(np.int64)                # index of the 4h bar this 5m bar closes into
    op, cl, v, q, tb = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((op > 0) & (cl > 0), np.log(cl / op), 0.0)
        imb = np.where(v > 0, np.abs(2 * tb / v - 1), 0.0)
    df = pd.DataFrame({"bar": bar, "rv": r * r, "rv_up": np.where(r > 0, r * r, 0.0), "r3": r ** 3, "ar": np.abs(r), "r": r,
                       "v": v, "q": q, "iv": imb * v, "n": 1.0})
    g = df.groupby("bar")
    s = g[["rv", "rv_up", "r3", "ar", "r", "v", "q", "iv", "n"]].sum()
    out = pd.DataFrame(index=s.index)
    out["rv"], out["rv_up"], out["r3"] = s["rv"], s["rv_up"], s["r3"]
    out["rmax"] = g["ar"].max()
    out["vmax_share"] = g["v"].max() / s["v"].replace(0, np.nan)
    out["absimb"] = s["iv"] / s["v"].replace(0, np.nan)
    last_close = pd.Series(cl, index=bar).groupby(level=0).last()
    out["vwap_dev"] = last_close / (s["q"] / s["v"].replace(0, np.nan)) - 1
    out["eff"] = s["r"].abs() / s["ar"].replace(0, np.nan)
    out["n"] = s["n"]
    out.index = pd.to_datetime(out.index * 4 * 3600 * 1000, unit="ms", utc=True)
    out.index.name = "t"
    return out[COLS]


def main(part, nparts):
    os.makedirs(f"{BH}/k5", exist_ok=True)
    need = needed()
    syms = [s for i, s in enumerate(sorted(need, key=lambda s: -len(need[s]))) if i % nparts == part]
    tot = sum(len(need[s]) for s in syms); done = 0; t0 = time.time()
    print("symbols", len(syms), "coin-months", tot, flush=True)
    with cf.ThreadPoolExecutor(12) as ex:
        for k, s in enumerate(syms):
            done += len(need[s])
            path = f"{BH}/k5/{s}.csv"
            if os.path.exists(path):
                continue
            us = [u for m in need[s] for u in urls(s, m)]
            parts = []
            for b in ex.map(fetch, us):
                if b:
                    try:
                        parts.append(parse(b))
                    except Exception as e:
                        print("parse error", s, repr(e)[:80], flush=True)
            if parts:
                reduce(np.vstack(parts)).to_csv(path + ".tmp"); os.replace(path + ".tmp", path)
            else:
                open(path, "w").close()
            if k % 10 == 0:
                print(f"{k + 1}/{len(syms)} {s} months {len(need[s])} | {done}/{tot} coin-months | {(time.time() - t0) / 60:.0f} min", flush=True)
    print("K5 DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
