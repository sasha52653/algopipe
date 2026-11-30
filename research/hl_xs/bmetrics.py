"""Binance 5-min positioning metrics (OI, long/short ratios, taker ratio) for the coin-days the top-100 universe uses,
plus a 10-day lookback, reduced to 4h bars on the fly. Resumable. -> data/bhist/metrics/{SYM}.csv"""
import concurrent.futures as cf, datetime as dt, os, sys, time
import numpy as np, pandas as pd
from bnc import fetch, unzip_csv, reduce_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
BH = os.path.join(HERE, "data", "bhist")
BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
FIRST = dt.date(2020, 9, 1)
LAST = dt.date(2026, 11, 25)


def needed_days():
    z = np.load(f"{BH}/rows_binance.npz", allow_pickle=False)
    df = pd.DataFrame({"sym": z["sym"], "d": pd.to_datetime(z["t"], utc=True).floor("D")}).drop_duplicates()
    out = {}
    for s, g in df.groupby("sym"):
        days = set()
        for d in g["d"]:
            for k in range(11):
                x = (d - pd.Timedelta(days=k)).date()
                if FIRST <= x <= LAST:
                    days.add(x)
        out[s] = sorted(days)
    return out


def main(part=0, nparts=1):
    os.makedirs(f"{BH}/metrics", exist_ok=True)
    need = needed_days()
    keep = [s for i, (s, _) in enumerate(sorted(need.items(), key=lambda x: -len(x[1]))) if i % nparts == part]
    need = {s: need[s] for s in keep}
    total = sum(len(v) for v in need.values())
    print("symbols", len(need), "coin-days", total, flush=True)
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(96) as ex:
        for k, (s, days) in enumerate(sorted(need.items(), key=lambda x: -len(x[1]))):
            done += len(days)
            path = f"{BH}/metrics/{s}.csv"
            if os.path.exists(path):
                continue
            urls = [f"{BASE}/{s}/{s}-metrics-{d.isoformat()}.zip" for d in days]
            rows = [r for b in ex.map(fetch, urls) if b for r in unzip_csv(b)]
            (reduce_metrics(rows) if rows else pd.DataFrame()).to_csv(path)
            if k % 20 == 0:
                el = time.time() - t0
                print(f"{k + 1}/{len(need)} {s} days {len(days)} rows {len(rows)} | {done}/{total} coin-days | {el / 60:.0f} min elapsed", flush=True)
    print("METRICS DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
