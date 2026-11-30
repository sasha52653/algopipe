"""New data from the Binance archive for the coins the models use: perp premium index (4h) and spot markets (4h).

  python3 bnew.py PART NPARTS      -> data/bhist/prem/{SYM}.csv, data/bhist/spot/{SYM}.csv (resumable)
  python3 bnew.py fng              -> data/bhist/fng.csv (Crypto Fear & Greed, daily)
"""
import concurrent.futures as cf, json, os, sys, time, urllib.request
import numpy as np, pandas as pd
from bnc import fetch, unzip_csv
from bhist import s3_list

HERE = os.path.dirname(os.path.abspath(__file__))
BH = os.path.join(HERE, "data", "bhist")
BASE = "https://data.binance.vision"
FIRST, LAST_FULL = "2020-01", "2026-10"


def symbols():
    r = np.load(f"{BH}/rows_binance.npz", allow_pickle=False)
    s = set(r["sym"].astype(str))
    s |= {v["symbol"] for v in json.load(open(f"{HERE}/data/bnc/map.json")).values() if v}
    return sorted(s)


def months(prefix):
    keys, _ = s3_list(prefix)
    return sorted({k.split("-4h-")[1][:7] for k in keys if k.endswith(".zip") and "-4h-" in k})


def urls(kind, s, ms):
    root = f"{BASE}/data/futures/um" if kind == "prem" else f"{BASE}/data/spot"
    name = "premiumIndexKlines" if kind == "prem" else "klines"
    u = [f"{root}/monthly/{name}/{s}/4h/{s}-4h-{m}.zip" for m in ms if FIRST <= m <= LAST_FULL]
    if LAST_FULL in ms:
        u += [f"{root}/daily/{name}/{s}/4h/{s}-4h-2026-11-{d:02d}.zip" for d in range(1, 26)]
    return u


def frame(rows, kind):
    a = np.array([r[:11] for r in rows], dtype=float)
    big = a[:, 0] > 1e14                       # Binance spot switched to microsecond timestamps in 2025
    a[big, 0] /= 1000.0
    df = pd.DataFrame(a[:, [0, 1, 2, 3, 4, 7, 10]], columns=["ot", "o", "h", "l", "c", "qv", "tbq"]).drop_duplicates("ot").sort_values("ot")
    df["t"] = pd.to_datetime(df["ot"].astype("int64") + 4 * 3600 * 1000, unit="ms", utc=True)
    df = df.set_index("t")
    return df[["o", "h", "l", "c"]].add_prefix("p_") if kind == "prem" else df[["c", "qv", "tbq"]].add_prefix("s_")


def spot_candidates(s):
    base = s[:-4]
    out = [s]
    for k in ("1000000", "1000"):
        if base.startswith(k) and base[len(k):]:
            out.append(base[len(k):] + "USDT")
    return out


def main(part, nparts):
    os.makedirs(f"{BH}/prem", exist_ok=True); os.makedirs(f"{BH}/spot", exist_ok=True)
    syms = [s for i, s in enumerate(symbols()) if i % nparts == part]
    t0 = time.time()
    with cf.ThreadPoolExecutor(24) as ex:
        for k, s in enumerate(syms):
            p = f"{BH}/prem/{s}.csv"
            if not os.path.exists(p):
                ms = months(f"data/futures/um/monthly/premiumIndexKlines/{s}/4h/")
                rows = [r for b in ex.map(fetch, urls("prem", s, ms)) if b for r in unzip_csv(b)]
                (frame(rows, "prem") if rows else pd.DataFrame()).to_csv(p)
            q = f"{BH}/spot/{s}.csv"
            if not os.path.exists(q):
                df = pd.DataFrame()
                for c in spot_candidates(s):
                    ms = months(f"data/spot/monthly/klines/{c}/4h/")
                    if ms:
                        rows = [r for b in ex.map(fetch, urls("spot", c, ms)) if b for r in unzip_csv(b)]
                        if rows:
                            df = frame(rows, "spot"); df["spot_symbol"] = c
                            break
                df.to_csv(q)
            if k % 25 == 0:
                print(k + 1, len(syms), s, round(time.time() - t0), "s", flush=True)
    print("NEW DONE", flush=True)


def cmd_fng():
    d = json.loads(urllib.request.urlopen("https://api.alternative.me/fng/?limit=0&format=json", timeout=60).read())["data"]
    df = pd.DataFrame({"date": pd.to_datetime([int(x["timestamp"]) for x in d], unit="s", utc=True), "fng": [int(x["value"]) for x in d]})
    df.sort_values("date").to_csv(f"{BH}/fng.csv", index=False); print("fng", len(df), df["date"].min().date(), df["date"].max().date())


if __name__ == "__main__":
    if sys.argv[1] == "fng":
        cmd_fng()
    else:
        main(int(sys.argv[1]), int(sys.argv[2]))
