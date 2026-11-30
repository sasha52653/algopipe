"""Binance USD-M perpetuals: full history from the public archive.

  python3 bhist.py list      # all USDT perp symbols (incl. delisted) and their available months
  python3 bhist.py klines    # 4h klines 2020-01 .. 2026-11  -> data/bhist/klines/{SYM}.csv
  python3 bhist.py funding   # funding rates 2020-01 .. 2024-09 -> data/bhist/funding/{SYM}.csv
"""
import concurrent.futures as cf, datetime as dt, json, os, re, sys, time, urllib.request
import xml.etree.ElementTree as ET
import pandas as pd
from bnc import fetch, unzip_csv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "bhist")
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
FIRST, LAST_FULL = "2020-01", "2026-10"
EXCLUDE = {"BTCDOMUSDT", "DEFIUSDT", "BLUEBIRDUSDT", "FOOTBALLUSDT", "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT",
           "XAUUSDT", "XAGUSDT", "EURUSDT", "GBPUSDT", "AUDUSDT", "USDEUSDT", "USD1USDT", "RLUSDUSDT"}


def s3_list(prefix, delimiter=None):
    keys, prefixes, marker = [], [], ""
    while True:
        q = f"?prefix={prefix}" + (f"&delimiter={delimiter}" if delimiter else "") + (f"&marker={marker}" if marker else "")
        blob = None
        for i in range(6):
            blob = fetch(LIST + q)
            if blob:
                break
            time.sleep(2 + 3 * i)
        if not blob:
            raise RuntimeError(f"listing failed: {prefix} {marker}")
        root = ET.fromstring(blob)
        keys += [c.find(NS + "Key").text for c in root.findall(NS + "Contents")]
        prefixes += [c.find(NS + "Prefix").text for c in root.findall(NS + "CommonPrefixes")]
        if root.find(NS + "IsTruncated").text != "true":
            return keys, prefixes
        nm = root.find(NS + "NextMarker")
        marker = nm.text if nm is not None else (keys[-1] if keys else prefixes[-1])


def cmd_list():
    os.makedirs(OUT, exist_ok=True)
    _, pre = s3_list("data/futures/um/monthly/klines/", "/")
    syms = sorted(p.split("/")[-2] for p in pre)
    perps = [s for s in syms if s.endswith("USDT") and "_" not in s and s not in EXCLUDE and s.isascii()]
    print("non-ASCII symbols skipped:", [s for s in syms if not s.isascii()], flush=True)
    print("all symbols", len(syms), "| USDT perps kept", len(perps), flush=True)

    def months(sym):
        k, _ = s3_list(f"data/futures/um/monthly/klines/{sym}/4h/")
        f, _ = s3_list(f"data/futures/um/monthly/fundingRate/{sym}/")
        mk = sorted(re.findall(r"(\d{4}-\d{2})\.zip$", x)[0] for x in k if x.endswith(".zip"))
        mf = sorted(re.findall(r"(\d{4}-\d{2})\.zip$", x)[0] for x in f if x.endswith(".zip"))
        return sym, mk, mf
    with cf.ThreadPoolExecutor(6) as ex:
        res = {s: {"klines": mk, "funding": mf} for s, mk, mf in ex.map(months, perps)}
    json.dump(res, open(f"{OUT}/symbols.json", "w"))
    first = pd.Series({s: v["klines"][0] for s, v in res.items() if v["klines"]})
    print("first-month counts by year:", first.str[:4].value_counts().sort_index().to_dict())
    print("still listed in", LAST_FULL, ":", sum(1 for v in res.values() if LAST_FULL in v["klines"]))
    print("odd names:", [s for s in perps if not re.fullmatch(r"(1000000|1000|1M)?[A-Z0-9]+USDT", s)])


def parse_klines(rows):
    df = pd.DataFrame(rows).iloc[:, :11].astype(float)
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote"]
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df["t"] = pd.to_datetime(df["open_time"].astype("int64") + 4 * 3600 * 1000, unit="ms", utc=True)    # bar close
    return df.set_index("t")


def cmd_klines():
    meta = json.load(open(f"{OUT}/symbols.json"))
    os.makedirs(f"{OUT}/klines", exist_ok=True)
    jobs = []
    for s, v in meta.items():
        if os.path.exists(f"{OUT}/klines/{s}.csv"):
            continue
        u = [f"{BASE}/data/futures/um/monthly/klines/{s}/4h/{s}-4h-{m}.zip" for m in v["klines"] if FIRST <= m <= LAST_FULL]
        if LAST_FULL in v["klines"]:
            u += [f"{BASE}/data/futures/um/daily/klines/{s}/4h/{s}-4h-2026-11-{d:02d}.zip" for d in range(1, 26)]
        jobs.append((s, u))
    t = time.time()
    with cf.ThreadPoolExecutor(24) as ex:
        for k, (s, u) in enumerate(jobs):
            rows = [r for b in ex.map(fetch, u) if b for r in unzip_csv(b)]
            if rows:
                parse_klines(rows).to_csv(f"{OUT}/klines/{s}.csv")
            if k % 25 == 0:
                print(k + 1, len(jobs), s, len(rows), round(time.time() - t), "s", flush=True)
    print("KLINES DONE", flush=True)


def cmd_funding(m_from=FIRST, m_to="2024-09", sub="funding"):
    meta = json.load(open(f"{OUT}/symbols.json"))
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    with cf.ThreadPoolExecutor(24) as ex:
        for k, (s, v) in enumerate(meta.items()):
            if os.path.exists(f"{OUT}/{sub}/{s}.csv"):
                continue
            u = [f"{BASE}/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip" for m in v["funding"] if m_from <= m <= m_to]
            rows = [r for b in ex.map(fetch, u) if b for r in unzip_csv(b)]
            if rows:
                df = pd.DataFrame(rows).iloc[:, :3]
                df.columns = ["calc_time", "interval_h", "rate"]
                df.to_csv(f"{OUT}/{sub}/{s}.csv", index=False)
            if k % 50 == 0:
                print(k + 1, len(meta), s, len(rows), flush=True)
    print("FUNDING DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "funding_late":
        cmd_funding("2024-10", LAST_FULL, "funding_late")
    else:
        {"list": cmd_list, "klines": cmd_klines, "funding": cmd_funding}[sys.argv[1]]()
