"""Spot-market candles from two public APIs (no key): Upbit's KRW markets on 4h candles and Coinbase's USD products on
daily candles, from 2020. One parquet per market under OUT/upbit and OUT/coinbase; a market that is already there is
skipped. Only markets listed today can be asked for (delisted ones are missing).
Usage: fetch.py OUT [upbit|coinbase]"""
import json, os, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

START = pd.Timestamp("2020-01-01", tz="UTC")


def get(url, pause):
    for k in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "algopipe-research", "Accept": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=30).read()); time.sleep(pause)
            return r
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(1.5 * (k + 1))
        except Exception:                                                     # noqa: BLE001
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"gave up on {url}")


def upbit(out):
    os.makedirs(out, exist_ok=True)
    mk = [m["market"] for m in get("https://api.upbit.com/v1/market/all", 0.2) if m["market"].startswith("KRW-")]
    print(len(mk), "KRW markets", flush=True)
    def one(m):
        p = os.path.join(out, m + ".parquet")
        if os.path.exists(p):
            return
        rows, to = [], pd.Timestamp.now(tz="UTC").floor("4h")
        while to > START:
            r = get("https://api.upbit.com/v1/candles/minutes/240?" + urllib.parse.urlencode({"market": m, "count": 200, "to": to.strftime("%Y-%m-%dT%H:%M:%SZ")}), 0.25)
            if not r:
                break
            rows += [(c["candle_date_time_utc"], c["trade_price"], c["candle_acc_trade_price"], c["candle_acc_trade_volume"]) for c in r]
            first = pd.Timestamp(r[-1]["candle_date_time_utc"], tz="UTC")
            if len(r) < 200 or first >= to:
                break
            to = first
        d = pd.DataFrame(rows, columns=["open_time", "close", "value_krw", "volume"]).drop_duplicates("open_time")
        d["open_time"] = pd.to_datetime(d["open_time"], utc=True); d = d[d["open_time"] >= START].sort_values("open_time")
        d.to_parquet(p + ".tmp"); os.replace(p + ".tmp", p)
        print(m, len(d), str(d["open_time"].min())[:10] if len(d) else "-", flush=True)
    with ThreadPoolExecutor(5) as ex:                                         # the calls are slow from afar, not rate-limited: about 7 a second in all
        list(ex.map(one, mk))


def coinbase(out):
    os.makedirs(out, exist_ok=True)
    pr = [x["id"] for x in get("https://api.exchange.coinbase.com/products", 0.2) if x["quote_currency"] == "USD"]
    print(len(pr), "USD products", flush=True)
    now = pd.Timestamp.now(tz="UTC").floor("1D")
    def one(m):
        p = os.path.join(out, m + ".parquet")
        if os.path.exists(p):
            return
        rows, end, empty = [], now, 0
        while end > START and empty < 2:
            st = max(START, end - pd.Timedelta(days=299))
            r = get(f"https://api.exchange.coinbase.com/products/{m}/candles?granularity=86400&start={st.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={end.strftime('%Y-%m-%dT%H:%M:%SZ')}", 0.2)
            empty = empty + 1 if not r else 0
            rows += [(c[0], c[4], c[5]) for c in (r or [])]
            end = st
        d = pd.DataFrame(rows, columns=["open_time", "close", "volume"]).drop_duplicates("open_time")
        d["open_time"] = pd.to_datetime(d["open_time"], unit="s", utc=True); d = d.sort_values("open_time")
        d.to_parquet(p + ".tmp"); os.replace(p + ".tmp", p)
        print(m, len(d), str(d["open_time"].min())[:10] if len(d) else "-", flush=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, pr))


if __name__ == "__main__":
    out = sys.argv[1]; which = sys.argv[2:] or ["upbit", "coinbase"]
    if "upbit" in which:
        upbit(os.path.join(out, "upbit"))
    if "coinbase" in which:
        coinbase(os.path.join(out, "coinbase"))
    print("DONE", flush=True)
