"""Download hourly candles (and optionally funding) from the Hyperliquid public info API.

Usage:
  python3 fetch.py candles [1h|4h|1d]  # all native perps (incl. delisted) + all xyz markets
  python3 fetch.py funding COIN...    # hourly funding history for the given coins
"""
import json, os, sys, time, urllib.request, urllib.error

URL = "https://api.hyperliquid.xyz/info"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HOUR = 3600 * 1000


def post(body, tries=8):
    delay = 2.0
    for i in range(tries):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(delay); delay = min(delay * 1.7, 60)
                continue
            if e.code >= 500:
                time.sleep(delay); continue
            raise
        except Exception:
            time.sleep(delay)
    raise RuntimeError(f"failed after {tries} tries: {body}")


def fname(coin):
    return coin.replace(":", "__")


def candles(interval="4h"):
    step = {"1h": HOUR, "4h": 4 * HOUR, "1d": 24 * HOUR}[interval]
    cdir = f"{OUT}/candles_{interval}"
    os.makedirs(cdir, exist_ok=True)
    meta = post({"type": "meta"})
    xyz = post({"type": "meta", "dex": "xyz"})
    json.dump({"native": meta, "xyz": xyz}, open(f"{OUT}/meta.json", "w"))
    coins = [a["name"] for a in meta["universe"]] + [a["name"] for a in xyz["universe"]]
    now = int(time.time() * 1000) // step * step
    start = now - 5000 * step
    for k, coin in enumerate(coins):
        path = f"{cdir}/{fname(coin)}.json"
        if os.path.exists(path):
            continue
        c = post({"type": "candleSnapshot",
                  "req": {"coin": coin, "interval": interval, "startTime": start, "endTime": now}})
        json.dump(c, open(path, "w"))
        print(f"{k+1}/{len(coins)} {coin} {len(c)}", flush=True)
        time.sleep(0.25)


def funding(coins):
    os.makedirs(f"{OUT}/funding", exist_ok=True)
    now = int(time.time() * 1000)
    start0 = now - 5000 * HOUR
    for k, coin in enumerate(coins):
        path = f"{OUT}/funding/{fname(coin)}.json"
        if os.path.exists(path):
            continue
        rows, start = [], start0
        while True:
            f = post({"type": "fundingHistory", "coin": coin, "startTime": start})
            if not f:
                break
            rows += f
            if len(f) < 500:
                break
            start = f[-1]["time"] + 1
            time.sleep(0.15)
        json.dump(rows, open(path, "w"))
        print(f"{k+1}/{len(coins)} {coin} {len(rows)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "candles":
        candles(sys.argv[2] if len(sys.argv) > 2 else "4h")
    else:
        funding(sys.argv[2:])
