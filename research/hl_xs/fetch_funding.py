"""Hourly funding history for the names that matter, most-eligible first. Resumable.
Usage: python3 fetch_funding.py START_MS END_MS COIN [COIN ...]"""
import json, os, sys, time
from fetch import post, fname, OUT

def main():
    start0, end = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(f"{OUT}/funding", exist_ok=True)
    for k, coin in enumerate(sys.argv[3:]):
        path = f"{OUT}/funding/{fname(coin)}.json"
        if os.path.exists(path):
            continue
        rows, start = [], start0
        while start < end:
            f = post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": end})
            if not f:
                break
            rows += [[r["time"], float(r["fundingRate"])] for r in f]
            if len(f) < 500:
                break
            start = f[-1]["time"] + 1
        json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(f"{k+1} {coin} {len(rows)} {time.strftime('%H:%M:%S')}", flush=True)

if __name__ == "__main__":
    main()
