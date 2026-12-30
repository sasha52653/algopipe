"""Hyperliquid candles (4h, all coins) for the news bot's month backtest; public API. Usage: fetch_hl.py"""
import json, re, time, urllib.request, os
from concurrent.futures import ThreadPoolExecutor
A = "https://api.hyperliquid.xyz/info"; ms = lambda s: int(__import__("pandas").Timestamp(s, tz="UTC").timestamp() * 1000)
def post(b):
    for k in range(8):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(A, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=30))
        except Exception as e: time.sleep(3 * (k + 1)); err = e
    raise err
asset = lambda n: re.sub(r"^k(?=[A-Z])", "", n)
candles = lambda n, i, a, b: post({"type": "candleSnapshot", "req": {"coin": n, "interval": i, "startTime": a, "endTime": b}})
def funding(n, a, b):
    out = []
    while a < b:
        r = post({"type": "fundingHistory", "coin": n, "startTime": a, "endTime": b})
        if not r: break
        out += r; a = r[-1]["time"] + 1
        if len(r) < 500: break
    return [(x["time"], float(x["fundingRate"])) for x in out]
if __name__ == "__main__":
    U = [u["name"] for u in post({"type": "meta"})["universe"]]; C = {}
    for n in U:
        r = candles(n, "4h", ms("2026-10-20"), ms("2026-12-30 05:00"))
        if r: C[asset(n)] = {"name": n, "c": [(x["t"], float(x["o"]), float(x["c"]), float(x["v"])) for x in r]}
        time.sleep(1.2)
    json.dump(C, open("c4h.json", "w")); print("coins", len(C), "bars", max(len(v["c"]) for v in C.values()))
