"""OKX USDT perps (crypto): instruments with listing time and 4h candles (first 70 days after listing, plus BTC for the whole period)."""
import json, os, time, urllib.request
import pandas as pd
BASE = "https://www.okx.com"
def get(path):
    for k in range(6):
        try:
            d = json.loads(urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read())
            if d.get("code") == "0": return d["data"]
            time.sleep(1 + k)
        except Exception:
            time.sleep(1 + 2 * k)
    return None
ins = [i for i in get("/api/v5/public/instruments?instType=SWAP") if i["settleCcy"] == "USDT" and i.get("instCategory") == "1"]
json.dump(ins, open("data/okx/instruments.json", "w"))
def candles(inst, t_from, t_to):
    rows, after = {}, t_to
    while after > t_from:
        d = get(f"/api/v5/market/history-candles?instId={inst}&bar=4H&limit=100&after={after}")
        time.sleep(0.12)
        if not d: break
        for x in d: rows[int(x[0])] = [float(v) for v in x[1:8]]
        nxt = min(int(x[0]) for x in d)
        if nxt >= after: break
        after = nxt
    return rows
t0 = int(pd.Timestamp("2021-04-01", tz="UTC").timestamp() * 1000); now = int(time.time() * 1000)
todo = [("BTC-USDT-SWAP", t0, now)] + [(i["instId"], int(i["listTime"]) - 86400000, min(int(i["listTime"]) + 70 * 86400000, now)) for i in ins if int(i["listTime"]) >= t0]
print("instruments", len(ins), "to fetch", len(todo), flush=True)
for k, (inst, a, b) in enumerate(todo):
    p = f"data/okx/{inst}.json"
    if os.path.exists(p): continue
    json.dump(sorted([[t] + v for t, v in candles(inst, a, b).items()]), open(p, "w"))
    if k % 25 == 0: print(k, inst, flush=True)
print("OKX DONE", flush=True)
