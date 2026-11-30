"""Data for test 8: HL xyz perp 1h candles and Yahoo daily stock bars (with dividends)."""
import json, os, time, urllib.request
import study as S
from equities import EXCLUDE
def get(url, data=None, hdr=None):
    for k in range(4):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdr or {}), timeout=30).read())
        except Exception as e:
            err = e; time.sleep(2 + 3 * k)
    print("fail", url[:80], err); return None
close = S.load_panel("4h")[0]
coins = [c for c in close.columns if c.startswith("xyz:") and c.split(":")[1] not in EXCLUDE]
t0 = int(close[coins].notna().any(axis=1).idxmax().timestamp() * 1000); now = int(time.time() * 1000)
ALIAS = {"XYZ100": "^NDX"}
for c in coins:
    tk = c.split(":")[1]; p = f"data/eq/perp1h/{tk}.json"
    if not os.path.exists(p):
        rows, t = {}, t0
        while t < now:
            r = get("https://api.hyperliquid.xyz/info", json.dumps({"type": "candleSnapshot", "req": {"coin": c, "interval": "1h", "startTime": t, "endTime": min(t + 4000 * 3600000, now)}}).encode(), {"Content-Type": "application/json"})
            for x in r or []: rows[x["T"] + 1] = [float(x["c"]), float(x["h"]), float(x["l"]), float(x["v"]) * float(x["c"])]
            t += 4000 * 3600000; time.sleep(0.25)
        json.dump(sorted([k] + v for k, v in rows.items()), open(p, "w"))
    q = f"data/eq/yahoo/{tk}.json"
    if not os.path.exists(q):
        y = ALIAS.get(tk, tk)
        r = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(y)}?period1={t0 // 1000 - 5 * 86400}&period2={now // 1000}&interval=1d&events=div%2Csplits", hdr={"User-Agent": "Mozilla/5.0"})
        json.dump(r, open(q, "w")); time.sleep(0.4)
print("done", len(coins))
