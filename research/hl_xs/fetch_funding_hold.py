"""Extend funding files through the holdout window for names eligible there."""
import json, os, numpy as np
import study as S
from fetch import post, fname, OUT
P = S.Panel("native", "4h"); b = P.bpd
t1 = len(P.idx) - S.HOLDOUT_DAYS * b
names = [a for a in P.assets if P.elig[a].iloc[t1 - 18:].any()]
end = int(P.idx[-1].timestamp() * 1000) + 1
start_default = int(P.idx[t1 - 30].timestamp() * 1000)
for k, coin in enumerate(names):
    path = f"{OUT}/funding/{fname(coin)}.json"
    rows = json.load(open(path)) if os.path.exists(path) else []
    if rows and rows[-1][0] >= end - 2 * 3600 * 1000:
        continue
    start = rows[-1][0] + 1 if rows else start_default
    while start < end:
        f = post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": end})
        if not f:
            break
        rows += [[r["time"], float(r["fundingRate"])] for r in f]
        if len(f) < 500:
            break
        start = f[-1]["time"] + 1
    json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(k + 1, len(names), coin, len(rows), flush=True)
print("FUNDING DONE", flush=True)
