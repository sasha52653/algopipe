"""Prepend funding history for the training months before the evaluation window. Resumable."""
import json, os, numpy as np
import study as S
from fetch import post, fname, OUT
P = S.Panel("native", "4h"); b = P.bpd
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
start0 = int(P.idx[0].timestamp() * 1000) - 4 * 3600 * 1000
cut = int(P.idx[t0].timestamp() * 1000)
names = [a for a in P.assets if P.elig[a].iloc[:t0].any()]
for k, coin in enumerate(names):
    path = f"{OUT}/funding/{fname(coin)}.json"
    rows = json.load(open(path)) if os.path.exists(path) else []
    first = rows[0][0] if rows else cut
    if first < cut - 24 * 3600 * 1000:
        continue                                   # already extended
    new, start, end = [], start0, first - 1
    while start < end:
        f = post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": end})
        if not f:
            break
        new += [[r["time"], float(r["fundingRate"])] for r in f]
        if len(f) < 500:
            break
        start = f[-1]["time"] + 1
    json.dump(new + rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(k + 1, len(names), coin, len(new), flush=True)
print("EARLY FUNDING DONE", flush=True)
