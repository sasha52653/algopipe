"""Chart data for a single-instrument run: price, moving average, positions, fills, round trips and cumulative P&L of
the run, with a second run (for example buy and hold) as the comparison line.
  python3 scripts/chart_data.py <run_id> <baseline_run_id> [--avg-bars 300] [--fast-bars 120] [--runs DIR] > data.json"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from bt.data.store import Store
from bt.data import panel as P

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("base"); ap.add_argument("--avg-bars", type=int, default=300)
ap.add_argument("--fast-bars", type=int, default=0, help="a second, faster average to draw (0: none)")
ap.add_argument("--runs", default=os.environ.get("BT_RUNS", "runs")); a = ap.parse_args()
st = Store(os.environ["BT_STORE"])


def load(rid):
    d = os.path.join(a.runs, rid)
    man = json.load(open(os.path.join(d, "manifest.json"))); res = json.load(open(os.path.join(d, "result.json")))
    return man, res, {k: pd.read_parquet(os.path.join(d, "ledger", f"{k}.parquet")) for k in ("bars", "fills")}


man, res, led = load(a.run); _, bres, bled = load(a.base)
pn = P.build(st, man["inputs"]["data"]); ins = led["fills"]["instrument"].iloc[0]; j = list(pn.instruments).index(ins)
b = led["bars"]; b = b[b["phase"] == "measure"]; hb = bled["bars"]; hb = hb[hb["phase"] == "measure"]
assert list(b["time"]) == list(hb["time"]), "the two runs cover different bars"
f = led["fills"]; f = f[f["time"] >= b["time"].iloc[0] - (pn.times[1] - pn.times[0])]
trips, ent = [], None
for t, q, px in zip(f["time"], f["qty"], f["price"]):
    if q > 1e-9:
        ent = (t, px)
    elif q < -1e-9 and ent:
        trips.append([int(ent[0] // 10**9), round(float(ent[1]), 1), int(t // 10**9), round(float(px), 1), round((px / ent[1] - 1) * 100, 2)]); ent = None
ix = np.searchsorted(pn.times, b["time"].to_numpy()); close = pn["close"][:, j]
keys = ("net", "sharpe", "maxdd", "cost", "funding", "gross", "gross_exposure", "worst_day", "years")
out = {"run_id": a.run, "baseline_run_id": a.base, "host": os.uname().nodename, "commit": man["code"]["commit"], "snapshot": man["snapshot"]["id"],
       "t": (b["time"].to_numpy() // 10**9).tolist(), "price": np.round(close[ix], 1).tolist(),
       "ma": [None if not np.isfinite(v) else round(float(v), 1) for v in pd.Series(close).rolling(a.avg_bars).mean().to_numpy()[ix]],
       "ma_bars": a.avg_bars, "fast_bars": a.fast_bars,
       "ma2": [None if not np.isfinite(v) else round(float(v), 1) for v in pd.Series(close).rolling(a.fast_bars).mean().to_numpy()[ix]] if a.fast_bars else None,
       "pnl": np.round(np.cumsum(b["net"].to_numpy()) * 100, 2).tolist(), "hold": np.round(np.cumsum(hb["net"].to_numpy()) * 100, 2).tolist(),
       "pos": b["gross_exposure"].round(3).tolist(),
       "fills": [[int(t // 10**9), round(float(px), 1), 1 if q > 0 else -1] for t, q, px in zip(f["time"], f["qty"], f["price"]) if abs(q) > 1e-9], "trips": trips,
       "open": [int(ent[0] // 10**9), round(float(ent[1]), 1)] if ent else None,
       "metrics": {"trend": {k: round(float(res["metrics"][k]), 2) for k in keys}, "hold": {k: round(float(bres["metrics"][k]), 2) for k in keys}}}
json.dump(out, sys.stdout, separators=(",", ":"))
