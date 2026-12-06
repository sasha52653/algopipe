"""Thesis 2b: one confirmation on Hyperliquid 2026-01-01 .. 2026-09-14 (see 02b_informed_shorts.md)."""
import sys, json
sys.path.insert(0, "/home/sasha/algopipe/src")
import numpy as np, pandas as pd
from pilot import loop as LP
from bt.data.store import Store
from bt.data import panel as P
c = LP.load_config("/home/sasha/algopipe/pilots/council_tf_14.json"); st = Store(c["store"])
spec = dict(c["data"]["hl_v"], **{"from": "2025-11-01 00:00", "to": "2026-09-20 00:00"}); spec.pop("extra", None); spec.pop("flow_from", None)
mv = P.build(st, spec).main_view()
T = pd.to_datetime(mv.times, utc=True); win = (T >= "2026-01-01") & (T < "2026-09-14")
C = pd.DataFrame(mv["close"]); dv = (pd.DataFrame(mv["volume"]) * C).rolling(42, min_periods=42).mean() * 6
uni = (dv >= 1e6).to_numpy() & np.isfinite(C.to_numpy())
oi = pd.DataFrame(mv["ctx.oi"]); loi = np.log(oi.where(oi > 0)); fund = pd.DataFrame(mv["funding"]); day = T.floor("D")
def fwd(h):
    lc = np.log(C); f = lc.shift(-h) - lc; return f.sub(f.where(uni).mean(axis=1), axis=0).to_numpy()
def stat(mask, y, step=3):
    m = mask & np.isfinite(y) & win[:, None]; rows = np.nonzero(m.any(1))[0]
    if not len(rows): return {"n": 0}
    per = pd.Series([y[i][m[i]].mean() for i in rows], index=day[rows]).groupby(level=0).mean()
    per = per[(per.index.dayofyear % step) == 0]
    n = len(per); t = per.mean() / per.std(ddof=1) * np.sqrt(n) if n > 2 else float("nan")
    return {"events": int(m.sum()), "days": int(n), "mean_pct": round(100 * float(per.mean()), 2), "t": round(float(t), 2)}
f3 = fund.rolling(18, min_periods=18).sum(); fr = f3.where(uni).rank(axis=1, pct=True).to_numpy()
oi_up = (loi.diff(42) > 0).to_numpy(); oi_dn = (loi.diff(42) <= 0).to_numpy(); daily = (T.hour == 0)[:, None]
y = fwd(18); fpaid = fund.rolling(18).sum().shift(-18).to_numpy()
cs = uni & daily & (fr <= 0.1) & oi_up
r = {"C1_crowded_short": stat(cs, y), "C2_net_of_funding_for_a_long": stat(cs, y - fpaid),
     "C3_q1_oi_rising": stat(uni & daily & oi_up & (fr <= 0.2), y), "C3_q5_oi_rising": stat(uni & daily & oi_up & (fr > 0.8), y),
     "C4_bottom_decile_oi_falling": stat(uni & daily & (fr <= 0.1) & oi_dn, y),
     "coverage_open_interest": round(float(np.isfinite(loi.diff(42).to_numpy()[win][uni[win]]).mean()), 3)}
c1 = r["C1_crowded_short"]; ok1 = c1.get("t", 0) <= -2
oth = [r["C2_net_of_funding_for_a_long"].get("mean_pct", 1) < 0,
       r["C3_q1_oi_rising"].get("mean_pct", 0) < r["C3_q5_oi_rising"].get("mean_pct", 0),
       r["C4_bottom_decile_oi_falling"].get("mean_pct", -9) > c1.get("mean_pct", 0)]
r["verdict"] = {"C1": ok1, "C2": oth[0], "C3": oth[1], "C4": oth[2], "confirmed": bool(ok1 and sum(oth) >= 2)}
print(json.dumps(r, indent=1))
json.dump(r, open("/home/sasha/algopipe-runs/tmp/thesis2b_confirm.json", "w"), indent=1)
