"""Event studies for theses 1 and 2 (see the .md files; definitions are fixed there). Development data only."""
import sys, json
sys.path.insert(0, "/home/sasha/algopipe/src")
import numpy as np, pandas as pd
from pilot import loop as LP
from bt.data.store import Store
from bt.data import panel as P

c = LP.load_config("/home/sasha/algopipe/pilots/council_tf_14.json"); st = Store(c["store"])
spec = dict(c["data"]["hl_dev"]); spec.pop("extra", None); spec.pop("flow_from", None)
mv = P.build(st, spec).main_view()
T = pd.to_datetime(mv.times, utc=True); dev = (T >= "2023-07-01") & (T < "2026-01-01")
C = pd.DataFrame(mv["close"]); lr = np.log(C).diff()
dv = (pd.DataFrame(mv["volume"]) * C).rolling(42, min_periods=42).mean() * 6
uni = (dv >= 1e6).to_numpy() & np.isfinite(C.to_numpy())
sig = lr.rolling(84, min_periods=42).std().shift(1)
oi = pd.DataFrame(mv["ctx.oi"]); loi = np.log(oi.where(oi > 0))
prem = pd.DataFrame(mv["ctx.premium"]); fund = pd.DataFrame(mv["funding"])
day = T.floor("D")

def fwd(h, delay=0):
    lc = np.log(C); f = lc.shift(-(h + delay)) - lc.shift(-delay)
    u = pd.DataFrame(uni).shift(-delay, fill_value=False).to_numpy() if delay else uni
    return f.sub(f.where(u).mean(axis=1), axis=0).to_numpy()

def stat(mask, y, step=1):
    """Mean of y over masked cells, per day, then across days."""
    m = mask & np.isfinite(y) & dev[:, None]
    rows = np.nonzero(m.any(1))[0]
    if not len(rows):
        return {"n": 0}
    per = pd.Series([y[i][m[i]].mean() for i in rows], index=day[rows]).groupby(level=0).mean()
    if step > 1:
        per = per[(per.index.dayofyear % step) == 0] if len(per) > 3 * step else per
    n = len(per); t = per.mean() / per.std(ddof=1) * np.sqrt(n) if n > 2 and per.std(ddof=1) > 0 else float("nan")
    return {"events": int(m.sum()), "days": int(n), "mean_pct": round(100 * float(per.mean()), 2), "t": round(float(t), 2)}

out = {}
# ---------------- thesis 1
z = (lr / sig).to_numpy(); doi = loi.diff().to_numpy(); pr = prem.to_numpy()
cas = uni & (z <= -2.5) & (doi <= np.log(0.95)); ctl = uni & (z <= -2.5) & (doi > np.log(0.99)); sqz = uni & (z >= 2.5) & (doi <= np.log(0.95))
r = {}
for h in (6, 18):
    for d in (0, 1):
        y = fwd(h, d); k = f"h{h}_delay{d}"
        r[k] = {"cascade": stat(cas, y), "control_drop": stat(ctl, y), "squeeze": stat(sqz, y)}
        if d == 1:
            q = np.nanquantile(doi[cas & dev[:, None]], [1 / 3, 2 / 3])
            r[k]["by_oi_drop"] = {"largest": stat(cas & (doi <= q[0]), y), "middle": stat(cas & (doi > q[0]) & (doi <= q[1]), y), "smallest": stat(cas & (doi > q[1]), y)}
            pq = np.nanquantile(pr[cas & dev[:, None]], [1 / 3, 2 / 3])
            r[k]["by_premium"] = {"lowest": stat(cas & (pr <= pq[0]), y), "middle": stat(cas & (pr > pq[0]) & (pr <= pq[1]), y), "highest": stat(cas & (pr > pq[1]), y)}
out["thesis1"] = r
print("THESIS 1", json.dumps(r, indent=1), flush=True)
# ---------------- thesis 2
f3 = fund.rolling(18, min_periods=18).sum(); fr = f3.where(uni).rank(axis=1, pct=True).to_numpy()
oi_up = (loi.diff(42) > 0).to_numpy(); oi_dn = (loi.diff(42) <= 0).to_numpy()
daily = (T.hour == 0)[:, None]
cl = uni & daily & (fr >= 0.9) & oi_up; cs = uni & daily & (fr <= 0.1) & oi_up; hf = uni & daily & (fr >= 0.9) & oi_dn
prr = prem.rolling(18, min_periods=9).mean().to_numpy()
r = {}
for h in (18, 42):
    y = fwd(h); step = h // 6
    fpaid = (fund.rolling(h).sum().shift(-h)).to_numpy()                       # funding a long pays over the next h bars
    r[f"h{h}"] = {"crowded_long": stat(cl, y, step), "crowded_long_net_of_funding_for_a_short": stat(cl, -(y) + fpaid, step),
                  "high_funding_oi_falling": stat(hf, y, step), "crowded_short": stat(cs, y, step),
                  "crowded_short_net_of_funding_for_a_long": stat(cs, y - fpaid, step),
                  "funding_quintiles_oi_rising": {f"q{i + 1}": stat(uni & daily & oi_up & (fr > i / 5) & (fr <= (i + 1) / 5), y, step) for i in range(5)}}
    pq = np.nanquantile(prr[cl & dev[:, None]], [1 / 3, 2 / 3])
    r[f"h{h}"]["crowded_long_by_premium"] = {"lowest": stat(cl & (prr <= pq[0]), y, step), "middle": stat(cl & (prr > pq[0]) & (prr <= pq[1]), y, step), "highest": stat(cl & (prr > pq[1]), y, step)}
out["thesis2"] = r
print("THESIS 2", json.dumps(r, indent=1), flush=True)
json.dump(out, open("/home/sasha/algopipe-runs/tmp/theses_event_study.json", "w"), indent=1)
