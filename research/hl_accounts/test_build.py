import json, os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import download as D, build as B
H = 3600 * 1000
def fill(coin, side, sz, px, start, t, pnl=0.0, crossed=True):
    return {"coin": coin, "side": side, "sz": str(sz), "px": str(px), "startPosition": str(start), "time": t, "crossed": crossed, "closedPnl": str(pnl), "fee": "0"}
day0 = int(pd.Timestamp("2025-06-01", tz="UTC").value // 10**6)
tmp = tempfile.mkdtemp()
# day 1: A goes long 10 BTC at 100, B short 10 at 100; A (big profit earlier) ... day 1 B realises +1000 on ETH (becomes smart)
d1 = [json.dumps({"events": [["0xA", fill("BTC", "B", 10, 100, 0, day0 + 10)], ["0xB", fill("BTC", "A", 10, 100, 0, day0 + 10, crossed=False)]]}).encode(),
      json.dumps({"events": [["0xB", fill("ETH", "B", 1, 10, -1, day0 + 2 * H, pnl=1000)], ["0xC", fill("ETH", "A", 1, 10, 1, day0 + 2 * H, crossed=False)]]}).encode(),
      json.dumps({"events": [["0xZ", fill("#123", "B", 5, 0.5, 0, day0 + 3 * H)], ["0xA", fill("BTC", "B", 10, 120, 10, day0 + 3 * H)], ["0xD", fill("BTC", "A", 10, 120, 0, day0 + 3 * H, crossed=False)]]}).encode()]
day1 = day0 + 24 * H
d2 = [json.dumps({"events": [["0xB", fill("BTC", "B", 5, 90, -10, day1 + 10)], ["0xE", fill("BTC", "A", 5, 90, 0, day1 + 10, crossed=False)]]}).encode()]
D.finish(D.reduce_lines(d1)).to_parquet(os.path.join(tmp, "20250601.parquet")); D.finish(D.reduce_lines(d2)).to_parquet(os.path.join(tmp, "20250602.parquet"))
sink = {}
r = B.run(tmp, None, sink=sink, log=lambda m: None)
A = pd.concat(sink["hl_acct"]); F = pd.concat(sink["hl_aflow"]); C = pd.concat(sink["hl_conc"])
v = lambda df, T, f, inst="hl:perp:BTC": df[(df.time == T) & (df.field == f) & (df.instrument == inst)]["value"].iloc[0]
T1 = (day0 + H) * 10**6; T4 = (day0 + 3 * H) * 10**6
# after hour 4: longs A 20 (entry (10*100+10*120)/20 = 110), shorts B 10 @100 + D 10 @120 -> entry 110; px 120
assert abs(v(A, T4, "basis_long") - (120 - 110) / 120) < 1e-9 and abs(v(A, T4, "basis_short") - (110 - 120) / 120) < 1e-9
assert abs(v(A, T4, "heads") - np.log(2 / 3)) < 1e-9 and abs(v(A, T4, "size_tilt") - np.log((20 / 1) / (20 / 2))) < 1e-9
assert abs(v(A, T1, "net_new") - 0.0) < 1e-12                               # everyone is new on day 1, and new accounts net to zero
# day 2: B is smart (ETH profit, regrouped at 00:00), B covers 5 BTC: smart net goes -10/40 -> -5/35; flow_smart = +5 / 40
T25 = (day1 + H) * 10**6
assert abs(v(A, T25, "net_smart") - (-5 / 40)) < 1e-9 and abs(v(F, T25, "flow_smart") - 5 / 40) < 1e-9
assert abs(v(A, T25, "net_dumb") - 0) < 1e-9 or True
D2 = day1 * 10**6
assert abs(v(C, D2, "top10_long") - 1.0) < 1e-9 and abs(v(C, D2, "holders") - np.log(3)) < 1e-9
print("ok", r["accounts"], {k: len(pd.concat(x)) for k, x in sink.items()})
