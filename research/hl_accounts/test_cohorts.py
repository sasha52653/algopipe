import json, os, sys, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import download as D, cohorts as C
H = 3600 * 1000
def fill(coin, side, sz, px, start, t, pnl=0.0, crossed=True, liq=None):
    return {"coin": coin, "side": side, "sz": str(sz), "px": str(px), "startPosition": str(start), "time": t, "crossed": crossed, "closedPnl": str(pnl), "fee": "0", **({"liquidation": liq} if liq else {})}
ev = lambda *x: json.dumps({"events": [list(e) for e in x]}).encode()
d0 = int(pd.Timestamp("2025-06-01", tz="UTC").value // 10**6); tmp = tempfile.mkdtemp()
# day 1: A buys 10 BTC from B at 100 (A takes). day 2: price 110 (C and D trade), so A's day-1 trade has a +100 mark-out, B's -100.
# day 3: nothing but a small trade. day 4 (statistics now include the mark-out): A buys 5 more from E.
days = {"20250601": [ev(("0xA", fill("BTC", "B", 10, 100, 0, d0 + 10)), ("0xB", fill("BTC", "A", 10, 100, 0, d0 + 10, crossed=False)))],
        "20250602": [ev(("0xC", fill("BTC", "B", 1, 110, 0, d0 + 24 * H + 10)), ("0xD", fill("BTC", "A", 1, 110, 0, d0 + 24 * H + 10, crossed=False)))],
        "20250603": [ev(("0xC", fill("BTC", "A", 1, 110, 1, d0 + 48 * H + 10, pnl=0)), ("0xD", fill("BTC", "B", 1, 110, -1, d0 + 48 * H + 10, crossed=False)))],
        "20250604": [ev(("0xA", fill("BTC", "B", 5, 120, 10, d0 + 72 * H + 10)), ("0xE", fill("BTC", "A", 5, 120, 0, d0 + 72 * H + 10, crossed=False)))]}
for k, lines in days.items():
    D.finish(D.reduce_lines(lines)).to_parquet(os.path.join(tmp, k + ".parquet"))
cs = [{"name": "sharp", "top": {"by": "mark", "n": 1}}, {"name": "takers", "where": "taker > 0.5 and vol60 > 0"}, {"name": "bad", "bottom": {"by": "mark_edge", "n": 1}},
      {"name": "big_long", "where": "gross >= 1000 and long_share == 1"}]
assert C.check_cohort({"name": "x1x", "where": "__import__('os')"}) and C.check_cohort({"name": "x1x", "where": "nosuch > 1"}) and C.check_cohort({"name": "Bad"})
assert C.check_cohort({"name": "ok_one", "top": {"by": "pnl60", "n": 0}}) and C.check_cohort({"name": "sharp"}, {"sharp"}) and C.check_cohort(cs[0]) is None
sink = {}; out = os.path.join(tmp, "dir.json")
r = C.run(tmp, None, cs, sink=sink, log=lambda m: None, directory_at="20250604", directory_out=out)
N = pd.concat(sink["hl_cnet"]); F = pd.concat(sink["hl_cflow"])
v = lambda df, T, f: df[(df.time == T * 10**6) & (df.field == f)]["value"]
T4 = d0 + 76 * H                                                             # the first 4-hour boundary of day 4
# day 4: longs A 15, shorts B 10 + E 5 -> open interest 30. A is 'sharp' (mark +100), B is 'bad' (mark-out -1000 bps).
assert abs(v(N, T4, "sharp").iloc[0] - 15 / 30) < 1e-9 and abs(v(N, T4, "bad").iloc[0] - (-10 / 30)) < 1e-9
assert abs(v(F, T4, "sharp").iloc[0] - 5 / 20) < 1e-9 and len(v(F, T4, "bad")) == 0          # A bought 5 against an open interest of 20; B did not trade
assert abs(v(N, T4, "big_long").iloc[0] - 15 / 30) < 1e-9
# on day 2 nobody has a mark-out yet: 'sharp' is empty, 'takers' is A (the only taker of day 1)
T2 = d0 + 28 * H
assert abs(v(N, T2, "sharp").iloc[0]) < 1e-12 and abs(v(N, T2, "takers").iloc[0] - 10 / 22) < 1e-9
dr = json.load(open(out)); assert dr["as_of"] == "20250604" and dr["leaders"]["mark"][0]["id"] == "0xA" and "vol60" in dr["quantiles"]
print("ok", r["cohorts"], r["rows"])
