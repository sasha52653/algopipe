"""Cost check of council-ideas-3 #18 (it buys the less liquid coins): flat costs as validated against costs that grow as
liquidity falls (a spread by ADV calibrated on Hyperliquid's measured impact spreads - pessimistic for Binance, whose
books are deeper at the same volume - plus square-root market impact for the book's size)."""
import sys, json, copy
sys.path.insert(0, "/home/sasha/algopipe/src")
import numpy as np, pandas as pd
from pilot.loop import load_config
from bt.data.store import Store
from bt.data import panel as P
from bt import api, strategy as ST

cfg = load_config("/home/sasha/algopipe/pilots/council_ideas_3.json"); store = Store(cfg["store"])
row = [json.loads(l) for l in open("/home/sasha/algopipe-runs/pilots/council-ideas-3/proposals.jsonl") if json.loads(l)["n"] == 18][0]
s = ST.load(row["strategy"])
HL = [[1e5, 19.5], [3e5, 13.6], [7e5, 10.2], [2.3e6, 7.0], [1.44e7, 3.8]]          # audit a4: median impact spread by ADV
half = [[a, b / 2] for a, b in HL]
def imp(cap, curve, coef=1.0):
    return {"schema": "execution/1", "name": "impact", "fill": {"type": "taker_impact", "delay_bars": 0, "slippage_bps": 0.0,
            "curve": {"type": "sqrt", "coef": coef, "spread_by_adv": curve}}, "capital_usd": cap,
            "fees": {"default": {"taker_bps": 4.5}}, "funding": {"enabled": True}}
EX = {"flat 10.4 bps (as validated)": cfg["execution"],
      "half-HL spread, $250k": imp(2.5e5, half), "half-HL spread, $1M": imp(1e6, half),
      "HL spread, $250k": imp(2.5e5, HL), "HL spread, $1M": imp(1e6, HL), "HL spread, $5M": imp(5e6, HL)}
out = {}
for wname, dk, frm, to in (("development (Binance 4h)", "bn_dev", "2021-03-01 00:00", "2026-06-01 00:00"),
                           ("validation (Binance 4h)", "bn_v", "2026-06-01 00:00", "2026-12-01 00:00"),
                           ("Hyperliquid 4h (development)", "hl_dev", "2023-07-01 04:00", "2026-06-01 00:00")):
    ds = cfg["data"][dk]
    if dk == "hl_dev":
        s2 = copy.deepcopy(row["strategy"]); s2["universe"]["venue"] = "hyperliquid"; st = ST.load(s2)
    else:
        st = s
    pn = P.build(store, ds); r = {}
    for k, ex in EX.items():
        if dk == "hl_dev" and k.startswith("half"):
            continue
        o = api.backtest(st, ds, ex, store, frm, to, panel=pn); m = o["metrics"]
        r[k] = {x: round(float(m[x]), 2) for x in ("net", "gross", "cost", "funding", "tstat", "sharpe", "turn_day")}
        print(wname, "|", k, r[k], flush=True)
    out[wname] = r; del pn
json.dump(out, open("/home/sasha/algopipe-research/audit_a6_costs_18.json", "w"), indent=1)
