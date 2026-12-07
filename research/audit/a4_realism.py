"""Audit 4: modelling realism.

  ghosts      after a delisting the stores keep flat, zero-volume bars (Binance archive, the Hyperliquid snapshot
              archive): how often are such bars, or zero-volume bars inside a history, in the universe, and how much of
              a strategy's position sits on them
  costs       Hyperliquid's own impact spread (asset contexts) by liquidity, against the flat 4.5 + 5.9 bps the
              backtests charge
  survivors   the screen's strongest daily effects (low liquidity, low volatility) re-run: as tested, without ghost or
              zero-volume bars, and with costs that grow with order size relative to volume (taker_impact)"""
import sys, json, copy, time, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, "/home/sasha/algopipe/src")
from bt.data.store import Store
from bt.data import panel as P
from bt import api, strategy as ST
from bt.strategy.build import universe_mask
from pilot.loop import load_config

cfg = load_config("/home/sasha/algopipe/pilots/council_wf_1.json")
store = Store(cfg["store"]); EX0 = cfg["execution"]; out = {}
UNI = {"min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 30}


def ghosts(pn, u):
    v = pn["volume_raw"]; T = len(pn.times)
    traded = np.isfinite(v) & (v > 0)
    real_end = np.where(traded.any(0), T - 1 - traded[::-1].argmax(0), -1)
    ghost = np.arange(T)[:, None] > real_end[None, :]
    zero_inside = ~ghost & np.isfinite(pn["close"]) & ~traded
    return ghost, zero_inside


for dk, frm in (("bn1d_dev", "2021-03-01 00:00"), ("hl_dev", "2023-09-01 04:00"), ("bn_dev", "2021-03-01 00:00")):
    ds = cfg["data"][dk]; pn = P.build(store, ds); mv = pn.main_view(); u = universe_mask({"universe": UNI}, mv)
    g, z = ghosts(mv, u)
    ins = np.array(mv.instruments)
    gi = (g & u).sum(0)
    out[f"ghosts_{dk}"] = {"universe_bars": int(u.sum()), "ghost_universe_bars": int((g & u).sum()), "zero_volume_universe_bars": int((z & u).sum()),
                           "instruments_with_ghost_universe_bars": int((gi > 0).sum()),
                           "examples": [(str(ins[i]), int(gi[i])) for i in np.argsort(-gi)[:6] if gi[i] > 0]}
    print(dk, out[f"ghosts_{dk}"], flush=True)
    del pn, mv

# ---------------------------------------------------------------- Hyperliquid impact spreads by liquidity
ds = dict(cfg["data"]["hl_dev"], **{"from": "2025-01-01 00:00"}); pn = P.build(store, ds).main_view()
sp = pn["ctx.spread_bps"]; from bt.data.universe import adv_usd
adv = adv_usd(pn, 7); ok = np.isfinite(sp) & np.isfinite(adv) & (adv > 0)
q = pd.qcut(np.log(adv[ok]), 5, labels=False)
out["hl_impact_spread_bps_by_adv_quintile"] = {int(k): {"median_adv_musd": round(float(np.median(adv[ok][q == k]) / 1e6), 1),
                                                        "median_spread_bps": round(float(np.median(sp[ok][q == k])), 1),
                                                        "p90_spread_bps": round(float(np.percentile(sp[ok][q == k], 90)), 1)} for k in range(5)}
print("hl impact spread", out["hl_impact_spread_bps_by_adv_quintile"], flush=True)
del pn

# ---------------------------------------------------------------- the screen's daily survivors, re-run
def tb(expr, uni, hold=1, n=15):
    return {"schema": "strategy/1", "name": "audit", "bar": "1d", "universe": dict(uni, venue="binance", kind="perp"),
            "signal": {"type": "expression", "expr": expr}, "portfolio": {"type": "top_bottom", "n_long": n, "n_short": n, "gross": 1.0, "hold_bars": hold, "min_names": 40}}


IMPACT = lambda cap: {"schema": "execution/1", "name": f"impact {cap}", "fill": {"type": "taker_impact", "delay_bars": 0, "slippage_bps": 0.0,
                                                                               "curve": {"type": "sqrt", "spread_bps": 2.0, "coef": 1.0}},
                      "capital_usd": cap, "fees": {"default": {"taker_bps": 4.5}}, "funding": {"enabled": True}}
ds = cfg["data"]["bn1d_dev"]; pn = P.build(store, ds)
res = {}
for name, expr in (("low liquidity (-logadv_rel)", "-logadv_rel()"), ("low volatility (-logsig)", "-logsig()"), ("low pvcorr", "-pvcorr()")):
    r = {}
    for tag, uni, ex in (("as screened", UNI, EX0), ("active universe (no zero-volume days)", dict(UNI, min_active_share=1.0, active_days=7), EX0),
                         ("impact costs, $100k book", UNI, IMPACT(1e5)), ("impact costs, $1M book", UNI, IMPACT(1e6)), ("costs doubled", UNI, dict(EX0, cost_multiplier=2.0)),
                         ("one day late", UNI, dict(EX0, fill=dict(EX0["fill"], delay_bars=1)))):
        o = api.backtest(tb(expr, uni, hold=5), ds, ex, store, "2021-03-01 00:00", "2026-06-01 00:00", panel=pn)
        m = o["metrics"]; r[tag] = {"net": round(m["net"], 1), "t": round(m["tstat"], 2), "cost": round(m["cost"], 1), "gross": round(m["gross"], 1)}
    res[name] = r; print(name, json.dumps(r), flush=True)
out["daily_survivors"] = res
json.dump(out, open("/home/sasha/algopipe-research/audit_a4.json", "w"), indent=1, default=str)
