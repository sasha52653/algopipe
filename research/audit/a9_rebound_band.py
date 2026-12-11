"""The long-exit rebound with a no-trade band, on Hyperliquid's long history: can cutting turnover turn the signal that
ranked coins at t 4 (and earned only its costs) into a strategy?

Fixed before any validation number is seen:
  signal   the machine screen's 4h formula, unchanged: minus the 30-day rank of (long exits - short covering) over 3 days;
           high = the coin's longs were flushed far more than usual for that coin.
  book     long the top 10, short the bottom 10; $2M universe, 60 days of history, at least 25 names; no stops.
  tuned on development (1 Jan 2024 - 20 Mar 2026) only: keep in {0, 10, 20, 30} x hold_bars in {1, 3, 6}; the setting with
           the highest development t is taken.
  the validation look (21 Mar - 20 Sep 2026) is taken ONLY IF that t is at least 2 and at least 60% of the banded settings
           (keep > 0) are profitable on development. PASS: net > 0 with t >= 1, and net > 0 with costs doubled.
Usage: a9_rebound_band.py CONFIG OUT.json"""
import json, sys
import numpy as np
from pilot.loop import Pilot, load_config, dev_window
from bt import api

EXPR = "0 - ts_rank(sum(ext(name='hl_oiflow', field='oi_ll'), 18) - sum(ext(name='hl_oiflow', field='oi_sc'), 18), 180)"
KEEPS, HOLDS = (0, 10, 20, 30), (1, 3, 6)


def strat(keep, hold):
    return {"schema": "strategy/1", "name": f"long-exit rebound, keep {keep}, hold {hold}", "bar": "4h",
            "universe": {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 2e6, "adv_days": 7, "min_history_days": 60},
            "signal": {"type": "expression", "expr": EXPR},
            "portfolio": {"type": "top_bottom", "n_long": 10, "n_short": 10, "gross": 1.0, "weight": "equal", "hold_bars": hold, "min_names": 25, **({"keep": keep} if keep else {})}}


def row(o, **kw):
    m = o["metrics"]
    return {**kw, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
            "funding": round(float(m["funding"]), 1), "turn_day": round(float(m["turn_day"]), 3), "maxdd": round(float(m["maxdd"]), 1),
            "top_instrument_share": m.get("top_instrument_share")}


def main(cfg_path, out):
    cfg = load_config(cfg_path); cfg["out"] = cfg["out"].rstrip("/") + "-a9"; cfg["campaign"] = "audit-a9"
    P = Pilot(cfg, None, log=lambda m: None); P.use("4h"); w = dev_window(P.tcfg)
    res = {"expr": EXPR, "dev_window": w, "dev": []}
    for keep in KEEPS:
        for hold in HOLDS:
            o = api.backtest(strat(keep, hold), P.datas[P.dk], P.ex, P.store, w["from"], w["to"], panel=P.sess.panel(P.dk))
            r = row(o, keep=keep, hold=hold); r["by_year"] = {str(k): round(float(v) * 100, 1) for k, v in
                                                              o["ledger"].bars.assign(y=lambda b: (b["time"].astype("datetime64[ns]")).dt.year).query("phase == 'measure'").groupby("y")["net"].sum().items()}
            res["dev"].append(r); print("dev", r, flush=True)
    best = max(res["dev"], key=lambda r: r["t"]); banded = [r for r in res["dev"] if r["keep"] > 0]
    breadth = float(np.mean([r["net"] > 0 for r in banded]))
    res["choice"] = best; res["breadth_banded"] = round(breadth, 2)
    res["look"] = bool(best["t"] >= 2.0 and breadth >= 0.6)
    print("choice", best, "| banded settings profitable:", breadth, "| validation look:", res["look"], flush=True)
    if res["look"]:
        vw = P.tcfg["validation"]["windows"][0]; dk = vw["data"]
        for k in [k for k in P.sess.panels if k != dk]:
            del P.sess.panels[k]
        P.sess.ctx.clear()
        o = api.backtest(strat(best["keep"], best["hold"]), P.datas[dk], P.ex, P.store, vw["from"], vw["to"], panel=P.sess.panel(dk))
        v = row(o, window=[vw["from"], vw["to"]]); v["net_costs_doubled"] = round(v["net"] + v["cost"], 1)
        res["validation"] = v; res["pass"] = bool(v["net"] > 0 and v["t"] >= 1.0 and v["net_costs_doubled"] > 0)
        print("validation", v, "PASS" if res["pass"] else "not passed", flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
