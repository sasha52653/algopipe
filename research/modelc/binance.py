"""The learned model's recipe on Binance, 2021 to 2026, at today's cost standard and with eight training seeds.

WHAT THIS CAN AND CANNOT SHOW (checked before running, research/hl_xs/README_improve.md): model C was DESIGNED on
Binance, June 2021 to July 2024 (walk-forward fits, a 52-setup sweep, every rejected change), and then tested once on
Binance from August 2024 to November 2026 (+55.8 %/yr at the research's costs, with a 72.9% drawdown) and on Hyperliquid.
So on this exchange:
  design period        2021-06-01 .. 2024-08-01   NOT clean: the recipe was chosen on it
  after the design     2024-08-01 .. 2026-11-25   out of sample for the design, and already read once in November
What the run adds: the same recipe under the engine and costs used now (4.5 bps fee + 5.9 bps slippage a side, funding,
the trades that hold notionals fixed), averaged over eight seeds, with the years and both periods side by side, also one
bar late and with costs doubled. Read as a check of the earlier numbers and of the drawdowns, not as a new clean test.
  recipe     the reference strategy unchanged (64 portable inputs, 3-day market-neutral label, LightGBM, 5 long / 5 short
             of the 100 most traded perps, held 3 days), the universe on Binance; trained on Binance only, all history
             up to each refit, refit every 90 days from 1 June 2021
Usage: binance.py pilots/council_tf_11.json OUT.json"""
import copy, json, sys
import numpy as np, pandas as pd
import features as F
from pilot.loop import Pilot, load_config

START, SPLIT = "2021-06-01 04:00", "2024-08-01 00:00"


def window(b, frm, to):
    t = pd.to_datetime(b["time"].to_numpy() - 1, unit="ns"); m = (t >= pd.Timestamp(frm)) & (t < pd.Timestamp(to)); x = b.loc[m, "net"]
    d = x.groupby(t[m].floor("D")).sum()
    if len(d) < 30 or d.std() == 0:
        return {"days": int(len(d))}
    eq = d.cumsum()
    return {"days": int(len(d)), "net_pct_yr": round(float(d.mean()) * 365 * 100, 1), "t": round(float(d.mean() / d.std() * len(d) ** 0.5), 2),
            "sharpe": round(float(d.mean() / d.std() * 365 ** 0.5), 2), "maxdd_pct": round(float((eq.cummax() - eq).max()) * 100, 1)}


def setup(cfg_path, more_data: dict | None = None):
    """The harness of the Binance run and its strategy (the same config gives the same cached predictions)."""
    c = load_config(cfg_path); c["name"] = c["campaign"] = "modelc-binance"; c["out"] = "~/algopipe-runs/pilots/modelc-binance"
    for k in ("kb", "paper_enroll", "memory", "reference"):
        c.pop(k, None)
    hl = c["data"].get("hl_dev")
    bn = dict(c["data"]["bn_dev"], snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32")
    bn["from"] = "2020-12-01 00:00"
    c["data"] = {"bn_dev": bn, "bn_tail": dict(bn, **{"from": "2025-06-15 00:00"})}
    for k, f in (more_data or {}).items():
        c["data"][k] = f(hl)
    t = c["timeframes"]["4h"]; c["timeframes"] = {"4h": t}
    t["dev"] = {"data": "bn_dev", "from": START, "to": F.END}
    t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "bn_tail", "from": F.END, "to": "2026-12-01 00:00"}]}
    t["tradable_check"] = False
    t["ml"] = dict(t["ml"], refit={"every": "90d", "from": START}, seeds=list(range(8)), compute={"vps_workers": 1}, train_extra=[], train_note="Binance data up to each refit")
    P = Pilot(c, None, log=lambda m: print(m, flush=True))
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json")); base["universe"] = dict(base["universe"], venue="binance")
    return P, base


def main(cfg_path, out):
    P, base = setup(cfg_path)
    res = {"research_november": {"design_period_top5_pct_yr": 74.7, "after_design_top5_pct_yr": 55.8, "after_design_maxdd_pct": 72.9, "note": "the research's own engine and cost levels"}}
    free = copy.deepcopy(P.ex); free["charge_rebalance"] = False
    late = copy.deepcopy(P.ex); late["fill"]["delay_bars"] = 1
    dbl = copy.deepcopy(P.ex); dbl["cost_multiplier"] = 2.0
    for name, ex in (("rebalancing_free", free), ("standard", P.ex), ("one_bar_late", late), ("costs_doubled", dbl)):
        s = copy.deepcopy(base); s["name"] = base["name"] + " / binance / " + name; keep = P.ex; P.ex = ex
        try:
            err = P.check(s)
        finally:
            P.ex = keep
        if err:
            res[name] = {"error": err}; print(name, "ERROR", err, flush=True); json.dump(res, open(out, "w"), indent=1); continue
        _, o = P.last; m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]
        res[name] = {"whole": {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
                               "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "top_coin": m.get("top_instrument_share")},
                     "design_period": window(b, START, SPLIT), "after_design": window(b, SPLIT, F.END), "hidden_months_2026": window(b, "2026-03-21", F.END), "by_year": F.by_year(b)}
        print(name, json.dumps(res[name]), flush=True); json.dump(res, open(out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
