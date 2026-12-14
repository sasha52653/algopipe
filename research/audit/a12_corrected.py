"""The learned model (model C, 5 long / 5 short on Hyperliquid) after the audit's fixes: the same walk-forward as before
(retrained every 90 days from October 2024 on everything earlier, to 24 November 2026), on a panel whose fill uses past
bars only, with a new position needing a bar the venue reported. Three runs of the one frozen strategy, nothing tuned:
  rebalancing_free  as every run before 14 December: holding a fixed notional through a move costs nothing
  standard          the cost spec as it is now: those trades are charged (trades at the close that forms the signal)
  one_bar_late   trades one 4h bar after the signal
  costs_doubled  as_before with fees and slippage doubled
Before the fixes the first run gave +67.9 %/yr, t 3.33 (2024 -6.2%, 2025 +63.0%, 2026 +89.1%).
Also counts what the fill change did to the Hyperliquid panel.
Usage: a12_corrected.py pilots/council_tf_11.json OUT.json"""
import copy, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import features as F                                                         # noqa: E402


def fill_change(panel) -> dict:
    seen = panel["seen"] > 0; live = panel["live"] > 0; T = len(seen); idx = np.arange(T)[:, None]
    first = np.where(seen.any(0), seen.argmax(0), T); last = np.where(seen.any(0), T - 1 - seen[::-1].argmax(0), -1)
    old = (idx >= first[None, :]) & (idx <= last[None, :])                   # the range the old fill treated as live
    return {"cells_live_now": int(live.sum()), "gap_cells_filled_now": int((live & ~seen).sum()), "gap_cells_the_old_fill_carried_that_are_now_missing": int((old & ~live).sum()),
            "cells_carried_after_a_last_bar_now": int((live & ~old).sum()), "instruments": int(seen.any(0).sum()), "bars": int(T)}


def main(cfg_path, out):
    P, base = F.setup(cfg_path, campaign="audit-a12-corrected")
    res = {"before_the_fixes": {"net": 67.9, "t": 3.33}}
    P.use("4h"); res["panel"] = fill_change(P.sess.panel(P.dk)); print("panel", json.dumps(res["panel"]), flush=True)
    late = copy.deepcopy(P.ex); late["fill"]["delay_bars"] = 1
    dbl = copy.deepcopy(P.ex); dbl["cost_multiplier"] = 2.0
    free = copy.deepcopy(P.ex); free["charge_rebalance"] = False              # audit finding 15: the cost spec now charges the trades that hold each notional fixed
    for name, ex in (("rebalancing_free", free), ("standard", P.ex), ("one_bar_late", late), ("costs_doubled", dbl)):
        s = copy.deepcopy(base); s["name"] = base["name"] + " / " + name; keep = P.ex; P.ex = ex
        try:
            err = P.check(s)
        finally:
            P.ex = keep
        if err:
            res[name] = {"error": err}; print(name, "ERROR", err, flush=True); continue
        _, o = P.last; m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]
        per = F.by_year(b)
        res[name] = {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
                     "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "by_year": per}
        print(name, json.dumps(res[name]), flush=True); json.dump(res, open(out, "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
