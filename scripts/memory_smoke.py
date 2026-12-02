"""Memory check of the heaviest stages of a config's timeframe before a campaign: one scripted strategy through
development, validation and a stand-in holdout with the same data lengths as the real ones but moved to an earlier,
unreserved period (its own runs folder and vault), so the real holdout is never touched. Prints peak memory.

  python3 scripts/memory_smoke.py pilots/council_tf_2.json 1m --shift-days 365
"""
import argparse, copy, json, os, resource, sys, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from pilot import loop as LP, proposers as PR
from bt.validation import governance as GV


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("bar"); ap.add_argument("--shift-days", type=int, default=365)
    ap.add_argument("--root", default="~/algopipe-runs/memsmoke"); a = ap.parse_args()
    c = copy.deepcopy(LP.load_config(a.config)); root = os.path.expanduser(a.root)
    sub = LP.tf_configs(c)[a.bar]; sh = pd.Timedelta(days=a.shift_days)
    mv = lambda t: (pd.Timestamp(t) - sh).strftime("%Y-%m-%d %H:%M")
    keys = {w["data"] for w in sub["validation"]["windows"] + sub["holdout"]["windows"]}
    for k in keys:                                                # the same lengths, a year earlier
        c["data"][k + "_s"] = dict(c["data"][k], **{"from": mv(c["data"][k]["from"]), "to": mv(c["data"][k]["to"])})
    t = {"dev": sub["dev"], "validation": {"gate": "all(validation, net > -100000)",
                                           "windows": [dict(w, data=w["data"] + "_s", **{"from": mv(w["from"]), "to": mv(w["to"])}) for w in sub["validation"]["windows"]]},
         "holdout": {"windows": [dict(w, data=w["data"] + "_s", **{"from": mv(w["from"]), "to": mv(w["to"])}) for w in sub["holdout"]["windows"]]},
         "tradable_check": False}
    c.pop("kb", None); c.pop("timeframes", None)
    c.update(name="memsmoke", campaign="memsmoke", runs=root + "/runs", out=root + "/out", budget={"proposals": 1, "usd": 1},
             gate="net > -100000", timeframes={a.bar: t})
    import shutil; shutil.rmtree(root, ignore_errors=True); os.makedirs(c["runs"])
    os.environ["BT_GOVERNANCE"] = c["runs"]
    for w in t["holdout"]["windows"]:
        for v in LP.api.venues(c["data"][w["data"]]):
            try:
                GV.Vault(c["runs"]).reserve(v, w["from"], None, "stand-in holdout")
            except ValueError:
                pass
    s = {"schema": "strategy/1", "name": "memory smoke", "bar": a.bar, "universe": {"venue": "binance", "kind": "perp", "min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 10},
         "signal": {"type": "expression", "expr": "-sum(lret, 120) / sigma + rank(beta_btc2(days=150))"},
         "portfolio": {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": 240, "min_names": 16}}
    t0 = time.time()
    pl = LP.Pilot(c, PR.ScriptedProposer([s]), log=lambda m: print(round(time.time() - t0), m, flush=True)); pl.run()
    r = pl.rows[0]
    print(json.dumps({"stage": r.get("stage"), "holdout": (r.get("holdout") or {}).get("verdict"), "seconds": round(time.time() - t0),
                      "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}))


if __name__ == "__main__":
    main()
