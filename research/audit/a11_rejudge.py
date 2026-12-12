"""The three books that had a two-month final shot (21 Sep - 24 Nov 2026) and lost, judged by the rule that replaced it:
one hidden window, 21 March to 24 November 2026 (their confirmation months plus the two they lost in). Nothing is
chosen here: each book is the frozen strategy of its shot. PASS as in joint campaign 3: net > 0 with t >= 1, net > 0
with costs doubled and with trades one bar late, no coin above 35% of the profit.
Usage: a11_rejudge.py pilots/council_joint_3.json OUT.json"""
import copy, json, os, sys
from pilot.loop import Pilot, load_config
from bt import api

BOOKS = (("council-joint-1", 9), ("council-joint-1", 10), ("council-joint-2", 1))


def main(cfg_path, out):
    cfg = load_config(cfg_path); cfg["out"] = cfg["out"].rstrip("/") + "-a11"; cfg["campaign"] = "audit-a11"
    P = Pilot(cfg, None, log=lambda m: None); res = []
    for camp, n in BOOKS:
        row = next(r for r in map(json.loads, open(os.path.expanduser(f"~/algopipe-runs/pilots/{camp}/proposals.jsonl"))) if r["n"] == n)
        s = row["strategy"]; P.use(s["bar"]); w = P.tcfg["validation"]["windows"][0]; dk = w["data"]
        def run(ex, frm=w["from"], to=w["to"]):
            m = api.backtest(s, P.datas[dk], ex, P.store, frm, to, panel=P.sess.panel(dk))["metrics"]
            return {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                    "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "top_coin": m.get("top_instrument_share")}
        late = copy.deepcopy(P.ex); late["fill"]["delay_bars"] = 1
        dbl = copy.deepcopy(P.ex); dbl["cost_multiplier"] = 2.0
        r = {"campaign": camp, "n": n, "idea": row.get("idea"), "bar": s["bar"], "expr": s["signal"]["expr"], "window": run(P.ex), "one_bar_late": run(late), "costs_doubled": run(dbl),
             "mar_sep": run(P.ex, to="2026-09-21 00:00"), "sep_nov": run(P.ex, frm="2026-09-21 00:00")}
        v = r["window"]
        r["pass"] = bool(v["net"] > 0 and v["t"] >= 1 and r["one_bar_late"]["net"] > 0 and r["costs_doubled"]["net"] > 0 and (v["top_coin"] is None or v["top_coin"] <= 0.35))
        res.append(r); print(json.dumps(r), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
