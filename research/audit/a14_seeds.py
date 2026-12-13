"""How much of the learned model's walk-forward result is the luck of its training seeds? After the audit's fixes the
same strategy gave +55.3 %/yr (t 2.85) where it had given +67.9 (t 3.33), although the fill change touched no bar of the
Hyperliquid panel and three of 3.5 million on Binance. If retraining on almost the same rows moves the result that far,
other seeds will too. The one frozen strategy, the same walk-forward, four pairs of seeds; nothing is chosen from this.
Usage: a14_seeds.py pilots/council_tf_11.json OUT.json"""
import copy, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import features as F                                                         # noqa: E402
from pilot import loop as LP                                                 # noqa: E402

SEEDS = ([0, 1], [2, 3], [4, 5], [6, 7])


def main(cfg_path, out):
    res = {}; real = LP.load_config
    for sd in SEEDS:
        def load(path, sd=sd):
            c = real(path)
            for t in c["timeframes"].values():
                if t.get("ml"):
                    t["ml"]["seeds"] = list(sd)
            return c
        F.load_config = load
        P, base = F.setup(cfg_path, campaign="audit-a14-seeds-" + "-".join(map(str, sd)))
        err = P.check(copy.deepcopy(base)); k = ",".join(map(str, sd))
        if err:
            res[k] = {"error": err}; print(k, "ERROR", err, flush=True); continue
        _, o = P.last; m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; yr = pd.to_datetime(b["time"]).dt.year
        res[k] = {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "maxdd": round(float(m["maxdd"]), 1),
                  "by_year": {int(y): round(float(b.loc[yr == y, "net"].sum()) * 100, 1) for y in sorted(yr.unique())}}
        print(k, json.dumps(res[k]), flush=True); json.dump(res, open(out, "w"), indent=1)
        del P
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
