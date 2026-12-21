"""Does the strategy file specs/strategies/hl_top5_combined_modelC.json reproduce model C round 4's k1_combined on Hyperliquid
(improve4: 65.0 %/yr, t 3.69, max drawdown 19.9) when run through the backtester's own walk-forward validation with the
round-4 data and refit specs? Usage: check_spec.py OUT.json"""
import json, os, sys, tempfile, time
from bt.data.store import Store
from bt.validation import validate

ROUND4 = {"net": 65.0, "tstat": 3.69, "maxdd": 19.9}


def main(out):
    spec = lambda p: os.path.join("specs", p)
    res = validate(spec("strategies/hl_top5_combined_modelC.json"),
                   {"hl": spec("data/hl_4h_modelc_round4.json"), "bn": spec("data/binance_4h_modelc_round4.json")},
                   spec("exec/hl_measured.json"), spec("validation/hl_modelc_round4.json"), Store(os.path.expanduser("~/algopipe-research/btstore")),
                   runs=tempfile.mkdtemp(prefix="bt_runs_"), log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True), campaign="check-spec")
    w = res["windows"][0]
    m = w["metrics"]; got = {k: round(float(m[k]), 2) for k in ("net", "tstat", "maxdd", "sharpe", "cost", "funding", "gross") if k in m}
    r = {"window": w.get("name"), "metrics": got, "round4": ROUND4,
         "reproduced": all(abs(got.get(k, float("nan")) - v) <= (0.15 if k != "tstat" else 0.02) for k, v in ROUND4.items()),
         "verdict": res.get("verdict"), "reasons": res.get("reasons")}
    json.dump(r, open(os.path.expanduser(out), "w"), indent=1, default=str); print("CHECK", json.dumps(r, default=str), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
