"""Re-runs every validated strategy of a campaign on its validation windows, unrecorded (no trials, no registry lines),
in a fresh process, and compares the metrics with what the campaign recorded; also recomputes net and Sharpe from the
ledger with plain numpy. Never touches a holdout. Model strategies are skipped (their predictions need the jobs).

  python3 scripts/recheck_validation.py ~/algopipe-runs/pilots/council-tf-1
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from bt.validation import apply_overrides
from bt import api
from bt.data.store import Store
from bt.execution import load as EXL
from bt.util import BAR_NS
from pilot import loop as LP


def main(out: str) -> int:
    cfg = json.load(open(os.path.join(out, "config.json")))
    tfs = LP.tf_configs(cfg); st = Store(os.path.expanduser(cfg["store"])); ex = EXL(cfg["execution"])
    os.environ["BT_GOVERNANCE"] = os.path.expanduser(cfg["runs"])       # unrecorded runs may still not touch the vault
    rows = [json.loads(x) for x in open(os.path.join(out, "proposals.jsonl"))]
    bad, n = [], 0
    for r in rows:
        if not r.get("validation") or r.get("validation_error") or r["strategy"]["signal"]["type"] == "model":
            continue
        t = tfs[r["strategy"]["bar"]]
        for w in t["validation"]["windows"]:
            ov = w.get("overrides") or {}                                    # as Pilot.validate_row applies them
            sw = apply_overrides(r["strategy"], {k: v for k, v in ov.items() if not k.startswith("execution.")})
            exw = EXL(apply_overrides(ex, {k[len("execution."):]: v for k, v in ov.items() if k.startswith("execution.")}))
            o = api.run(sw, cfg["data"][w["data"]], exw, st, w["from"], w["to"], runs=None)
            m, rec = o["metrics"], r["validation_metrics"][w["name"]]
            b = o["ledger"].bars; b = b[b["phase"] == "measure"]
            per_year = 86400 * 10**9 // BAR_NS[r["strategy"]["bar"]] * 365
            net = float(b["net"].mean() * per_year * 100); sh = float(b["net"].mean() / b["net"].std() * np.sqrt(per_year))
            n += 1
            for k in ("net", "sharpe", "maxdd", "turn_day"):
                if rec.get(k) is not None and not np.isclose(m[k], rec[k], rtol=1e-6, atol=1e-6):
                    bad.append(f"#{r['n']} {w['name']} {k}: recorded {rec[k]}, re-run {m[k]}")
            if not (np.isclose(net, m["net"], rtol=1e-6) and np.isclose(sh, m["sharpe"], rtol=1e-3)):
                bad.append(f"#{r['n']} {w['name']}: numpy net {net:.4f} Sharpe {sh:.4f} vs metrics {m['net']:.4f} {m['sharpe']:.4f}")
            print(f"#{r['n']} {r['strategy']['bar']} {w['name']}: recorded net {rec['net']:.3f} Sharpe {rec['sharpe']:.3f} | re-run {m['net']:.3f} {m['sharpe']:.3f} "
                  f"| numpy {net:.3f} {sh:.3f}", flush=True)
    print(json.dumps({"windows_checked": n, "problems": bad}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(os.path.expanduser(sys.argv[1])))
