"""Invariants of a finished campaign's log (proposals.jsonl + config.json): every stage decision recomputed from what
was recorded. Exit 0 when every check holds.

  python3 scripts/check_campaign.py ~/algopipe-runs/pilots/council-tf-1
"""
import json, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from bt.validation import rules
from pilot import loop as LP


def main(out: str) -> int:
    cfg = json.load(open(os.path.join(out, "config.json")))
    tfs = LP.tf_configs(cfg)
    rows = [json.loads(x) for x in open(os.path.join(out, "proposals.jsonl"))]
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = []
    note = lambda r, m: bad.append(f"#{r['n']}: {m}")
    seen_fam = {}
    for r in rows:
        if r["n"] != rows.index(r) + 1:
            note(r, "proposal numbers are not consecutive")
    for r in ok:
        bar = r["strategy"]["bar"]; t = tfs[bar]
        g = LP.gate_ok(rules.parse(t["gate"]), r["dev"])            # the gate from the recorded development metrics
        if g != bool(r["gate"]):
            note(r, f"gate recorded {r['gate']} but the development metrics give {g}")
        if r.get("validation"):
            if not r["gate"]:
                note(r, "validated without passing the development gate")
            if r["family"] in seen_fam:
                note(r, f"family validated twice (also #{seen_fam[r['family']]})")
            seen_fam[r["family"]] = r["n"]
            vm = r.get("validation_metrics") or {}
            names = [w["name"] for w in t["validation"]["windows"]]
            if r.get("validation_error"):
                if r["validation"] != "not passed":
                    note(r, "a validation error counted as passed")
            else:
                if set(vm) != set(names):
                    note(r, f"validated on {sorted(vm)}, the {bar} validation windows are {names}")
                env = {"windows": vm, "groups": {"validation": names}, "primary": "validation"}
                try:
                    v = bool(rules.evaluate(rules.parse(t["validation"]["gate"]), env))
                except rules.RuleError:
                    v = False
                if ("passed" if v else "not passed") != r["validation"]:
                    note(r, f"validation recorded {r['validation']} but its metrics give {v}")
            if r["validation"] == "passed" and not r.get("holdout"):
                note(r, "passed validation but was not judged on the holdout")
            if r["validation"] != "passed" and r.get("holdout"):
                note(r, "judged on the holdout without passing validation")
        elif r.get("holdout"):
            note(r, "judged on the holdout without validation")
        if r.get("holdout"):
            hw = set(r["holdout"].get("windows") or {}) - {"dev"}
            names = {w["name"] for w in t["holdout"]["windows"]}
            if r["holdout"].get("verdict") not in ("error", "refused") and hw != names:
                note(r, f"holdout windows {sorted(hw)}, the {bar} holdout windows are {sorted(names)}")
            if bool(r.get("success")) != (r["holdout"].get("verdict") == "pass"):
                note(r, "success does not match the holdout verdict")
        # eligibility: a gate pass that was not validated must say why
        if r["gate"] and not r.get("validation") and "development only" not in (r.get("stage") or ""):
            note(r, f"passed the gate, was not validated, and the stage does not say why: {r.get('stage')!r}")
        for k in ("validation_metrics", "holdout"):                    # hidden fields never in the visible copy
            if k in LP.visible(r):
                note(r, f"{k} is in the visible row")
    # the same idea validated twice within a timeframe (correlated >= same_idea_corr with an earlier validated row)
    val = {r["n"] for r in ok if r.get("validation")}
    for r in ok:
        if r.get("validation"):
            earlier = [x for x in r.get("same_idea") or [] if x.startswith("#") and int(x[1:]) in val and int(x[1:]) < r["n"]]
            if earlier:
                note(r, f"validated although the same idea as validated {earlier}")
    summary = {"proposals": len(rows), "valid": len(ok), "passed_gate": sum(bool(r["gate"]) for r in ok), "validated": len(val),
               "passed_validation": sum(r.get("validation") == "passed" for r in ok), "holdout": sum(bool(r.get("holdout")) for r in ok),
               "successes": sum(bool(r.get("success")) for r in ok), "by_bar": dict(Counter(r["strategy"]["bar"] for r in ok)),
               "problems": bad}
    print(json.dumps(summary, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(os.path.expanduser(sys.argv[1])))
