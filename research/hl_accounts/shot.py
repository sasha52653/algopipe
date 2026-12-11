"""One validation shot, by the user's decision, for a claim's best implementation that cleared the development gate (t >= 2)
but not the claim's attempt-adjusted bar. The row is judged exactly as the campaign judges one; the result is written next
to the campaign (shot_<claim>.json), and the claim is closed in the tree.
Usage: shot.py CONFIG CLAIM_ID"""
import copy, json, os, sys
from pilot.loop import Pilot, load_config
from pilot import mech as M


def main(cfg_path, cid):
    cfg = load_config(cfg_path); P = Pilot(cfg, None, log=print)
    t = M.Tree(cfg["tree"]["path"]); c = t.claims[cid]
    assert c["status"] == "coherent", c["status"]
    rows = [r for r in P.rows if r.get("claim") == cid and r["status"] == "ok" and r.get("gate")]
    tt = lambda r: ((r.get("tune") or {}).get("tuned") or {}).get("tstat") or -9
    r = copy.deepcopy(max(rows, key=tt))
    print("claim", cid, c["name"], "| implementation", r["n"], "tuned t", tt(r), "|", r["strategy"]["bar"], r["strategy"]["signal"]["expr"][:300])
    P.advance(r)
    h = r.get("holdout") or {}
    out = {"claim": cid, "name": c["name"], "n": r["n"], "strategy": r["strategy"], "tuned": (r.get("tune") or {}).get("tuned"), "validation": r.get("validation"),
           "windows": h.get("windows"), "robustness": h.get("robustness"), "reasons": h.get("reasons"), "note": "validation shot granted by the user for an implementation below the attempt-adjusted bar"}
    json.dump(out, open(os.path.join(cfg["out"], f"shot_{cid}.json"), "w"), indent=1, default=float)
    c["status"] = "shot"; c["shot"] = {"campaign": P.campaign, "n": r["n"], "result": r.get("validation"), "by": "user decision"}; t.save()
    print("RESULT", r.get("validation"), json.dumps({k: {m: round(v, 2) for m, v in w.items() if isinstance(v, (int, float))} for k, w in (h.get("windows") or {}).items()}))
    print("reasons", h.get("reasons")); print("robustness", json.dumps(h.get("robustness"), default=float)[:900])


if __name__ == "__main__":
    main(*sys.argv[1:])
