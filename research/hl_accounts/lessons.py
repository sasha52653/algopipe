"""What a finished account campaign showed about each cohort, on development only, as text for the next cohort round.
Usage: lessons.py TREE_DIR COHORTS.json OUT.txt"""
import json, os, re, sys
from pilot import mech as M
from pilot import enumerate as EN


def main(tree_dir, cohorts_path, out):
    cs = [c["name"] for c in json.load(open(cohorts_path))["cohorts"]]
    t = M.Tree(tree_dir); an = EN.load(tree_dir, ("4h", "1d"))
    ev = {n: {"screen": 0, "best": 0.0, "held": 0, "failed": 0, "claims": set()} for n in cs}
    full = []
    for b in ("4h", "1d"):
        p = os.path.join(os.path.expanduser(tree_dir), f"anomalies_{b}.json")
        if os.path.exists(p):
            full += [dict(s, bar=b) for s in json.load(open(p)).get("survivors", [])]
    for s in full:
        for n in set(re.findall(r"field='([a-z0-9_]+)'", s["formula"])) & set(cs):
            ev[n]["screen"] += 1; ev[n]["best"] = max(ev[n]["best"], abs(s["t"]))
    for c in t.claims.values():
        for p in c["predictions"].values():
            st = (p.get("result") or {}).get("state")
            for n in set(re.findall(r"field='([a-z0-9_]+)'", p["expr"])) & set(cs):
                if p["kind"] != "falsifier" and st in ("holds", "weak"):
                    ev[n]["held"] += 1; ev[n]["claims"].add(c["id"])
                elif p["kind"] != "falsifier" and st == "fails":
                    ev[n]["failed"] += 1
    rank = sorted(cs, key=lambda n: -(ev[n]["screen"] + 3 * ev[n]["held"]))
    L = ["WHAT THE FIRST ROUND'S COHORTS SHOWED (development only; a prediction is a signal-level test of a claim, the machine screen is a blind test of every input):"]
    for n in rank:
        e = ev[n]
        if e["screen"] or e["held"] or e["failed"]:
            L.append(f"- {n}: {e['held']} claim predictions held, {e['failed']} failed; among the machine screen's strongest inputs {e['screen']} times" + (f" (best t {e['best']:.1f})" if e["screen"] else ""))
    none = [n for n in cs if not (ev[n]["screen"] or ev[n]["held"] or ev[n]["failed"])]
    if none:
        L.append("- showed nothing and were not used by any claim: " + ", ".join(none))
    shots = [c for c in t.claims.values() if c["status"] == "shot"]
    for c in shots:
        L.append(f"- CLOSED: the claim \"{c['name']}\" passed development and had its validation shot: {(c.get('shot') or {}).get('result')}.")
    coh = [c for c in t.claims.values() if c["status"] == "coherent"]
    if coh:
        L.append("- Coherent claims that never passed development as a strategy (best tuned t): " + "; ".join(
            f"\"{c['name'][:60]}\" ({max([i.get('t') or -9 for i in c['impls']] + [-9]):.2f})" for c in coh))
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
