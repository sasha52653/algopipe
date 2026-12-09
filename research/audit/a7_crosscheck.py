"""The five validated strategies of the ideas campaigns through the corrected check on Hyperliquid (book resized to
Hyperliquid's universe, counted only when invested at least half as much, open interest no longer skipped)."""
import sys, json
sys.path.insert(0, "/home/sasha/algopipe/src")
from pilot.loop import load_config, Pilot
cfg = load_config("/home/sasha/algopipe/pilots/council_ideas_5.json")
cfg = load_config(dict(cfg, out="/tmp/a7_out", campaign="a7-crosscheck"))
P = Pilot(cfg, None, log=lambda m: None)
out = {}
for camp, n in (("council-ideas-2", 46), ("council-ideas-3", 18), ("council-ideas-4", 38), ("council-ideas-4", 42), ("council-ideas-4", 44)):
    r = [json.loads(l) for l in open(f"/home/sasha/algopipe-runs/pilots/{camp}/proposals.jsonl") if json.loads(l)["n"] == n][0]
    s = r["strategy"]; P.use(s["bar"])
    a = P.dev_also(s, main_exposure=float(r["dev"].get("gross_exposure") or 0.0))
    out[f"{camp}#{n}"] = {"old": r.get("also"), "new": a, "main_exposure": r["dev"].get("gross_exposure")}
    print(f"{camp}#{n} [{s['bar']}] main exposure {r['dev'].get('gross_exposure')}: old {json.dumps(r.get('also'))[:160]}\n   new {json.dumps(a)}", flush=True)
json.dump(out, open("/home/sasha/algopipe-research/audit_a7_crosscheck.json", "w"), indent=1)
