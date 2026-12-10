"""Audit of the idea campaigns' search: the funnel, what the council has and has not touched, repetition.
Usage: a8_search.py PILOTS_DIR OUT.json campaign..."""
import sys, json, re, os, collections as C
root, out, camps = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, "src")
from bt.features import FEATURES
from bt.strategy.expr import ARITY
R = []
for c in camps:
    for l in open(f"{root}/{c}/proposals.jsonl"):
        r = json.loads(l); r["camp"] = c; R.append(r)
tok = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(")
res = {"rows": len(R)}
fun = C.OrderedDict(); 
def stage(r):
    if r.get("status") != "ok": return "invalid (" + str(r.get("status")) + ")"
    t = r.get("tune") or {}
    if t and not t.get("breadth_ok", True): return "failed breadth"
    if not r.get("gate"): return "failed tuned gate"
    f = r.get("folds") or {}
    if f and not f.get("ok", True): return "failed folds"
    if not r.get("eligible"): return "not eligible (other)"
    return "validated shot"
res["funnel"] = dict(C.Counter(stage(r) for r in R))
res["funnel_by_camp"] = {c: dict(C.Counter(stage(r) for r in R if r["camp"] == c)) for c in camps}
res["stages_text"] = dict(C.Counter(str(r.get("stage"))[:70] for r in R).most_common(15))
ok = [r for r in R if r.get("strategy")]
feat = C.Counter(); ops = C.Counter(); ext = C.Counter(); xr = C.Counter(); nfeat = C.Counter(); sigt = C.Counter(); port = C.Counter(); bars = C.Counter(); holds = C.Counter()
pairs = C.Counter(); sets = C.Counter()
for r in ok:
    s = r["strategy"]; sg = s.get("signal", {}); sigt[sg.get("type")] += 1; port[s.get("portfolio", {}).get("type")] += 1; bars[s.get("bar")] += 1
    e = json.dumps(sg)
    names = set(tok.findall(e)); fs = set()
    for n in names:
        if n in FEATURES: fs.add(n)
        elif n in ARITY: ops[n] += 1
    for m in re.findall(r"ext\(name='([^']+)',\s*field='([^']+)'", e): ext[m[0] + "." + m[1]] += 1; fs.add("ext:" + m[0])
    for m in re.findall(r"xr\(name='([^']+)'", e): xr[m] += 1; fs.add(m)
    for m in re.findall(r"d_[a-z0-9_]+", e): fs.add("derived")
    fs.discard("xr"); fs.discard("ext")
    for f in fs: feat[f] += 1
    nfeat[len(fs)] += 1; sets[tuple(sorted(fs))] += 1
    hb = s.get("portfolio", {}).get("hold_bars"); holds[(s.get("bar"), hb)] += 1
res["signal_types"] = dict(sigt); res["portfolio_types"] = dict(port); res["bars"] = dict(bars)
res["features_used"] = dict(feat.most_common()); res["features_never"] = sorted(set(FEATURES) - set(feat) - {"xr", "ext", "factor_ret", "alt_ret"})
res["n_features_catalog"] = len(FEATURES); res["ops_used"] = dict(ops.most_common()); res["ops_never"] = sorted(set(ARITY) - set(ops))
res["ext_used"] = dict(ext.most_common()); res["inputs_per_signal"] = dict(sorted(nfeat.items()))
res["distinct_input_sets"] = len(sets); res["top_input_sets"] = [[list(k), v] for k, v in sets.most_common(12)]
ideas = C.Counter((r["camp"], r.get("idea")) for r in R if r.get("idea")); res["ideas_distinct"] = len(ideas); res["impl_per_idea"] = dict(sorted(C.Counter(ideas.values()).items()))
res["idea_names_across_camps"] = len(set(k[1].lower() for k in ideas))
res["universe_keys"] = dict(C.Counter(k for r in ok for k in r["strategy"].get("universe", {})))
res["risk_rules"] = dict(C.Counter(x.get("rule") for r in ok for x in r["strategy"].get("risk", [])))
res["members"] = dict(C.Counter((r.get("member"), r.get("model")) .__str__() for r in R))
res["source"] = dict(C.Counter(bool(r.get("source")) for r in R)); res["cost"] = round(sum(r.get("cost") or 0 for r in R), 1)
res["seconds_backtest"] = round(sum(r.get("seconds") or 0 for r in R) / 3600, 2)
res["variants_run"] = sum((r.get("tune") or {}).get("variants", 0) for r in R)
near = [r["nearest"][1] for r in R if r.get("nearest") and isinstance(r["nearest"][1], (int, float))]
res["nearest_corr"] = {"n": len(near), ">0.5": sum(x > 0.5 for x in near), ">0.8": sum(x > 0.8 for x in near)}
# how close failures were: tuned t distribution
ts = [(r.get("tune") or {}).get("tuned", {}).get("tstat") for r in R]; ts = [t for t in ts if t is not None]
res["tuned_t"] = {"n": len(ts), "<0": sum(t < 0 for t in ts), "0-1": sum(0 <= t < 1 for t in ts), "1-2": sum(1 <= t < 2 for t in ts), ">=2": sum(t >= 2 for t in ts)}
bt = [(r.get("tune") or {}).get("best", {}).get("t") for r in R]; bt = [t for t in bt if t is not None]
res["best_combo_t"] = {"n": len(bt), ">=2": sum(t >= 2 for t in bt), ">=3": sum(t >= 3 for t in bt)}
res["errors_top"] = C.Counter(str(e)[:80] for r in R for e in (r.get("errors") or [])).most_common(8)
res["hold_by_bar"] = {f"{k[0]}/{k[1]}": v for k, v in holds.most_common(25)}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
