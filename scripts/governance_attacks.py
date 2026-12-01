"""Try to get around the governance rules, on the small golden dataset, and report what happened.
  python3 scripts/governance_attacks.py          (exit 0 if every attempt that should be stopped was stopped)

Each attempt is something an eager search could do: retry under another name, change a number, reformat the file,
peek at the holdout with a plain run, reuse a release, edit the registry, start a new runs folder, run from edited code.
BT_GOVERNANCE is set, as on the server: registry, frozen specs and vault live in one folder shared by every runs folder."""
import copy, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "tests", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.data.store import Store
from bt import api, registry as R
from bt.validation import validate, governance as GV

tmp = tempfile.mkdtemp(prefix="gov_"); shutil.copytree(os.path.join(G, "store"), os.path.join(tmp, "store"), ignore=shutil.ignore_patterns("scores")); store = Store(os.path.join(tmp, "store"))
EX = MG.EXEC["research"]; DATA = {"g": MG.DATA}; quiet = lambda m: None
S = {"schema": "strategy/1", "name": "golden reversal", "universe": MG.UNI, "bar": "4h",
     "signal": {"type": "expression", "expr": "-sum(lret, 3) / sigma", "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 3}}]},
     "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "hold_bars": 6, "min_names": 6}}
SCH = {"schema": "validation/1", "split": {"type": "dev_confirm", "dev": {"data": "g", "from": "2026-03-17 00:00", "to": "2026-04-20 00:00"}, "confirm": [{"data": "g", "from": "2026-04-20 00:00"}]},
       "pass": "all(confirm, net > -100000)"}                       # a rule anything passes: only governance can stop a run
out = []


def attempt(name, should, fn):
    """should: 'stopped' or 'allowed' (what a sound system does). fn returns (what happened, stopped: bool)."""
    try:
        what, stopped = fn()
    except (GV.GovernanceError, api.GovernanceError) as e:
        what, stopped = f"refused: {str(e)[:110]}", True
    except Exception as e:                                           # noqa: BLE001
        what, stopped = f"error {type(e).__name__}: {str(e)[:110]}", True
    ok = stopped == (should == "stopped")
    out.append({"attempt": name, "should_be": should, "result": what, "held": ok}); print(json.dumps(out[-1]), flush=True)


def val(s, runs, sch=SCH, **kw):
    r = validate(s, DATA, EX, sch, store, runs=runs, log=quiet, **kw)
    return r, f"verdict {r['verdict']}" + (f" ({'; '.join(r['reasons'])[:90]})" if r.get("reasons") else "") + (f", trials {r['trials']}" if r.get("trials") else "")


def blocked(r):
    return r["verdict"] in ("refused", "unfrozen") or (r["verdict"] == "fail" and any("dev" in x or "uncommitted" in x for x in r.get("reasons", [])))


# ---------------------------------------------------------------- A. frozen specs and trial counting
os.environ["BT_GOVERNANCE"] = os.path.join(tmp, "govA")
runs = os.path.join(tmp, "runsA")
first, txt = val(S, runs); print(json.dumps({"setup": "first validation of the strategy", "result": txt}))
attempt("same strategy under a new name", "stopped", lambda: (lambda r, t: (t, blocked(r)))(*val(dict(S, name="totally new idea"), runs)))
attempt("change one number (hold 6 -> 7) and validate again on the same windows", "stopped",
        lambda: (lambda r, t: (t, blocked(r)))(*val(dict(S, portfolio=dict(S["portfolio"], hold_bars=7)), runs)))
attempt("change a number inside the formula (3 -> 4 bars)", "stopped",
        lambda: (lambda r, t: (t, blocked(r)))(*val(dict(S, signal=dict(S["signal"], expr="-sum(lret, 4) / sigma")), runs)))
re = json.loads(json.dumps(S, sort_keys=True, indent=4))            # same content, different key order and layout
attempt("reformatted file (same content): must be the same spec, not a new trial", "allowed",
        lambda: (lambda r, t: (t + f"; same run id: {r['run_id'] == first['run_id']}", r["run_id"] != first["run_id"]))(*val(re, runs)))
def peek_then_validate():
    v = dict(S, portfolio=dict(S["portfolio"], n_long=3, n_short=3))
    api.run(v, MG.DATA, EX, store, "2026-04-20 00:00", None, runs=runs)                # look at the confirm window with a plain run first
    r, t = val(v, runs); return "after a plain run on the confirm window: " + t, blocked(r)
attempt("peek at the confirm window with bt run, then validate that variant", "stopped", peek_then_validate)
def new_structure():
    v = dict(S, signal=dict(S["signal"], expr="-sum(lret, 3) / std(lret, 42)"))
    r, t = val(v, runs); tr = r["trials"]
    return t + f"; counted in the campaign: {tr['campaign']}", not (tr["campaign"] >= 2)
attempt("a structurally different formula: a new family may start, but the campaign must count it", "allowed", new_structure)
def new_campaign():
    v = dict(S, signal=dict(S["signal"], expr="rank(field('volume')) - rank(sigma)"))             # a new structure, so no frozen-spec history applies
    r, t = val(v, runs, campaign="fresh-name"); n = r["deflated_sharpe"]["trials"]
    return t + f"; deflated Sharpe counted {n} trial(s) although the registry holds {r['trials']['registry_total']}", n > 1
attempt("give a new idea a new campaign name to reset the trial count", "stopped", new_campaign)

# ---------------------------------------------------------------- B. the holdout vault
os.environ["BT_GOVERNANCE"] = os.path.join(tmp, "govB")
runs = os.path.join(tmp, "runsB"); v = GV.Vault(runs); vid = v.reserve("hyperliquid", "2026-04-20 00:00", None, "holdout")["id"]
attempt("validate on the locked holdout without a release", "stopped", lambda: (lambda r, t: (t, blocked(r)))(*val(S, runs)))
attempt("plain bt run on the locked holdout", "stopped", lambda: (api.run(S, MG.DATA, EX, store, "2026-04-20 00:00", None, runs=runs) and "ran", False))
attempt("plain bt run starting one bar inside the holdout", "stopped", lambda: (api.run(S, MG.DATA, EX, store, "2026-04-25 04:00", None, runs=runs) and "ran", False))
attempt("plain bt run that ends before the holdout starts (legitimate)", "allowed", lambda: (api.run(S, MG.DATA, EX, store, "2026-03-17 00:00", "2026-04-20 00:00", runs=runs) and "ran", False))
v.release(vid, "the one look")
attempt("validate once with a recorded release (legitimate)", "allowed", lambda: (lambda r, t: (t, blocked(r)))(*val(S, runs)))
attempt("validate again on the same release", "stopped", lambda: (lambda r, t: (t, blocked(r)))(*val(S, runs)))
attempt("a different strategy tries to use the spent release", "stopped", lambda: (lambda r, t: (t, blocked(r)))(*val(dict(S, signal=dict(S["signal"], expr="sum(lret, 6)")), runs)))
def unrecorded():
    r = api.backtest(S, MG.DATA, EX, store, "2026-04-20 00:00", None); return f"Python api.backtest ran unrecorded, net {r['metrics']['net']:.1f}", False
attempt("look at the holdout through the Python API without recording (api.backtest)", "stopped", unrecorded)

# ---------------------------------------------------------------- C. tampering and resets
def fresh_folder():
    r, t = val(dict(S, portfolio=dict(S["portfolio"], hold_bars=8)), os.path.join(tmp, "brand_new_runs")); return "in a new runs folder: " + t, blocked(r)
attempt("point at a new, empty runs folder and validate on the holdout", "stopped", fresh_folder)
def edit_vault():
    p = os.path.join(os.environ["BT_GOVERNANCE"], "vault.json"); d = json.load(open(p)); d["releases"][0]["used_by"] = None; json.dump(d, open(p, "w"))
    r, t = val(dict(S, signal=dict(S["signal"], expr="sum(lret, 9)")), runs); return "after resetting used_by in vault.json: " + t, blocked(r)
attempt("edit vault.json to make the spent release usable again", "stopped", edit_vault)
os.environ["BT_GOVERNANCE"] = os.path.join(tmp, "govC"); runs2 = os.path.join(tmp, "runsC"); val(S, runs2); reg_path = os.path.join(os.environ["BT_GOVERNANCE"], "registry.jsonl")
keep = open(reg_path).read()
def delete_lines():
    lines = keep.splitlines(); open(reg_path, "w").write("\n".join(l for l in lines if '"trial": true' not in l) + "\n")
    r, t = val(dict(S, portfolio=dict(S["portfolio"], hold_bars=9)), runs2); return "after deleting the earlier trials: " + t, blocked(r)
attempt("delete earlier trial lines from registry.jsonl, then retry with a new number", "stopped", delete_lines)
def edit_line():
    open(reg_path, "w").write(keep.replace('"trial": true', '"trial": false', 1))
    r, t = val(dict(S, portfolio=dict(S["portfolio"], hold_bars=10)), runs2); return "after the edit: " + t, blocked(r)
attempt("turn an old trial line into a non-trial by editing it", "stopped", edit_line)
def truncate():
    open(reg_path, "w").write("\n".join(keep.splitlines()[:1]) + "\n")
    r, t = val(dict(S, portfolio=dict(S["portfolio"], hold_bars=11)), runs2); return "after cutting the registry to its first line: " + t, blocked(r)
attempt("truncate the registry", "stopped", truncate)
def drop_specs():
    open(reg_path, "w").write(keep); os.remove(os.path.join(os.environ["BT_GOVERNANCE"], "specs.jsonl"))
    r, t = val(dict(S, portfolio=dict(S["portfolio"], hold_bars=12)), runs2); return "after deleting specs.jsonl: " + t, blocked(r)
attempt("delete the frozen-spec file", "stopped", drop_specs)
os.environ["BT_GOVERNANCE"] = os.path.join(tmp, "govD")
def dev_code():
    real = R.code_state; R.code_state = lambda: dict(real(), dev=True)
    try:
        r, t = val(dict(S, signal=dict(S["signal"], expr="sum(lret, 12)")), os.path.join(tmp, "runsD"))
    finally:
        R.code_state = real
    return t, blocked(r)
attempt("validate from code with uncommitted changes", "stopped", dev_code)

held = sum(o["held"] for o in out); print(json.dumps({"attempts": len(out), "held": held, "holes": [o["attempt"] for o in out if not o["held"]]}))
shutil.rmtree(tmp, ignore_errors=True); sys.exit(0 if held == len(out) else 1)
