"""Does the randomized check have teeth? Plant one bug at a time in a copy of the event engine and rerun the fuzz.
  python3 scripts/fuzz_mutations.py [--cases 300]"""
import argparse, importlib.util, io, json, os, sys, types, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt.engine.event as EV
import fuzz_engines as F

MUTATIONS = [
    ("lots expire one bar late", "take(Le > t)", "take(Le > t - 1)"),
    ("taker fee 1% too high in the bar totals", "pend_fee = cf; pend_slip = cs", "pend_fee = cf * 1.01; pend_slip = cs"),
    ("funding charged on the position before the bar's maker fills", "fu = -q * F[t] if F is not None", "fu = -Q[t] * F[t] if F is not None"),
    ("maker fill earns from the close instead of the limit price", "dm * (close[t] / np.where(fill, px, 1.0) - 1)", "dm * 0.0"),
    ("stop looks at the next bar's close", "probe = close[t, Li] if check == \"close\"", "probe = close[min(t + 1, T - 1), Li] if check == \"close\""),
    ("maker limit price set from the next bar's close", "posted = (close[t] * (1 - c_off * sigma[t]), close[t] * (1 + c_off * sigma[t])",
     "posted = (close[min(t + 1, T - 1)] * (1 - c_off * sigma[t]), close[min(t + 1, T - 1)] * (1 + c_off * sigma[t])"),
    ("vol-target scale of the bar the sub-book is filled, not decided", "row = row * scale[t]", "row = row * scale[min(t + delay, T - 1)]"),
    ("intrabar stop re-prices the whole lot, not the held share", "share = Lw[k] * q[i] / lotsum[i] if abs(lotsum[i]) > TINY else 0.0", "share = Lw[k]"),
    ("kill switch keeps the book flat one bar too long", "active = flat_from is None and killed_until <= t", "active = flat_from is None and killed_until < t"),
    ("maker fill test uses the next bar's low", "(dpost > 0) & (low[t] <= pb * (1 - eps))", "(dpost > 0) & (low[min(t + 1, T - 1)] <= pb * (1 - eps))"),
    ("kill switch ignores the latest bar", "peak - eq >= rules.kill_switch[\"drawdown\"]", "peak - (eq - G[t]) >= rules.kill_switch[\"drawdown\"]"),
    ("delay ignored", "queue[t + delay] = queue[t + delay] + row if t + delay in queue else row", "queue[t] = queue[t] + row if t in queue else row"),
    ("liquidation leaves the position open", "flat_from = t; force = True; extra = liq_bps * np.abs(q)\n                Li, Lw, Lo, Lp, Le, Ls, Lg = take(np.zeros(len(Li), bool))", "flat_from = t; force = True; extra = liq_bps * np.abs(q)"),
]
ap = argparse.ArgumentParser(); ap.add_argument("--cases", type=int, default=300); a = ap.parse_args()
src = open(EV.__file__).read(); out = []
for name, old, new in MUTATIONS:
    assert src.count(old) == 1, f"mutation target not found once: {name}"
    mod = types.ModuleType("bt.engine.event_mut"); mod.__package__ = "bt.engine"; mod.__file__ = EV.__file__; sys.modules[mod.__name__] = mod
    exec(compile(src.replace(old, new), EV.__file__, "exec"), mod.__dict__)
    F.simulate_event = mod.simulate_event
    buf = io.StringIO(); sys.argv = ["fuzz", "--cases", str(a.cases)]
    with contextlib.redirect_stdout(buf):
        F.main()
    r = json.loads(buf.getvalue().strip().splitlines()[-1])
    out.append({"planted_bug": name, "caught": r["failures"] > 0, "failing_cases": r["failures"], "by_check": r["by_check"]})
    print(json.dumps(out[-1]), flush=True)
F.simulate_event = EV.simulate_event
print(json.dumps({"planted": len(out), "caught": sum(o["caught"] for o in out)}))
sys.exit(0 if all(o["caught"] for o in out) else 1)
