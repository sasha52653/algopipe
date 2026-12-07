"""Audit 2: lookahead on real data. Every feature and formula, the universe mask and the time-series operators,
computed on the full panel and on the panel cut off at several bars: row t must be identical (a value that changes
when later rows are loaded used the future). Also a poison test: every value after t replaced by a huge number."""
import sys, json, time
import warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore", RuntimeWarning)
sys.path.insert(0, "/home/sasha/algopipe/src")
from bt.data.store import Store
from bt.data import panel as P
from bt.features import Context
from bt.strategy import expr as E
from bt.strategy.build import universe_mask
from pilot.loop import load_config
from pilot import screen as SC

cfg = load_config("/home/sasha/algopipe/pilots/council_wf_1.json")
store = Store(cfg["store"])
UNI = {"universe": {"min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 30}}
EXTRA = ["sigma()", "vol_bucket(n=5)", "beta_factor(days=30)", "beta_btc2(days=30)", "beta_alt2(days=30)", "disp()", "mkt_volr()", "alt(bars=6)",
         "mkt(bars=6)", "funding_sum(bars=6)", "xr(name='mom', bars=6)", "rank(mom(bars=6))", "zscore(res(bars=6))", "demean(mom(bars=3))",
         "ts_rank(mom(bars=6), 30)", "ema(lret(), 10)", "delta(logsig(), 6)", "corr(lret(), alt_ret(), 30)", "top(mom(bars=6), 5)",
         "winsor(res(bars=6), 0.05)", "demean_within(mom(bars=6), vol_bucket(n=5))", "dollar_volume()", "lret()", "ret()", "alt_ret()", "factor_ret()",
         "resid_lret2()", "range()", "listing_age_days()", "logadv()", "fund_gap(bars=18, join='bn')", "px_gap(join='bn')"]


def run(dk, frm, to, bar, cuts=6):
    ds = dict(cfg["data"][dk], **{"from": frm, "to": to})
    t0 = time.time(); pn = P.build(store, ds).main_view()
    T = len(pn.times); rng = np.random.default_rng(0)
    cut_at = sorted(set(rng.integers(int(T * 0.4), T - 2, cuts).tolist()))
    forms = list(dict.fromkeys(SC.candidates(bar) + EXTRA))
    full_u = universe_mask(UNI, pn); full = Context(pn, full_u, ds["factor"])
    vals, bad, skipped = {}, {}, {}
    for f in forms:
        try:
            vals[f] = np.asarray(E.evaluate(E.parse(f, full.bpd), full), float)
        except Exception as e:                                  # noqa: BLE001
            skipped[f] = str(e)[:80]
    for t in cut_at:
        tr = pn.truncated(t); u = universe_mask(UNI, tr)
        if not (u[t] == full_u[t]).all():
            bad.setdefault("universe", []).append(int(t))
        cx = Context(tr, u, ds["factor"])
        for f, v in vals.items():
            w = np.asarray(E.evaluate(E.parse(f, cx.bpd), cx), float)
            a, b = v[t] if v.ndim > 1 else v[t:t + 1], w[t] if w.ndim > 1 else w[t:t + 1]
            same = (a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9 * np.maximum(1, np.abs(a)))
            if not same.all():
                bad.setdefault(f, []).append(int(t))
    # poison: prices and volumes after t made absurd
    t = cut_at[len(cut_at) // 2]
    pf = {k: v.copy() for k, v in pn.fields.items()}
    for k in pf:                                                # every field: bars, flows, funding, joins, asset contexts
        if k != "live":
            pf[k][t + 1:] = pf[k][t + 1:] * 1e6 + 7.0
    pz = P.Panel(pn.times, pn.instruments, pn.bar, pf, pn.snapshot_id, pn.spec_hash, dict(pn.meta))
    cz = Context(pz, universe_mask(UNI, pz), ds["factor"])
    for f, v in vals.items():
        w = np.asarray(E.evaluate(E.parse(f, cz.bpd), cz), float)
        a, b = (v[t], w[t]) if v.ndim > 1 else (v[t:t + 1], w[t:t + 1])
        same = (a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9 * np.maximum(1, np.abs(a)))
        if not same.all():
            bad.setdefault(f + " [poison]", []).append(int(t))
    r = {"panel": dk, "bars": T, "instruments": len(pn.instruments), "formulas": len(vals), "cuts": cut_at, "lookahead": bad, "skipped": skipped,
         "seconds": round(time.time() - t0)}
    print(json.dumps(r), flush=True)
    return r


if len(sys.argv) > 1:                                           # only these formulas (a re-check)
    EXTRA = sys.argv[1].split(";"); SC.candidates = lambda bar: []
out = [run("hl_dev", "2025-03-01 00:00", "2026-06-01 00:00", "4h"), run("bn1d_dev", "2023-01-01 00:00", "2026-06-01 00:00", "1d")]
json.dump(out, open("/home/sasha/algopipe-research/audit_a2.json", "w"), indent=1)
