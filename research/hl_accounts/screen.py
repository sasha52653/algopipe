"""The screen of the account-level inputs alone, on each timeframe's development data, with one false-discovery control
per timeframe over this family's tests: the same book as pilot.screen (long the top fifth, short the bottom fifth by the
input, held h bars, costs and funding included). Also the coverage of the reconstruction: reconstructed long open interest
against the open interest Hyperliquid reports, by month.
Usage: screen.py CONFIG OUT.json [bar ...]"""
import json, sys, time
import numpy as np, pandas as pd
from pilot.loop import Pilot, load_config, dev_window
from pilot import screen as SC
from bt import execution as EX
from bt.strategy import expr as E
from bt.util import to_ns

GROUPS = ("smart", "dumb", "whale", "small", "maker", "new")
LEVELS = [f"net_{g}" for g in GROUPS] + ["basis_long", "basis_short", "heads", "size_tilt"]


def formulas(bar: str) -> list[str]:
    L = SC.LOOKBACKS[bar]; k = L[2]; w = 30 * (24 if bar == "1h" else 6 if bar == "4h" else 1)
    a = lambda f: f"ext(name='hl_acct', field='{f}')"
    out = [a(f) for f in LEVELS] + [f"ext(name='hl_conc', field='{f}')" for f in ("top10_long", "top10_short", "holders")]
    out += ["ext(name='hl_conc', field='top10_long') - ext(name='hl_conc', field='top10_short')",
            f"{a('net_smart')} - {a('net_dumb')}", f"{a('net_whale')} - {a('net_small')}", f"{a('basis_long')} + {a('basis_short')}"]
    out += [f"delta({a(f)}, {k})" for f in LEVELS] + [f"ts_rank({a(f)}, {w})" for f in LEVELS]
    out += [f"sum(ext(name='hl_aflow', field='flow_{g}'), {n})" for g in GROUPS for n in L]
    out += [f"sum(ext(name='hl_aflow', field='flow_smart'), {n}) - sum(ext(name='hl_aflow', field='flow_dumb'), {n})" for n in L]
    return out


def cohort_formulas(bar: str, names: list[str]) -> list[str]:
    """Each cohort's net position, its change, and its flow summed over a few spans; flows are 4-hour steps."""
    spans = (1, 6, 18, 42) if bar == "4h" else (1, 3, 7, 14)
    out = []
    for n in names:
        net = f"ext(name='hl_cnet', field='{n}')"
        out += [net, f"delta({net}, {spans[1]})"] + [f"sum(ext(name='hl_cflow', field='{n}'), {k})" for k in spans]
    return out


def main(cfg_path, out, bars=None):
    cfg = load_config(cfg_path); P = Pilot(cfg, None, log=lambda m: None); res = {}
    names = COHORTS
    FORMULAS = (lambda bar: cohort_formulas(bar, names)) if names else formulas
    for bar in bars or P.bars:
        t0 = time.time(); P.use(bar)
        cx = P.sess.context(P.dk, {"universe": {**SC.UNIVERSE, **((cfg.get("screen") or {}).get("universe") or {})}})
        mv = cx.panel; w = dev_window(P.tcfg)
        fee, slip = EX.cost_rates(P.ex, list(mv.instruments)); cost = float(np.median(fee + slip))
        sc = SC.run(cx, mv["close"], mv.times, w["from"], w["to"], bar, cost, 0.1, formulas=FORMULAS(bar), funding=mv["funding"] if "funding" in mv.fields else None)
        cov = {}
        if "ctx.oi" in mv.fields:
            seen = np.asarray(E.evaluate(E.parse("ext(name='hl_acct', field='oi_seen')", cx.bpd), cx), float)
            oi = mv["ctx.oi"]
            r = pd.DataFrame(np.where(cx.universe & (oi > 0), seen / oi, np.nan), index=pd.to_datetime(mv.times, utc=True))
            cov = {str(k)[:7]: round(float(v), 3) for k, v in r.median(axis=1).resample("MS").median().items() if np.isfinite(v)}
        res[bar] = {k: v for k, v in sc.items() if k != "all"} | {"coverage": cov, "seconds": round(time.time() - t0)}
        print(bar, sc["tests"], "tests", sc["discoveries"], "discoveries", len(sc["survivors"]), "pay after costs", "| coverage", cov, flush=True)
        res[bar]["all_best"] = sorted(({"formula": r["formula"], "h": r["h"], "t": r["t"], "net": r.get("net_abs")} for r in sc["all"]), key=lambda r: -abs(r["t"]))[:40]
        for s in sc["survivors"][:25]:
            print("  ", s["formula"][:110], s["direction"][:4], s["h"], s["net"], round(s["t"], 2), f"{s['years_held']}/{s['years']}", flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


COHORTS: list[str] = []

if __name__ == "__main__":
    a = sys.argv[1:]
    if "--cohorts" in a:
        i = a.index("--cohorts"); COHORTS = [c["name"] for c in json.load(open(a[i + 1]))["cohorts"]]; del a[i:i + 2]
    main(a[0], a[1], a[2:] or None)
