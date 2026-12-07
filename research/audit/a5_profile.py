"""Audit 5: the horizon profile / screen (pilot.loop.ic_profile) against the engine. The profile measures the
top-minus-bottom spread in LOG returns; a book earns SIMPLE returns. Shorting volatile coins looks better in log
returns (their mean log return carries the -sigma^2/2 drag) than it is. Same books measured both ways."""
import sys, json, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, "/home/sasha/algopipe/src")
from bt.data.store import Store
from bt.data import panel as P
from bt import api
from bt.features import Context
from bt.strategy import expr as E
from bt.strategy.build import universe_mask
from pilot.loop import load_config, ic_profile

cfg = load_config("/home/sasha/algopipe/pilots/council_wf_1.json")
store = Store(cfg["store"]); EX0 = cfg["execution"]
UNI = {"min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 60}
ds = cfg["data"]["bn1d_dev"]; pn = P.build(store, ds)
cx = Context(pn, universe_mask({"universe": UNI}, pn), ds["factor"])
rows = (pn.times >= pd.Timestamp("2021-01-01", tz="UTC").value) & (pn.times < pd.Timestamp("2026-06-01", tz="UTC").value)
c = pn["close"]; out = {}


def simple_profile(x, h, q=0.2, cost=10.4e-4):
    X = np.where(cx.universe & np.isfinite(x), x, np.nan)
    rk = pd.DataFrame(X).rank(axis=1, pct=True).to_numpy(); top, bot = rk >= 1 - q, rk <= q
    f = np.full_like(c, np.nan); f[:-h] = c[h:] / c[:-h] - 1
    ok = np.isfinite(rk) & np.isfinite(f)
    sp = np.nanmean(np.where(top & ok, f, np.nan), 1) - np.nanmean(np.where(bot & ok, f, np.nan), 1)
    good = rows & np.isfinite(sp)
    return round(float(np.nanmean(sp[good])) / 2 / h * 365 * 100, 1)


for expr in ("-logsig()", "-logadv_rel()", "-pvcorr()", "-res(bars=60)", "listing_age_days()"):
    x = np.asarray(E.evaluate(E.parse(expr, cx.bpd), cx), float)
    lp = ic_profile(x, c, cx.universe, rows, horizons=(1, 5), cost=10.4e-4, bars_per_year=365)
    n = int(np.nanmedian(cx.universe[rows].sum(1)) * 0.2)
    s = {"schema": "strategy/1", "name": "q", "bar": "1d", "universe": dict(UNI, venue="binance", kind="perp"), "signal": {"type": "expression", "expr": expr},
         "portfolio": {"type": "top_bottom", "n_long": n, "n_short": n, "gross": 1.0, "hold_bars": 1, "min_names": 2 * n}}
    m = api.backtest(s, ds, EX0, store, "2021-03-01 00:00", "2026-06-01 00:00", panel=pn)["metrics"]
    out[expr] = {"profile_log_gross_%yr_h1": lp[1][2], "profile_simple_gross_%yr_h1": simple_profile(x, 1), "engine_quintile_book_gross_%yr": round(m["gross"], 1),
                 "engine_net": round(m["net"], 1), "engine_t": round(m["tstat"], 2), "names_per_side": n}
    print(expr, out[expr], flush=True)
json.dump(out, open("/home/sasha/algopipe-research/audit_a5.json", "w"), indent=1)
