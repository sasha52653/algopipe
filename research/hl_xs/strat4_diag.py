"""Diagnostics for the new-listing short basket (test 4), selected setting d1_30_btc_stop40: factor-adjusted alpha,
majors-hedged version, a 'short alt index / long BTC' baseline, quarterly P&L and per-coin contributions.  -> out/results_strat4_diag.json"""
import json
import numpy as np, pandas as pd
import neutral as N, strat4 as T

res = {}
for name, P, Fd, a0, a1, model, first_ts in T.windows():
    dv_min = 1e6 if name.startswith("hyper") else 5e6; r = {}
    for tag, hedge in (("selected_btc_hedge", "btc"), ("majors_hedge", "majors")):
        Wt, nmean, share = T.listing_book(P, first_ts, 1, 30, hedge, 0.40, dv_min)
        s = N.simulate(P, Wt, 1, a0, a1, Fd=Fd); st = N.stats(s, 6); o, nf, _ = T.run(P, Wt, 1, a0, a1, Fd)
        o.update(alpha_ann=st["alpha_ann"], alpha_t=st["alpha_t"], r2_factors=st["r2_factors"])
        sl = slice(a0 + 1, a1); ret = np.nan_to_num(P.ret.values); F = np.nan_to_num(Fd)
        contrib = (Wt[sl.start - 1:sl.stop - 1] * ret[sl]).sum(axis=0) - (Wt[sl.start - 1:sl.stop - 1] * F[sl]).sum(axis=0)
        yrs = (a1 - a0) / 2190; cs = pd.Series(contrib / yrs * 100, index=P.assets).sort_values()
        o["worst_coins_pct_yr"] = cs.head(5).round(1).to_dict(); o["best_coins_pct_yr"] = cs.tail(5).round(1).to_dict()
        fi = P.assets.index(P.factor); o["btc_leg_pct_yr"] = round(float(cs[P.factor]), 1)
        q = pd.Series(nf, index=P.idx[a0 + 1:a0 + 1 + len(nf)]); o["by_quarter_net_pct"] = (q.groupby(q.index.to_period("Q").astype(str)).sum() * 100).round(1).to_dict()
        r[tag] = o
    el = P.elig.values.astype(float); n = el.sum(axis=1)
    Wb = np.where(el > 0, -0.5 / np.maximum(n, 1)[:, None], 0.0); Wb[:, P.assets.index(P.factor)] += 0.5 * (n > 0)
    r["baseline_short_altindex_long_btc"], _, _ = T.run(P, Wb, 1, a0, a1, Fd)
    res[name] = r; print(name, json.dumps({k: {kk: v[kk] for kk in ("net", "sharpe", "maxdd", "alpha_ann", "alpha_t") if kk in v} for k, v in r.items()}), flush=True)
json.dump(res, open("out/results_strat4_diag.json", "w"), indent=1)
