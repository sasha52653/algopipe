"""Robustness checks on the 24h residual-target model (single seed, same walk-forward)."""
import json, os, numpy as np
import study as S

S.SEEDS = (0,)
HERE = os.path.dirname(os.path.abspath(__file__))
P = S.Panel("native", "4h"); b = P.bpd; H = 6
t1 = len(P.idx) - S.HOLDOUT_DAYS * b; te = t1 - H
F = P.features(); tg, resx, raw = P.targets(H)
ti, ai, X, names, cols = S.stack(P, F, tg)
pred, t0 = S.walk_forward(P, ti, X, cols["res"], "reg", H, te)
Sg = S.to_wide(P, ti, ai, pred)
np.save(f"{HERE}/out/pred_res_H6_seed0.npy", Sg)
out = {}
ann = np.sqrt(b * 365)


def sr(x):
    return round(float(x.mean() / x.std() * ann), 2)


for mode, hedge, name in (("top5", False, "A"), ("top5", True, "B"), ("quint", True, "C")):
    Wt = S.weights(P, Sg, mode)
    base = S.simulate(P, Wt, H, hedge, t0, te)
    g, c = base["gross"], base["cost"]
    r = {"gross_sr": sr(g), "net_sr": sr(g - c)}
    # 1) execution delay: trade one bar (4h) after the signal bar
    Wl = np.vstack([np.zeros((1, Wt.shape[1])), Wt[:-1]])
    d = S.simulate(P, Wl, H, hedge, t0, te)
    r["gross_sr_delay_4h"] = sr(d["gross"]); r["net_sr_delay_4h"] = sr(d["gross"] - d["cost"])
    # 2) sub-periods
    h = len(g) // 2
    r["gross_sr_first_half"], r["gross_sr_second_half"] = sr(g[:h]), sr(g[h:])
    r["net_sr_first_half"], r["net_sr_second_half"] = sr((g - c)[:h]), sr((g - c)[h:])
    # 3) cost sensitivity (per side on alts)
    turn = base["turn"]
    for bps in (1.5, 4.5, 7.5, 12.0):
        n = g - turn * bps * 1e-4
        r[f"net_sr_cost_{bps}bps"] = sr(n); r[f"net_ann_pct_cost_{bps}bps"] = round(float(n.mean() * b * 365 * 100), 1)
    # 4) long leg vs short leg, each measured against the equal-weight alt index
    cs = np.cumsum(np.vstack([np.zeros((1, Wt.shape[1])), Wt]), axis=0)
    T = len(Wt); lo = np.maximum(np.arange(T) + 1 - H, 0)
    W = (cs[np.arange(T) + 1] - cs[lo]) / H
    ret = np.nan_to_num(P.ret.values); alt = P.altret.values
    long_ex = (np.clip(W[:-1], 0, None) * (ret[1:] - alt[1:, None])).sum(axis=1)[t0 + H - 1:te - 1]
    short_ex = (np.clip(W[:-1], None, 0) * (ret[1:] - alt[1:, None])).sum(axis=1)[t0 + H - 1:te - 1]
    r["long_leg_excess_ann_pct"] = round(float(long_ex.mean() * b * 365 * 100), 1)
    r["short_leg_excess_ann_pct"] = round(float(short_ex.mean() * b * 365 * 100), 1)
    # 5) concentration: share of gross P&L from the 5 best days, worst single day
    daily = g[: len(g) // b * b].reshape(-1, b).sum(axis=1)
    r["worst_day_pct"] = round(float(daily.min() * 100), 1); r["best_day_pct"] = round(float(daily.max() * 100), 1)
    r["gross_ann_pct_ex_5_best_days"] = round(float((daily.sum() - np.sort(daily)[-5:].sum()) / len(daily) * 365 * 100), 1)
    r["gross_ann_pct"] = round(float(daily.mean() * 365 * 100), 1)
    # names most often on the short side
    held = W[t0:te]
    sh = (-np.clip(held, None, 0)).sum(axis=0); lg = np.clip(held, 0, None).sum(axis=0)
    r["top_short_names"] = [(P.assets[i], round(float(sh[i] / sh.sum() * 100), 1)) for i in np.argsort(-sh)[:10]]
    r["top_long_names"] = [(P.assets[i], round(float(lg[i] / lg.sum() * 100), 1)) for i in np.argsort(-lg)[:10]]
    out[name] = r
    print(name, json.dumps(r), flush=True)

# feature importance of the last fit window (gain), to see what drives the signal
import lightgbm as lgb
tr = (ti <= te - H - 1) & np.isfinite(cols["res"])
m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
                      subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, random_state=0).fit(X[tr], cols["res"][tr])
imp = m.booster_.feature_importance(importance_type="gain"); imp = imp / imp.sum()
out["importance"] = [(names[i], round(float(imp[i]) * 100, 1)) for i in np.argsort(-imp)[:12]]
print("importance", out["importance"])
json.dump(out, open(f"{HERE}/out/checks_res_H6.json", "w"), indent=1)
