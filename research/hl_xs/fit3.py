"""Walk-forward with an added feature family (same target, model, settings and refit schedule as the baseline).
Usage: python3 fit3.py {flow|oi|both|reseed}  -> out/pred3_{family}_H18.npy"""
import sys, json, numpy as np
import study as S, neutral as N, feats2 as FX

fam = sys.argv[1]; H = 18
P = N.extend(S.Panel("native", "4h"))
F = P.features()
info = {}
if fam in ("flow", "both"):
    G, info["flow"] = FX.flow(P); F.update(G)
if fam in ("oi", "both"):
    G, info["oi"] = FX.oi(P); F.update(G)
if fam == "reseed":
    S.SEEDS = (3, 4, 5)                                   # control: unchanged features, different seeds
if fam == "flowshuf":                                     # control: flow features permuted across names within each bar
    G, info["flow"] = FX.flow(P)
    rng = np.random.default_rng(5)
    el = P.elig.values
    perm = [rng.permutation(np.nonzero(el[t])[0]) for t in range(len(P.idx))]
    for k, v in G.items():
        a = v.values.copy(); s = a.copy()
        for t in range(len(a)):
            ids = np.nonzero(el[t])[0]
            if len(ids): s[t, ids] = a[t, perm[t]]
        G[k] = type(v)(s, index=v.index, columns=v.columns)
    F.update(G)
tn, _ = N.targets2(P, H)
ti, ai, X, names, cols = S.stack(P, F, {"resn": tn})
print(fam, "features", len(names), info, flush=True)
pred, t0 = S.walk_forward(P, ti, X, cols["resn"], "reg", H, len(P.idx))
np.save(f"{N.HERE}/out/pred3_{fam}_H18.npy", S.to_wide(P, ti, ai, pred))
if fam != "reseed":
    import lightgbm as lgb
    t1 = len(P.idx) - S.HOLDOUT_DAYS * P.bpd
    tr = (ti <= t1 - 2 * H) & np.isfinite(cols["resn"])
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500, subsample=0.7,
                            subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, random_state=0).fit(X[tr], cols["resn"][tr])
    imp = mdl.booster_.feature_importance(importance_type="gain"); imp = imp / imp.sum()
    base = set(P.features().keys())
    new_share = float(sum(imp[i] for i, n in enumerate(names) if n not in base))
    info["importance_top"] = [(names[i], round(float(imp[i]) * 100, 1)) for i in np.argsort(-imp)[:12]]
    info["new_family_gain_share_pct"] = round(new_share * 100, 1)
json.dump(info, open(f"{N.HERE}/out/fit3_{fam}_info.json", "w"), indent=1)
print(fam, "done", json.dumps(info), flush=True)
