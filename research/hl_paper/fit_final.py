"""Fit the frozen model C used by the paper test: pooled Binance + HL rows, all labels known as of the last bar, 3 seeds."""
import json, sys, numpy as np, lightgbm as lgb
sys.path.insert(0, "/home/claude/hl")
import blong as L, bpanel as B
rb, rh = L.load(f"{B.BH}/rows_binance.npz"), L.load(f"{B.BH}/rows_hl.npz")
X = np.concatenate([rb["X"], rh["X"]]); y = np.concatenate([rb["y"], rh["y"]]); t = np.concatenate([rb["t"], rh["t"]])
t_end = int(rh["t"].max()); tr = L.subsample(t) & np.isfinite(y) & (t <= t_end - L.PURGE)
params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500, subsample=0.7, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=2)
for s in (0, 1, 2):
    m = lgb.LGBMRegressor(random_state=s, **params).fit(X[tr], y[tr]); m.booster_.save_model(f"/home/claude/hlpaper/model/modelC_seed{s}.txt")
json.dump({"features": list(rb["names"]), "train_rows": int(tr.sum()), "labels_known_until_ns": t_end - L.PURGE, "params": params},
          open("/home/claude/hlpaper/model/modelC_meta.json", "w"), indent=1)
print("fitted", int(tr.sum()))
