"""Check of walk-forward model refits in a validation run: refit every block again, outside bt's training code, from
rows cut by a rule written here, and compare with the predictions the run used.

  python3 scripts/verify_ml_refit.py <validation run dir> --store STORE --data name=spec.json ... [--leak-demo]

For every refit block [s, e): train LightGBM on rows with a known label, on every 3rd bar, with time <= s - (label
horizon + 1) bars, so the last training label ends before s; predict the block's rows; compare with the stored scores.
The feature and label rows come from bt (they were checked against the research rows, difference 0); the cut, the fit
and the comparison are this file's own. --leak-demo also fits the last block with rows up to its end, to show that the
comparison would notice training data from the future."""
import argparse, json, os, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from bt import train as TR                      # only rows() and columns(): feature and label rows

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--store", required=True); ap.add_argument("--data", action="append", required=True)
ap.add_argument("--leak-demo", action="store_true"); a = ap.parse_args()
from bt.data.store import Store
store = Store(a.store); datas = {k: json.load(open(v)) for k, v in (x.split("=") for x in a.data)}
man = json.load(open(os.path.join(a.run, "manifest.json"))); res = json.load(open(os.path.join(a.run, "result.json")))
s = man["inputs"]["strategy"]; ms = s["signal"]["model_spec"]; refit = man["inputs"]["scheme"]["refit"]
key = man["inputs"]["scheme"]["split"].get("data")
if not isinstance(key, str):                                # dev_confirm (pilot and council validations): the windows name their data
    sys.exit("verify_ml_refit.py checks single-data walk-forward validations (split.data); this one is "
             f"{man['inputs']['scheme']['split']['type']} with one data spec per window: not supported yet")
BAR = 4 * 3600 * 10**9; H = int(ms["label"]["bars"]); every = int(ms.get("subsample_every_bars") or 1); seeds = refit.get("seeds", ms.get("seeds"))
cols = TR.columns(ms["features"])
fac = lambda d: d.get("factor") or {"hyperliquid": "hl:perp:BTC", "binance": "binance:perp:BTCUSDT"}[d["venue"]]
parts = [TR.rows(store, datas[src["data"]], src["universe"], cols, ms["label"], src.get("rows_from"), src.get("rows_to"), fac(datas[src["data"]])) for src in ms["train"]]
X = np.concatenate([p["X"] for p in parts]); y = np.concatenate([p["y"] for p in parts]); t = np.concatenate([p["t"] for p in parts])
u = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}
test = TR.rows(store, datas[key], u, cols, None, refit["from"], None, fac(datas[key]))
hl = next((p for p, src in zip(parts, ms["train"]) if src["data"] == key), None)               # realized labels of the traded venue, for the demo
if hl is None and a.leak_demo:
    sys.exit("--leak-demo needs the traded data among the training sources")
hl = hl or parts[0]
label = pd.Series(hl["y"], index=pd.MultiIndex.from_arrays([hl["t"], hl["ins"]]))
sc = pd.read_parquet(os.path.join(a.store, "scores", res["refits"][key]["scores_id"] + ".parquet")).set_index(["time", "instrument"])["score"]
params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
              reg_lambda=10.0, verbose=-1, n_jobs=1); params.update(ms.get("params", {}))


def fit_predict(cut, lo, hi):
    tr = np.isfinite(y) & ((t // BAR) % every == 0) & (t <= cut)
    te = (test["t"] >= lo) & (test["t"] < hi)
    p = np.mean([lgb.LGBMRegressor(random_state=sd, **params).fit(X[tr], y[tr]).predict(test["X"][te]) for sd in seeds], axis=0)
    return pd.Series(p, index=pd.MultiIndex.from_arrays([test["t"][te], test["ins"][te]])), int(tr.sum()), int(t[tr].max())


out = []
blocks = res["refits"][key]["blocks"]
for b in blocks:
    lo, hi = b["block"]; cut = lo - (H + 1) * BAR
    mine, n_train, last_t = fit_predict(cut, lo, hi)
    theirs = sc.reindex(mine.index)
    row = {"block": str(pd.Timestamp(lo))[:10], "train_rows": [n_train, b["train_rows"]], "predictions": len(mine),
           "last_training_label_ends": str(pd.Timestamp(last_t + H * BAR)), "before_block_start": bool(last_t + H * BAR < lo),
           "max_abs_diff": float((mine - theirs).abs().max()), "missing_in_run": int(theirs.isna().sum())}
    row["ok"] = row["before_block_start"] and row["max_abs_diff"] == 0.0 and row["missing_in_run"] == 0 and n_train == b["train_rows"]
    out.append(row); print(json.dumps(row), flush=True)
summary = {"blocks": len(out), "all_ok": bool(out) and all(r["ok"] for r in out)}      # no refit blocks: nothing was verified
if a.leak_demo:
    lo, hi = blocks[-2]["block"] if len(blocks) > 1 else blocks[-1]["block"]
    honest, _, _ = fit_predict(lo - (H + 1) * BAR, lo, hi); leaky, _, _ = fit_predict(hi, lo, hi)
    yy = label.reindex(honest.index); ok = yy.notna()
    ic = lambda p: float(np.corrcoef(p[ok].rank(), yy[ok].rank())[0, 1])
    summary["leak_demo"] = {"block": str(pd.Timestamp(lo))[:10], "rows_with_realized_label": int(ok.sum()), "max_abs_diff_vs_run_if_trained_through_block_end": float((leaky - sc.reindex(leaky.index)).abs().max()),
                            "rank_correlation_with_realized_label": {"as_run": round(ic(honest), 4), "trained_with_future_rows": round(ic(leaky), 4)}}
print(json.dumps(summary)); sys.exit(0 if summary["all_ok"] else 1)
