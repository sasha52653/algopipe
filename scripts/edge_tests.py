"""Tests with a known answer, run through the whole pipeline.

  python3 scripts/edge_tests.py noise   --store S --runs R [--n 200]   random scores: no edge. Gross must average zero,
                                                                        net must equal the costs, validation must not pass them
  python3 scripts/edge_tests.py planted --store S --runs R --data specs/verify/hl_majors_4h.json
                                                                        scores = a x future return + noise: the result must
                                                                        grow with a; run ids are printed for the outside check
R must be a folder of its own (e.g. ~/algopipe-tests), never the research governance folder.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from bt.data.store import Store
from bt.data import panel as P, scores as SC
from bt import api, registry as R
from bt.validation import validate, Session

ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["noise", "planted"]); ap.add_argument("--store", required=True); ap.add_argument("--runs", required=True)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--data", default=None)
ap.add_argument("--planned", action="store_true", help="noise: tell every validation the size of the batch (as bt validate does for a directory)")
ap.add_argument("--free", action="store_true", help="noise: no fees and no funding, so chance alone decides and the trial-count correction is what must stop them")
a = ap.parse_args()
# test runs belong in their own governance folder: their trials (a planted edge has a Sharpe of 30) must not sit in the
# research registry, and a folder holding a reserved holdout is a research folder
os.environ["BT_GOVERNANCE"] = os.path.abspath(a.runs)
from bt.validation import governance as GV
if GV.Vault(a.runs).list()["reserved"]:
    sys.exit(f"{a.runs} holds a reserved holdout, so it is a research folder: run the edge tests in a folder of their own (e.g. ~/algopipe-tests)")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); spec = lambda p: json.load(open(os.path.join(ROOT, "specs", p)))
store = Store(a.store); ex = spec("exec/research.json")
if a.free:
    ex = {"schema": "execution/1", "name": "free", "fill": {"type": "taker_flat", "slippage_bps": 0.0}, "fees": {"default": {"taker_bps": 0.0}}, "funding": {"enabled": False}}
camp = "noise-free" if a.free else "noise"

if a.what == "noise":
    ds = spec("data/hl_4h_research.json"); pn = P.build(store, ds)
    uni = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 7, "exclude": ["hl:perp:BTC"]}
    t0 = int(np.searchsorted(pn.times, pd.Timestamp("2025-03-01", tz="UTC").value)); ti, ii = np.nonzero(np.isfinite(pn["close"][t0:])); ti += t0
    tt = pn.times[ti]; ins = np.array(pn.instruments, dtype=object)[ii]
    scheme = {"schema": "validation/1", "name": "noise test", "split": {"type": "holdout", "data": "hl", "from": "2025-03-15 04:00", "test_from": "2026-03-01 00:00"},
              "pass": "all(test, net > 0 and sharpe >= 1) and dsr >= 0.9"}
    sess = Session(store, {"hl": ds}, lambda m: None); rows = []; t_start = time.time()
    for k in range(a.n):
        sid = SC.put(store, pd.DataFrame({"time": tt, "instrument": ins, "score": np.random.default_rng((50_000 if a.free else 10_000) + k).normal(size=len(tt))}))
        s = {"schema": "strategy/1", "name": f"noise {k}", "bar": "4h", "universe": uni, "signal": {"type": "external", "scores_id": sid},
             "portfolio": {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": 18, "min_names": 15}}
        r = validate(s, {"hl": ds}, ex, scheme, store, runs=a.runs, log=lambda m: None, campaign=camp, session=sess, planned_trials=a.n if a.planned else None)
        w = {x["name"]: x["metrics"] for x in r["windows"]}
        rows.append({"k": k, "verdict": r["verdict"], "run_id": r["run_id"], "dsr": r["deflated_sharpe"]["dsr"], **{f"{n}_{m}": w[n][m] for n in w for m in ("net", "gross", "cost", "funding", "sharpe")}})
    d = pd.DataFrame(rows)
    from bt.cli import campaign_summary
    now = pd.DataFrame(campaign_summary(R.Registry(a.runs), camp)["validations"]).set_index("run_id")["dsr_now"]
    d["dsr_now"] = d["run_id"].map(now)
    both = pd.concat([d["train_gross"], d["test_gross"]])
    out = {"strategies": a.n, "seconds": round(time.time() - t_start, 1),
           "gross_pct_yr": {"train_mean": round(d["train_gross"].mean(), 2), "test_mean": round(d["test_gross"].mean(), 2), "sd_across_strategies": round(d["test_gross"].std(), 1),
                            "t_stat_of_mean_all_windows": round(float(both.mean() / (both.std() / np.sqrt(len(both)))), 2)},
           "net_pct_yr_mean": round(d["test_net"].mean(), 2), "cost_plus_funding_pct_yr_mean": round((d["test_cost"] + d["test_funding"]).mean(), 2),
           "sharpe_test": {"mean": round(d["test_sharpe"].mean(), 2), "sd": round(d["test_sharpe"].std(), 2), "max": round(d["test_sharpe"].max(), 2),
                           "sd_expected_from_window_length": round(float(1 / np.sqrt((pn.times[-1] - pd.Timestamp("2026-03-01", tz="UTC").value) / (365 * 86400e9))), 2)},
           "would_pass_on_return_and_sharpe_alone": int(((d["test_net"] > 0) & (d["test_sharpe"] >= 1)).sum()),
           "passed_validation": int((d["verdict"] == "pass").sum()), "dsr_at_final_trial_count_above_0.9": int((d["dsr_now"] >= 0.9).sum()),
           "verdicts": d["verdict"].value_counts().to_dict()}
    print(json.dumps(out))

if a.what == "planted":
    ds = json.load(open(a.data)); pn = P.build(store, ds); c = pd.DataFrame(pn["close"]); H = 6
    fwd = np.log(c.shift(-H) / c)                                # the future 6-bar return: deliberate lookahead, the planted edge
    z = fwd.sub(fwd.mean(axis=1), axis=0).div(fwd.std(axis=1), axis=0).to_numpy()
    noise = np.random.default_rng(7).normal(size=z.shape); ti, ii = np.nonzero(np.isfinite(z))
    out = []
    for alpha in (0.0, 0.05, 0.15, 0.5, 2.0):
        sc = alpha * z + noise
        sid = SC.put(store, pd.DataFrame({"time": pn.times[ti], "instrument": np.array(pn.instruments, dtype=object)[ii], "score": sc[ti, ii]}))
        s = {"schema": "strategy/1", "name": f"planted edge a={alpha}", "bar": "4h", "universe": {"venue": ds["venue"], "kind": "perp", "include": list(pn.instruments)},
             "signal": {"type": "external", "scores_id": sid}, "portfolio": {"type": "top_bottom", "n_long": 3, "n_short": 3, "gross": 1.0, "weight": "equal", "hold_bars": H, "min_names": 10}}
        r = api.run(s, ds, ex, store, "2025-01-01 00:00", None, runs=a.runs); m = r["metrics"]
        ic = float(pd.DataFrame(sc).corrwith(pd.DataFrame(z), axis=1).mean())
        out.append({"alpha": alpha, "correlation_with_future_return": round(ic, 3), "run_id": r["run_id"], "net": round(m["net"], 1), "gross": round(m["gross"], 1), "sharpe": round(m["sharpe"], 2)})
        print(json.dumps(out[-1]), flush=True)
    g = [o["gross"] for o in out]
    print(json.dumps({"gross_rises_with_alpha": all(x < y for x, y in zip(g, g[1:])), "runs": {str(o["alpha"]): o["run_id"] for o in out}}))
