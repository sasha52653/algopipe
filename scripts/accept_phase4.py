"""Phase 4 acceptance: validation from one strategy file and one scheme.
  python3 scripts/accept_phase4.py [listing|refit] -> research/phase4_acceptance.json (both parts by default)

  listing  the listing-short study (specs/strategies/listing_short_base.json + specs/validation/listing_study.json):
           same selected setting as strat4 test 4 (d1_30_btc_stop40), 76.8 on development, 58.2 and 123.4 %/yr on confirmation
  refit    training rows equal the research rows (Binance 2020-26 in four chunks, HL), and walk-forward refits of model C
           through bt validate give the research predictions (out/predL_C_pooled.npz) and the top-5 book's 98.6 %/yr
Runs go to a fresh runs directory (BT_RUNS, default a temporary one) so governance starts clean."""
import json, os, sys, tempfile, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); R = os.environ.get("RESEARCH_DIR", "/home/claude/hl")
from bt.data.store import Store
from bt.data import scores as SC
from bt import train as TR
from bt.validation import validate

store = Store(os.environ.get("BT_STORE", "/home/claude/btstore"))
RUNS = os.environ.get("BT_RUNS") or tempfile.mkdtemp(prefix="bt_runs_")
spec = lambda p: os.path.join(ROOT, "specs", p)
parts = sys.argv[1:] or ["listing", "refit"]
dst = os.path.join(ROOT, "research", "phase4_acceptance.json")
out = json.load(open(dst)) if os.path.exists(dst) and sys.argv[1:] else {}
checks = out.get("checks", {})
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

if "listing" in parts:
    t0 = time.time()
    res = validate(spec("strategies/listing_short_base.json"),
                   {"binance_dev": spec("data/binance_dev_research.json"), "binance_confirm": spec("data/binance_confirm_research.json"), "hl": spec("data/hl_4h_research.json")},
                   spec("exec/research.json"), spec("validation/listing_study.json"), store, runs=RUNS, log=log)
    want = {"universe.min_age_days": 1, "universe.max_age_days": 30, "portfolio.hedge.instrument": "factor", "portfolio.exclude_after_rise": {"pct": 0.4, "bars": 18}}
    net = {w["name"]: round(w["metrics"]["net"], 1) for w in res["windows"]}
    out["listing"] = {"selected": res["selected"], "net": net, "verdict": res["verdict"], "reasons": res["reasons"], "deflated_sharpe": res["deflated_sharpe"],
                      "trials": res["trials"], "robustness_delay1_net": [round(r["metrics"]["net"], 1) for r in res["robustness"]["delay_bars=1"]],
                      "seconds": round(time.time() - t0, 1)}
    checks["listing_selected"] = res["selected"] == want
    checks["listing_numbers"] = net == {"dev": 76.8, "binance_2024_2026": 58.2, "hyperliquid_2025_2026": 123.4}
    log(json.dumps(out["listing"]))

if "refit" in parts:
    t0 = time.time()
    s = json.load(open(spec("strategies/hl_top5_walkforward_modelC.json"))); ms = s["signal"]["model_spec"]
    datas = {"bn_2020": spec("data/binance_rows_2020.json"), "bn_2021": spec("data/binance_rows_2021.json"), "bn_2024": spec("data/binance_rows_2024.json"),
             "bn_2025": spec("data/binance_rows_2025.json"), "hl": spec("data/hl_4h_flow_research.json")}
    cols = TR.columns(ms["features"]); rows = []
    for src in ms["train"]:
        ds = json.load(open(datas[src["data"]]))
        rows.append(TR.rows(store, ds, src["universe"], cols, ms["label"], src.get("rows_from"), src.get("rows_to"), ds["factor"]))
    rb = {k: np.concatenate([r[k] for r in rows[:4]]) for k in ("X", "y", "t", "ins")}; rh = rows[4]
    zb = np.load(f"{R}/data/bhist/rows_binance.npz"); zh = np.load(f"{R}/data/bhist/rows_hl.npz")
    flow_last = pd.Timestamp("2026-11-25 00:00", tz="UTC").value             # the research Binance flow files end here

    def d(a, b):
        fa, fb = np.isfinite(a), np.isfinite(b)
        return float(np.nanmax(np.abs(np.where(fa & fb, a - b, 0)))), int((fa != fb).sum())
    kb = np.array_equal(rb["t"], zb["t"]) and np.array_equal(rb["ins"], np.char.add("binance:perp:", zb["sym"].astype(str)))
    kh = np.array_equal(rh["t"], zh["t"]) and np.array_equal(rh["ins"], np.char.add("hl:perp:", zh["sym"].astype(str)))
    keep = rh["t"] <= flow_last
    out["rows"] = {"binance": {"rows": len(rb["t"]), "keys_equal": bool(kb), "X": d(rb["X"], zb["X"]) if kb else None, "y": d(rb["y"], zb["y"]) if kb else None},
                   "hyperliquid": {"rows": len(rh["t"]), "keys_equal": bool(kh), "X_through_flow_end": d(rh["X"][keep], zh["X"][keep]) if kh else None, "y": d(rh["y"], zh["y"]) if kh else None}}
    checks["training_rows"] = bool(kb and kh and out["rows"]["binance"]["X"] == (0.0, 0) and out["rows"]["binance"]["y"] == (0.0, 0)
                                   and out["rows"]["hyperliquid"]["X_through_flow_end"] == (0.0, 0) and out["rows"]["hyperliquid"]["y"] == (0.0, 0))
    log(json.dumps(out["rows"]))
    res = validate(s, datas, spec("exec/research.json"), spec("validation/hl_walkforward.json"), store, runs=RUNS, log=log)
    sc = SC.get(store, res["refits"]["hl"]["scores_id"])
    z = np.load(f"{R}/out/predL_C_pooled.npz", allow_pickle=False)
    ref = pd.DataFrame({"time": z["t"], "instrument": np.char.add("hl:perp:", z["sym"].astype(str)), "ref": z["pred"]})
    m = ref.merge(sc[["time", "instrument", "score"]], on=["time", "instrument"], how="outer")
    early = m["time"] <= flow_last
    both = m["ref"].notna() & m["score"].notna()
    diff = np.abs(m["ref"] - m["score"])
    w = res["windows"][0]["metrics"]
    out["refit"] = {"blocks": len(res["refits"]["hl"]["blocks"]), "predictions": int(both.sum()), "research_predictions": int(ref["ref"].notna().sum()),
                    "only_one_side": int((m["ref"].notna() != m["score"].notna()).sum()),
                    "max_abs_diff_through_flow_end": float(diff[both & early].max()), "max_abs_diff_last_3_bars": float(diff[both & ~early].max()) if (both & ~early).any() else None,
                    "top5_net": round(w["net"], 1), "top5_sharpe": round(w["sharpe"], 2), "verdict": res["verdict"], "reasons": res["reasons"],
                    "deflated_sharpe": res["deflated_sharpe"], "robust_delay1_net": round(res["robustness"]["delay_bars=1"][0]["metrics"]["net"], 1),
                    "seconds": round(time.time() - t0, 1)}
    checks["refit_predictions"] = out["refit"]["only_one_side"] == 0 and out["refit"]["max_abs_diff_through_flow_end"] <= 1e-9
    checks["refit_top5"] = out["refit"]["top5_net"] == 98.6
    log(json.dumps(out["refit"]))

out["checks"] = checks; out["passed"] = bool(checks) and all(checks.values()); out["summary"] = f"{sum(checks.values())}/{len(checks)}"
json.dump(out, open(dst, "w"), indent=1, default=str)
print(json.dumps({"checks": checks, "passed": out["passed"], "summary": out["summary"]}, indent=1)); sys.exit(0 if out["passed"] else 1)
