"""combine_protocol.json, part B: model C's decisions (weights before the volatility target) of the stored walk-forward run, kept for the filter test.
The run is check_spec.py's; the backtester's decision step is wrapped to keep what it returns. Usage (in ~/algopipe-like checkout): modelc_w.py OUT_DIR"""
import os, sys, tempfile, time
import numpy as np, pandas as pd
from bt.data.store import Store; from bt.validation import validate; from bt import strategy as ST
OUT = os.path.expanduser(sys.argv[1]); os.makedirs(OUT, exist_ok=True); orig = ST.decisions; best = {"n": -1}
def keep(s, cx, store, pn, *a, **k):
    r = orig(s, cx, store, pn, *a, **k); W = np.asarray(r[0] if isinstance(r, tuple) else r); n = int(np.count_nonzero(np.nan_to_num(W)))
    if n > best["n"]: best.update(n=n, W=W.copy(), times=np.asarray(pn.times).copy(), ins=list(pn.instruments), main=list(pn.main_view().instruments), close=np.asarray(pn.fields["close"]).copy())
    print(time.strftime("%H:%M:%S"), "decisions", W.shape, "nonzero", n, "signal given" if k.get("signal") is not None else "", flush=True); return r
ST.decisions = keep; spec = lambda p: os.path.join("specs", p)
res = validate(spec("strategies/hl_top5_combined_modelC.json"), {"hl": spec("data/hl_4h_modelc_round4.json"), "bn": spec("data/binance_4h_modelc_round4.json")}, spec("exec/hl_measured.json"), spec("validation/hl_modelc_round4.json"), Store(os.path.expanduser("~/algopipe-research/btstore")), runs=tempfile.mkdtemp(prefix="bt_runs_"), log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True), campaign="check-spec")
m = res["windows"][0]["metrics"]; print("run:", {k: round(float(m[k]), 2) for k in ("net", "tstat", "maxdd") if k in m}, "| stored run: 65.0, 3.69, 19.9"); W = best["W"]; cols = best["main"] if W.shape[1] == len(best["main"]) else best["ins"]; ix = pd.to_datetime(best["times"], unit="ns"); pd.DataFrame(W, index=ix, columns=cols).to_parquet(f"{OUT}/weights.parquet"); pd.DataFrame(best["close"], index=ix, columns=best["ins"]).to_parquet(f"{OUT}/close.parquet"); print("weights", W.shape, "columns", len(cols), "nonzero", best["n"]); print("WEIGHTS DONE")
