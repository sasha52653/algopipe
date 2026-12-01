"""Phase 2 acceptance: the engine must reproduce the research top-5 and neutral books from the stored predictions.
Needs the research workspace (RESEARCH_DIR, default /home/claude/hl) and the store with snapshot 'research-2026-11-30'.
  python3 scripts/accept_phase2.py  -> prints one JSON object (also written to research/phase2_acceptance.json); exit 0 if all checks hold.

Two settings per window:
  compat      research conventions: float32 Binance panels, funding stamped a few ms after the hour counts in the next bar
  production  the module's defaults: float64 panels, settlement times rounded to the minute
The checks require compat to equal research per bar; production differences are reported, not checked."""
import gc, json, os, sys, time
import numpy as np, pandas as pd

R = os.environ.get("RESEARCH_DIR", "/home/claude/hl"); sys.path.insert(0, R); os.chdir(R)
import study as S, neutral as N, bpanel as B, blong as L, improve as I, strat4 as T4     # research code (read-only reference)
from bt.data.store import Store
from bt.data import scores as SC
from bt import api
from bt.util import to_ns

store = Store(os.environ.get("BT_STORE", "/home/claude/btstore")); SNAP = "research-2026-11-30"
EXEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "specs", "exec", "research.json")))
REF = json.load(open("out/results_strat4_t12.json"))
iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%d %H:%M")


def scores_id(npz, venue_prefix):
    z = np.load(npz, allow_pickle=False)
    df = pd.DataFrame({"time": z["t"].astype("int64"), "instrument": [venue_prefix + s for s in z["sym"]], "score": z["pred"]})
    return SC.put(store, df)


def strat(name, sid, universe, book):
    pf = {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": 18, "min_names": 15} if book == "top5" else \
         {"type": "bucket_neutral", "share_per_side": 0.2, "weight": "inverse_vol", "neutral_to": ["dollar", "btc", "alt"], "gross": 1.0, "hold_bars": 18,
          "buckets": {"feature": "vol_bucket", "params": {"n": 5}}}
    return {"schema": "strategy/1", "name": f"{name}_{book}", "universe": universe, "bar": "4h",
            "signal": {"type": "external", "scores_id": sid, "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]}, "portfolio": pf}


def research_daily(nf, b=6):
    return nf[: len(nf) // b * b].reshape(-1, b).sum(1)


def compare(res, ref_out, ref_nf):
    led = res["ledger"]; mb = led.bars[led.bars["phase"] == "measure"]; nf = mb["net"].to_numpy()
    m = res["metrics"]; n = min(len(nf), len(ref_nf))
    mine = {"net": round(m["net"], 1), "gross": round(m["gross"], 1), "cost": round(m["cost"], 1), "fund": round(m["funding"], 1),
            "sharpe": round(m["sharpe"], 2), "maxdd": round(m["maxdd"], 1), "turn_day": round(m["turn_day"], 2), "fund_cov": round(m["fund_cov"], 2)}
    d = research_daily(nf)
    mine["worst_day_research_days"] = round(float(d.min() * 100), 1)
    keys = ["net", "gross", "cost", "fund", "sharpe", "maxdd", "turn_day", "fund_cov"]
    diff = float(np.max(np.abs(nf[:n] - ref_nf[:n]))) if n else None
    return {"bars": [len(nf), len(ref_nf)], "max_abs_diff_per_bar_net": diff,
            "module": mine, "research": {k: ref_out[k] for k in keys + ["worst_day"]},
            "equal": bool(len(nf) == len(ref_nf) and diff is not None and diff < 1e-12 and all(abs(mine[k] - ref_out[k]) < 1e-9 for k in keys)
                          and abs(mine["worst_day_research_days"] - ref_out["worst_day"]) < 1e-9),
            "calendar_day_metrics": {k: m.get(k) for k in ("worst_day", "beta_btc", "beta_alt")}}


def windows():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    z = np.load("out/imp_E0_baseline.npz", allow_pickle=False)
    yield ("binance_2021_2024", P, B.binance_funding(P), int(P.idx.get_indexer([I.DEV_FROM])[0]), int(P.idx.get_indexer([I.DEV_TO])[0]),
           L.to_wide(P, z["t"], z["sym"], z["pred"]), "out/imp_E0_baseline.npz", iso(P.idx[int(P.idx.get_indexer([I.DEV_FROM])[0]) + L.H]), iso(I.DEV_TO))
    del P; gc.collect()
    z = np.load("out/predL_bcont.npz", allow_pickle=False); end = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    yield ("binance_2024_2026", P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]),
           "out/predL_bcont.npz", iso(P.idx[int(P.idx.get_indexer([L.F1_TO])[0]) + L.H]), None)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load("out/predL_C_pooled.npz", allow_pickle=False)
    yield ("hyperliquid_2025_2026", P, Fd, t0, len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]), "out/predL_C_pooled.npz", iso(P.idx[t0 + L.H]), None)


out = {}; checks = []
for name, P, Fd, a0, a1, model, npz, frm, to in windows():
    t_start = time.time()
    hl = name.startswith("hyperliquid")
    prefix = "hl:perp:" if hl else "binance:perp:"
    sid = scores_id(npz, prefix)
    uni = {"min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 7 if hl else 30,
           "exclude": ["hl:perp:BTC" if hl else "binance:perp:BTCUSDT"]}
    if not hl:
        uni["top_n_by_adv"] = 100
    base = {"schema": "data/1", "snapshot": SNAP, "venue": "hyperliquid" if hl else "binance", "bar": "4h", "tables": ["bars", "funding"],
            "from": iso(P.idx[0]), "to": iso(P.idx[-1]), "factor": "hl:perp:BTC" if hl else "binance:perp:BTCUSDT"}
    settings = {"compat": dict(base, precision="float64" if hl else "float32", funding_time_round="none"),
                "production": dict(base, funding_time_round="1m")}
    Sg = N.bucket_demean(P, model); r = {"measured_window": [frm, to]}
    for book, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
        ref_out, ref_nf, _ = T4.run(P, Wt, L.H, a0, a1, Fd)
        assert abs(ref_out["net"] - REF[name][f"current_{book}"]["net"]) < 1e-9          # research code still gives its stored number
        rb = {}
        for sname, ds in settings.items():
            res = api.run(strat(name, sid, uni, book), ds, EXEC, store, frm, to, runs=None)
            rb[sname] = compare(res, ref_out, ref_nf)
        rb["production"] = {k: rb["production"][k] for k in ("module", "max_abs_diff_per_bar_net", "calendar_day_metrics")}
        r[book] = rb; checks.append(rb["compat"]["equal"])
        print(name, book, "compat", rb["compat"]["module"]["net"], "research", ref_out["net"], "equal", rb["compat"]["equal"],
              "| production", rb["production"]["module"]["net"], flush=True)
    r["seconds"] = round(time.time() - t_start, 1)
    out[name] = r; del P; gc.collect()

out["passed"] = bool(all(checks)); out["checks"] = f"{sum(checks)}/{len(checks)}"
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "phase2_acceptance.json")
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items()}, indent=1, default=str)); sys.exit(0 if out["passed"] else 1)
