"""Phase 1 acceptance: panels built from the store snapshot must equal the research panels.
Needs the research workspace (RESEARCH_DIR, default /home/claude/hl) and a store with the 'research-2026-11-30' snapshot.
  python3 scripts/accept_phase1.py  -> prints one JSON object; exit 0 if all checks hold."""
import json, os, sys
import numpy as np, pandas as pd

R = os.environ.get("RESEARCH_DIR", "/home/claude/hl"); sys.path.insert(0, R); os.chdir(R)
import study as S, neutral as N, bpanel as B          # research code (read-only reference)
from bt.data.store import Store
from bt.data import panel as P, universe as U

store = Store(os.environ.get("BT_STORE", "/home/claude/btstore")); SNAP = "research-2026-11-30"; out = {}


def cmp(a, b, tol=0.0):
    """max abs difference where both finite; and whether the NaN patterns agree."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    d = float(np.nanmax(np.abs(np.where(fa & fb, a - b, 0.0)))) if (fa & fb).any() else 0.0
    return {"max_abs_diff": d, "nan_pattern_equal": bool((fa == fb).all()), "ok": bool(d <= tol and (fa == fb).all())}


# ---------------------------------------------------------------- Hyperliquid
RP = S.Panel("native", "4h")
spec = {"schema": "data/1", "snapshot": SNAP, "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"],
        "from": str(RP.idx[0]), "to": str(RP.idx[-1]), "funding_time_round": "none"}       # research convention (phase 2 default rounds to the minute)
pn = P.build(store, spec)
names = [f"hl:perp:{a}" for a in RP.assets]; col = {n: i for i, n in enumerate(pn.instruments)}
miss = [n for n in names if n not in col]; ix = [col[n] for n in names if n in col]
h = {"research_instruments": len(names), "missing_in_store": miss, "extra_in_store": len(pn.instruments) - len(ix),
     "times_equal": bool((pn.times == RP.idx.as_unit("ns").asi8).all())}
for f, r in (("close", RP.close), ("high", RP.high), ("low", RP.low), ("volume", RP.vol)):
    h[f] = cmp(pn[f][:, ix], r.values)
el = U.eligible(pn, {"min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 7, "exclude": ["hl:perp:BTC"]})
h["eligible_equal"] = bool((el[:, ix] == RP.elig.values).all()); h["eligible_cells"] = int(RP.elig.values.sum())
Fd, _ = N.load_funding(RP)
h["funding_from_bar_1"] = cmp(pn["funding"][1:, ix], Fd[1:], tol=1e-15)
out["hyperliquid"] = h

# ---------------------------------------------------------------- Binance (research keeps float32)
W = B.load_binance(); idx = W["close"].index
spec = {"schema": "data/1", "snapshot": SNAP, "venue": "binance", "bar": "4h", "tables": ["bars", "funding"], "from": str(idx[0]), "to": str(idx[-1]),
        "funding_time_round": "none"}
pb = P.build(store, spec)
names = [f"binance:perp:{a}" for a in W["close"].columns]; col = {n: i for i, n in enumerate(pb.instruments)}; ix = [col[n] for n in names]
b = {"research_instruments": len(names), "store_instruments": len(pb.instruments), "times_equal": bool((pb.times == idx.as_unit("ns").asi8).all())}
for f, k in (("close", "close"), ("high", "high"), ("low", "low"), ("volume", "volume"), ("taker_buy_volume", "taker_buy_volume"), ("trades", "count")):
    a = pb[f][:, ix].astype(np.float32).astype(np.float64)
    b[f] = cmp(a, W[k].values.astype(np.float64))
# universe on one research window, built the research way from float32 frames
t0, t1 = pd.Timestamp("2024-06-17", tz="UTC"), pd.Timestamp("2026-11-25", tz="UTC")
BP = B.BPanel(W, t0, t1)
spec2 = dict(spec, **{"from": str(t0), "to": str(t1), "instruments": [f"binance:perp:{a}" for a in BP.assets]})
pb2 = P.build(store, spec2)
f32 = {k: v.astype(np.float32).astype(np.float64) for k, v in pb2.fields.items()}
pb2f = P.Panel(pb2.times, pb2.instruments, pb2.bar, f32)
el = U.eligible(pb2f, {"min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 30, "top_n_by_adv": 100, "exclude": ["binance:perp:BTCUSDT"]})
col = {n: i for i, n in enumerate(pb2.instruments)}; ix2 = [col[f"binance:perp:{a}"] for a in BP.assets]
b["eligible_equal_2024_2026"] = bool((el[:, ix2] == BP.elig.values).all()); b["eligible_cells"] = int(BP.elig.values.sum())
b["eligible_mismatch_cells"] = int((el[:, ix2] != BP.elig.values).sum())
Fd = B.binance_funding(BP)
# bar 0 differs by design: research counted a payment settled exactly one bar before the first close; (T - bar, T] excludes it
# the module marks a gap of more than a day between settlements as missing (NaN, so funding coverage sees it) where the
# research filled 0.0: those cells must be exactly 0 in the research and are compared as missing on both sides
mf, rf = pb2["funding"][1:, ix2], np.asarray(Fd[1:], float)
gap = ~np.isfinite(mf) & np.isfinite(rf)
b["funding_gap_cells_research_zero"] = {"cells": int(gap.sum()), "all_zero_in_research": bool((rf[gap] == 0).all())}
b["funding_2024_2026_from_bar_1"] = cmp(mf, np.where(gap, np.nan, rf), tol=1e-15)
b["funding_2024_2026_from_bar_1"]["ok"] = b["funding_2024_2026_from_bar_1"]["ok"] and b["funding_gap_cells_research_zero"]["all_zero_in_research"]
b["funding_bar_0_cells_differing"] = int((np.abs(np.nan_to_num(pb2["funding"][0, ix2]) - np.nan_to_num(Fd[0])) > 1e-15).sum())
out["binance"] = b
checks = [h["times_equal"], not h["missing_in_store"], h["close"]["ok"], h["high"]["ok"], h["low"]["ok"], h["volume"]["ok"], h["eligible_equal"], h["funding_from_bar_1"]["ok"],
          b["times_equal"], b["close"]["ok"], b["high"]["ok"], b["low"]["ok"], b["volume"]["ok"], b["taker_buy_volume"]["ok"], b["trades"]["ok"],
          b["eligible_equal_2024_2026"], b["funding_2024_2026_from_bar_1"]["ok"]]
out["passed"] = bool(all(checks)); out["checks"] = f"{sum(checks)}/{len(checks)}"
print(json.dumps(out, indent=1)); sys.exit(0 if out["passed"] else 1)
