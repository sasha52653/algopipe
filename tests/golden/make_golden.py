"""Builds the golden dataset and its expected ledgers. Run by hand only when a change of results is intended,
and write down why in the commit message:  python tests/golden/make_golden.py [--from-store /home/claude/btstore]

Dataset: Hyperliquid 4h bars and funding of BTC (factor) and the 11 most traded alts, 90 days (2026-03-01 .. 2026-05-30),
taken from the research snapshot; external scores = minus the 18-bar log return (a causal reversal score).
"""
import argparse, json, os, shutil, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from bt.data.store import Store
from bt.data import snapshot as snap, scores as SC, panel as P
from bt import api

T0, T1 = "2026-03-01 00:00", "2026-05-30 00:00"
DATA = {"schema": "data/1", "snapshot": "golden", "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"], "from": T0, "to": T1, "factor": "hl:perp:BTC"}
UNI = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 10, "min_active_share": 0.9, "active_days": 7, "exclude": ["hl:perp:BTC"]}
EXEC = {n: json.load(open(os.path.join(HERE, "..", "..", "specs", "exec", f"{n}.json"))) for n in ("research", "stress")}


def strategies(sid):
    post = lambda n: [{"op": "demean_within", "by": "vol_bucket", "params": {"n": n}}]
    top = {"schema": "strategy/1", "name": "golden_top", "universe": UNI, "bar": "4h", "signal": {"type": "external", "scores_id": sid, "post": post(3)},
           "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "weight": "equal", "hold_bars": 6, "min_names": 6}}
    neu = {"schema": "strategy/1", "name": "golden_neutral", "universe": UNI, "bar": "4h", "signal": {"type": "external", "scores_id": sid, "post": post(3)},
           "portfolio": {"type": "bucket_neutral", "share_per_side": 0.34, "weight": "inverse_vol", "neutral_to": ["dollar", "btc", "alt"], "gross": 1.0,
                         "hold_bars": 6, "min_names": 6, "min_per_bucket": 2, "min_held": 4, "buckets": {"feature": "vol_bucket", "params": {"n": 3}}}}
    rev = {"schema": "strategy/1", "name": "golden_reversal_expr", "universe": UNI, "bar": "4h",
           "signal": {"type": "expression", "expr": "-sum(lret, 3) / (sigma * sqrt(3)) + 0.1 * rank(vsurge)", "post": post(3)},
           "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "gross": 1.0, "weight": "equal", "hold_bars": 3, "min_names": 6},
           "risk": [{"rule": "max_weight", "per_instrument": 0.2}]}
    return {"top": (top, "research"), "neutral": (neu, "research"), "top_stress": (top, "stress"), "reversal_expr": (rev, "research")}


def reversal_scores(store):
    pn = P.build(store, DATA)
    lr = np.log(pd.DataFrame(pn["close"])).diff(18)
    ti, ii = np.nonzero(np.isfinite(lr.to_numpy()))
    return pd.DataFrame({"time": pn.times[ti], "instrument": np.array(pn.instruments)[ii], "score": -lr.to_numpy()[ti, ii]})


def run_all(store, frm="2026-03-17 00:00"):
    sid = SC.put(store, reversal_scores(store))
    return sid, {k: api.run(s, DATA, EXEC[e], store, frm, None, runs=None) for k, (s, e) in strategies(sid).items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--from-store", default="/home/claude/btstore"); a = ap.parse_args()
    src = Store(a.from_store); man = snap.load(src, "research-2026-11-30")
    root = os.path.join(HERE, "store"); shutil.rmtree(root, ignore_errors=True); st = Store(root)
    t0, t1 = pd.Timestamp(T0, tz="UTC").value, pd.Timestamp(T1, tz="UTC").value
    bars = src.read(snap.select(man, "hyperliquid_api", "bars", "4h", {"2026-02", "2026-03", "2026-04", "2026-05"}))
    bars = bars[(bars["time"] >= t0) & (bars["time"] <= t1) & bars["instrument"].str.startswith("hl:perp:")]
    adv = (bars["close"] * bars["volume"]).groupby(bars["instrument"]).mean().drop("hl:perp:BTC").sort_values(ascending=False)
    keep = ["hl:perp:BTC"] + sorted(adv.index[:11])
    fund = src.read(snap.select(man, "hyperliquid_api", "funding", None, {"2026-02", "2026-03", "2026-04", "2026-05"}))
    st.write("hyperliquid_api", "bars", "4h", bars[bars["instrument"].isin(keep)])
    st.write("hyperliquid_api", "funding", None, fund[fund["instrument"].isin(keep) & (fund["time"] > t0 - 4 * 3600 * 10**9) & (fund["time"] <= t1)])
    snap.create(st, "golden", "golden test dataset")
    sid, res = run_all(st)
    exp = os.path.join(HERE, "expected"); shutil.rmtree(exp, ignore_errors=True)
    for k, r in res.items():
        d = os.path.join(exp, k); os.makedirs(d)
        for name in ("bars", "positions", "fills", "by_instrument"):
            getattr(r["ledger"], name).to_parquet(os.path.join(d, f"{name}.parquet"), index=False)
        json.dump(r["metrics"], open(os.path.join(d, "metrics.json"), "w"), indent=1, sort_keys=True)
        print(k, {m: r["metrics"][m] for m in ("net", "sharpe", "maxdd")}, "fills", len(r["ledger"].fills))
    print("instruments", keep, "scores", sid)
