"""Backtest of the retail-expansion composite (backtest_month.json, frozen first). Two signals x four book variants on
one panel, a walk-forward choice of variant per signal, results by window and by month.
Usage: backtest_month.py pilots/council_tf_11.json SNAPSHOT OUT.json"""
import copy, json, os, sys, time, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stage2 as S2
warnings.simplefilter("ignore", RuntimeWarning)
BP = json.load(open(os.path.join(HERE, "backtest_month.json")))
W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in BP["windows"].items()}
log = lambda *a: print(*a, flush=True)


def stats(d, w):
    a, b = W[w]; t = pd.to_datetime(d.index).values.astype("datetime64[ns]").astype(np.int64); x = d[(t >= a) & (t < b)]
    if len(x) < 10:
        return None
    cum = x.cumsum()
    return {"net": round(float(x.mean()) * 365 * 100, 1), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if x.std() > 0 else None,
            "maxdd": round(float((cum.cummax() - cum).max()) * 100, 1), "days": int(len(x)), "total": round(float(x.sum()) * 100, 1)}


def main(cfg_path, snapshot, out):
    from pilot.loop import load_config
    from bt import api, execution as EX
    from bt.validation import Session
    from bt.data.store import Store
    t0 = time.time(); cfg = load_config(cfg_path); ex = EX.load(cfg["execution"]); store = Store(os.path.expanduser(cfg["store"]))
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    data = {"schema": "data/1", "snapshot": snapshot, "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding", "ext:hl_conc", "ext:spotflow"],
            "from": "2025-03-01 00:00", "to": "2026-12-18 00:00", "factor": "hl:perp:BTC", "funding_time_round": "none",
            "sources": ["hyperliquid_api", "hyperliquid_s3"], "precision": "float32"}
    sess = Session(store, {"hl_b": data}, log); pn = sess.panel("hl_b")
    uni = {k: v for k, v in ref["universe"].items() if k not in ("venue", "kind")}
    cx = sess.context("hl_b", {"universe": uni}); log(f"panel {cx.panel.shape} in {time.time() - t0:.0f}s")
    res = {"snapshot": snapshot, "signals": {}}; frm, to = BP["measure_from"], "2026-12-18 00:00"
    for sname, expr in BP["signals"].items():
        var = {}
        for N in (5, 10):
            for H in (6, 18):
                s = {"schema": "strategy/1", "name": f"{sname} N{N} H{H}", "bar": "4h", "universe": ref["universe"],
                     "signal": {"type": "expression", "expr": expr, "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]},
                     "portfolio": {"type": "top_bottom", "n_long": N, "n_short": N, "gross": 1.0, "weight": "equal", "hold_bars": H, "min_names": 15}}
                o = api.backtest(s, data, ex, store, frm, to, panel=pn, cx=cx); b = o["ledger"].bars; b = b[b["phase"] == "measure"]
                day = pd.to_datetime(b["time"].to_numpy() - 1, unit="ns").floor("D")
                d = b.groupby(day.to_numpy())[["net", "gross", "fees", "slippage", "funding"]].sum()
                var[f"N{N}_H{H}"] = d
                log(sname, f"N{N} H{H}", {w: stats(d["net"], w) for w in W})
        wf = S2.walk({k: v["net"] for k, v in var.items()})
        months = wf.groupby(pd.to_datetime(wf.index).to_period("M").astype(str)).sum().mul(100).round(1).to_dict()
        res["signals"][sname] = {"expr": expr, "variants": {k: {w: stats(v["net"], w) for w in W} for k, v in var.items()},
                                 "costs_pct_yr": {k: {c: round(float(v[c].mean()) * 365 * 100, 1) for c in ("gross", "fees", "slippage", "funding")} for k, v in var.items()},
                                 "walk_forward": {w: stats(wf, w) for w in W}, "picks": wf.attrs["picks"], "wf_months_pct": months,
                                 "daily": {k: {str(a)[:10]: float(x) for a, x in v["net"].items()} for k, v in var.items()}}
        log(sname, "walk-forward", res["signals"][sname]["walk_forward"], "picks", wf.attrs["picks"])
    json.dump(res, open(os.path.expanduser(out), "w"), indent=1); log(f"BACKTEST DONE {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
