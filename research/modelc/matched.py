"""Is the Binance run comparable with Hyperliquid? The two books do not trade the same coins.

The recipe takes the 100 most traded perps of the exchange it runs on, so the Binance book can hold coins Hyperliquid
does not list, and those can move far more. On one window (1 October 2024 to 24 November 2026, the window of the
Hyperliquid result) and from the predictions the Binance run already made (nothing is retrained):
  binance_all       the Binance book as run: the model's 5 highest and 5 lowest of Binance's 100 most traded
  binance_matched   the same model and prices, but a coin may be held only while Hyperliquid's own book could hold it
                    (the coin is in Hyperliquid's universe at that bar: its 100 most traded, the recipe's filters)
  binance_only      the complement: only coins Hyperliquid's book could NOT hold at that bar
and how the book as run splits: the share of its positions, profit and losses that sat in coins outside Hyperliquid's
universe. Limit: the model scored only Binance's 100 most traded, so "matched" is those that are ALSO in Hyperliquid's
universe - coins Hyperliquid trades heavily and Binance lightly are missing from it.
Usage: matched.py pilots/council_tf_11.json OUT.json"""
import copy, json, sys
import numpy as np, pandas as pd
import features as F, binance as B
from bt import api
from bt.data.panel import asset_of

W0 = "2024-10-01 04:00"


def main(cfg_path, out):
    hl_spec = lambda hl: {k: v for k, v in dict(hl, snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", **{"from": "2024-06-01 00:00"}).items() if k not in ("extra", "flow_from")}
    P, base = B.setup(cfg_path, {"hl_u": hl_spec}); P.use("4h")
    s = P.ml_fill(copy.deepcopy(base)); sig = np.asarray(P.ml_signal(s), float); bn = P.sess.panel(P.dk); mv = bn.main_view() if hasattr(bn, "main_view") else bn
    cx = P.sess.context("hl_u", {"universe": {k: v for k, v in base["universe"].items() if k not in ("venue", "kind")}}); hp = cx.panel
    col = {}
    for j, i in enumerate(hp.instruments):
        col.setdefault(asset_of(i, {}).upper(), []).append(j)
    pos = {int(t): k for k, t in enumerate(hp.times)}; rows = np.array([pos.get(int(t), -1) for t in mv.times])
    mask = np.zeros(sig.shape, bool)
    for j, i in enumerate(mv.instruments):
        js = col.get(asset_of(i, {}).upper())
        if js:
            mask[rows >= 0, j] = cx.universe[rows[rows >= 0]][:, js].any(1)
    win = (mv.times >= pd.Timestamp(W0, tz="UTC").value) & (mv.times < pd.Timestamp(F.END, tz="UTC").value)
    scored = np.isfinite(sig)
    res = {"window": [W0, F.END], "hyperliquid_same_window": {"net": 51.2, "t": 2.64, "maxdd": 27.9, "note": "the Hyperliquid model on Hyperliquid, standard costs, seeds 0,1,2"},
           "coins_scored_per_bar": round(float(scored[win].sum(1).mean()), 1), "of_them_in_hyperliquid_universe": round(float((scored & mask)[win].sum(1).mean()), 1),
           "hyperliquid_universe_per_bar": round(float(cx.universe[(hp.times >= pd.Timestamp(W0, tz="UTC").value)].sum(1).mean()), 1)}

    def run(name, x):
        try:
            o = api.backtest(s, P.datas[P.dk], P.ex, P.store, W0, F.END, panel=bn, signal=x)
        except Exception as e:                                                # noqa: BLE001
            res[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}; print(name, res[name], flush=True); return None
        m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]
        res[name] = {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                     "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "top_coin": m.get("top_instrument_share"),
                     "bars_with_a_book": round(float((b["gross_exposure"] > 0.5).mean()), 2), "by_year": F.by_year(b)}
        print(name, json.dumps(res[name]), flush=True); json.dump(res, open(out, "w"), indent=1)
        return o
    o = run("binance_all", sig)
    run("binance_matched", np.where(mask, sig, np.nan))
    run("binance_only", np.where(~mask, sig, np.nan))
    if o is not None:                                                         # how the book as run splits by where its coins could be held
        led = o["ledger"]; p = led.positions; tix = {int(t): k for k, t in enumerate(mv.times)}; jix = {i: j for j, i in enumerate(mv.instruments)}
        tt = p["time"].map(tix).to_numpy(); jj = p["instrument"].map(jix).to_numpy(); w = p["weight"].to_numpy()
        inside = mask[np.maximum(tt - 1, 0), jj]                              # held over (t-1, t]: could Hyperliquid's book hold it when it was decided
        ever = {i for j, i in enumerate(mv.instruments) if mask[win, j].any()}
        bi = led.by_instrument.copy(); bi["hl"] = bi["instrument"].isin(ever)
        g = bi.groupby("hl")[["gross", "cost", "funding", "net"]].sum() * 100
        res["book_as_run"] = {"share_of_positions_in_coins_outside_hyperliquid_universe": round(float(np.abs(w[~inside]).sum() / np.abs(w).sum()), 2),
                              "net_pct_total_from_coins_ever_in_hyperliquid_universe": round(float(g.loc[True, "net"]) if True in g.index else 0.0, 1),
                              "net_pct_total_from_coins_never_in_it": round(float(g.loc[False, "net"]) if False in g.index else 0.0, 1),
                              "worst_coins": [[r.instrument.split(":")[-1], round(r.net * 100, 1), bool(r.hl)] for r in bi.nsmallest(8, "net").itertuples()],
                              "best_coins": [[r.instrument.split(":")[-1], round(r.net * 100, 1), bool(r.hl)] for r in bi.nlargest(8, "net").itertuples()]}
        print("book_as_run", json.dumps(res["book_as_run"]), flush=True)
    json.dump(res, open(out, "w"), indent=1); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
