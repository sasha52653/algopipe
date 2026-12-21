"""Orders for the execution study (research/execution/protocol.json): the Hyperliquid walk-forward trades of the paper book
top5_combined's recipe (research/modelc/improve4.py k1_combined), with the 4h order-book snapshot's spread and depth at each
close (as in the cost study). Writes OUT/orders.parquet (one row per taker fill row: close time, coin, side, share of capital,
close price, snapshot half spread in bps, den, snapshot source) and OUT/days.parquet (per day: the engine's turnover and the
notional in fill rows). Usage: orders.py pilots/council_tf_11.json OUT_DIR"""
import gc, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import numpy as np, pandas as pd
import costs as C
import improve2 as I2
import improve4 as I4
from pilot.loop import Pilot
from bt import api

LO, HI = pd.Timestamp("2025-05-26 00:00").value, pd.Timestamp("2026-11-25 00:00").value


def main(cfg_path, out_dir):
    out_dir = os.path.expanduser(out_dir); os.makedirs(out_dir, exist_ok=True)
    cfg = I2.config(cfg_path, "hl"); cfg["name"] = cfg["campaign"] = "execution-orders"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    s = P.ml_fill(I4.variant(base, "k1_combined", I2.listing_times(P)))
    P.refit = dict(P.refit, seeds=list(range(16))); print("refit", P.refit, "risk", s.get("risk"), flush=True)
    P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()
    sig = np.asarray(P.ml_signal(s), float)
    pn = P.sess.panel(P.dk); mv = pn.main_view() if hasattr(pn, "main_view") else pn
    times = np.asarray(mv.times, np.int64); inst = list(mv.instruments)
    o = api.backtest(s, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=sig)
    L, m = o["ledger"], o["metrics"]
    eng = {k: round(float(m[k]), 2) for k in ("net", "tstat", "maxdd", "cost", "funding", "gross")}; print("engine", eng, flush=True)
    T, src = C.depth_tables(P.store.root, times, inst)
    f = L.fills[L.fills["kind"] == "taker"].copy(); ft = C.ns(f["time"])
    ti = pd.Index(times).get_indexer(ft); ci = pd.Index(inst).get_indexer(f["instrument"].to_numpy())
    ok = (ft >= LO) & (ft <= HI) & (ti >= 0) & (ci >= 0); f, ft, ti, ci = f[ok], ft[ok], ti[ok], ci[ok]
    q = f["qty"].to_numpy(float)
    od = pd.DataFrame({"T": ft, "coin": [x.split(":", 2)[2] for x in f["instrument"]], "instrument": f["instrument"].to_numpy(),
                       "side": np.sign(q).astype(np.int8), "q": np.abs(q), "close": f["price"].to_numpy(float),
                       "half_spr_snap_bps": T["spr"][ti, ci] / 2, "den": T["den"][ti, ci], "snap_src": src[ti, ci].astype(np.int8)})
    od = od[od["q"] > 1e-12].reset_index(drop=True)
    b = L.bars[L.bars["phase"] == "measure"]; bt_ = C.ns(b["time"]); day = pd.to_datetime(bt_ - 1, unit="ns").floor("D")
    turn = pd.Series(b["turnover"].to_numpy(float), index=day).groupby(level=0).sum()
    fday = pd.to_datetime(od["T"].to_numpy() - 1, unit="ns").floor("D")
    fill = pd.Series(od["q"].to_numpy(), index=fday).groupby(level=0).sum()
    days = pd.DataFrame({"turnover": turn, "fill_notional": fill.reindex(turn.index).fillna(0.0)})
    days = days[(days.index >= pd.Timestamp(LO)) & (days.index < pd.Timestamp(HI))]
    od.to_parquet(os.path.join(out_dir, "orders.parquet"), index=False); days.to_parquet(os.path.join(out_dir, "days.parquet"))
    meta = {"engine_whole_walk_forward": eng, "orders": int(len(od)), "closes": int(od["T"].nunique()), "coins": int(od["coin"].nunique()),
            "coins_per_close_median": float(od.groupby("T")["coin"].nunique().median()), "turnover_per_day": round(float(days["turnover"].mean()), 3),
            "share_of_turnover_in_fill_rows": round(float(days["fill_notional"].sum() / days["turnover"].sum()), 3),
            "snapshot_fresh_share": round(float((od["snap_src"] == 0).mean()), 3), "window": [str(pd.Timestamp(LO)), str(pd.Timestamp(HI))]}
    json.dump(meta, open(os.path.join(out_dir, "orders_meta.json"), "w"), indent=1); print("ORDERS", meta, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
