"""Model C round 5 (improve5_protocol.json, frozen before any run): A cheaper picks, B more history, C a wider universe, each
against the baseline k1_combined on Hyperliquid, judged at $100k with measured costs (spread and depth, as in costs.py).
Usage: improve5.py pilots/council_tf_11.json run|compare OUT_DIR [NAMES]"""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
import costs as C_
import improve2 as I2
import improve4 as I4
from pilot.loop import Pilot
from bt import api, strategy as ST
from bt import labels as LB
from bt.features import Context

SIZES = (1e5, 1e6); FEE = 4.5e-4; NOMINAL = 0.1 / 18                     # a new name's order in one sub-book, as a share of capital
ORDER = ("base", "A_cheaper_picks", "A_cheaper_picks_1m", "C_wider_universe", "B_more_history")
REF = "specs/strategies/ref_modelC_top5_council.json"


def pilot(cfg_path, tag, history=False):
    cfg = I2.config(cfg_path, "hl"); cfg["name"] = cfg["campaign"] = f"modelc-improve5-{tag}"; cfg["out"] = f"~/algopipe-runs/pilots/modelc-improve5-{tag}"
    if history:
        cfg["data"]["hl_dev"] = dict(cfg["data"]["hl_dev"], **{"from": "2023-06-01 00:00"})
        cfg["data"]["bn_dev"] = dict(cfg["data"]["bn_dev"], **{"from": "2020-12-01 00:00"})
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h"); return P


def spec_for(P, name):
    base = json.load(open(REF)); s = I4.variant(base, "k1_combined", I2.listing_times(P))
    if name == "C_wider_universe":
        s["universe"] = {k: v for k, v in s["universe"].items() if k != "top_n_by_adv"}
    s = P.ml_fill(s)
    if name == "C_wider_universe":
        for tr in s["signal"]["model_spec"]["train"]:
            tr["universe"] = dict(tr["universe"], top_n_by_adv=100) if tr["data"] == "bn_dev" else {k: v for k, v in tr["universe"].items() if k != "top_n_by_adv"}
    return s


def context(P, s):
    pn = P.sess.panel(P.dk); mv = pn.main_view(); return pn, mv, Context(mv, ST.build.universe_mask(s, mv), P.datas[P.dk].get("factor"))


def cheaper(P, s, sig, T, size):
    """The baseline's scores after its demeaning, shrunk towards zero by each coin's round-trip cost in label units."""
    pn, mv, cx = context(P, s)
    x = np.asarray(ST.build.signal_of(s, cx, P.store, override=sig), float)
    sigma = np.asarray(cx.get("sigma"), float); den = np.where(T["den"] > 0, T["den"], np.nan)
    cost = FEE + T["spr"] / 2 * 1e-4 + np.nan_to_num(NOMINAL * size / (2 * den) * 1e-4, nan=0.0)
    with np.errstate(all="ignore"):
        pen = np.nan_to_num(2 * cost / (sigma * np.sqrt(18)), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.sign(x) * np.maximum(np.abs(x) - pen, 0.0)
    s2 = copy.deepcopy(s); s2["signal"]["post"] = []
    return s2, y, cx, float(np.nanmedian(np.where(np.isfinite(x) & (x != 0), pen / np.abs(x), np.nan)))


def measured(L, T, times, inst, edges):
    """Daily net at each size with every fill priced from its coin's spread and depth (costs.py's rules)."""
    f = L.fills[L.fills["kind"] == "taker"]; ft = C_.ns(f["time"]); ti = pd.Index(times).get_indexer(ft); ci = pd.Index(inst).get_indexer(f["instrument"].to_numpy())
    ok = (ti >= 0) & (ci >= 0); ft, ti, ci = ft[ok], ti[ok], ci[ok]; ntl = f["qty"].abs().to_numpy(float)[ok]
    spr, den = T["spr"][ti, ci], np.where(T["den"][ti, ci] > 0, T["den"][ti, ci], np.nan)
    b = L.bars[L.bars["phase"] == "measure"]; mt = C_.ns(b["time"]); day = pd.to_datetime(mt - 1, unit="ns").floor("D")
    g = pd.DataFrame({k: b[k].to_numpy(float) for k in ("gross", "funding", "turnover", "net")}, index=day).groupby(level=0).sum()
    meas = np.isin(ft, mt); fday = pd.to_datetime(ft - 1, unit="ns").floor("D")
    fills_day = pd.Series(ntl[meas], index=fday[meas]).groupby(level=0).sum().reindex(g.index).fillna(0)
    up = (g["turnover"] / fills_day.where(fills_day > 0)).fillna(1.0).clip(lower=1.0)
    out = {"flat": g["net"]}; w = ntl[meas] / ntl[meas].sum(); terc = np.digitize(spr[meas], edges) if edges is not None else None
    extra = {"turnover_per_day": round(float(g["turnover"].mean()), 3), "funding_pct_yr": round(float(g["funding"].mean()) * 36500, 1),
             "gross_pct_yr": round(float(g["gross"].mean()) * 36500, 1)}
    if terc is not None:
        extra["notional_share_by_spread_tercile"] = [round(float(w[terc == k].sum()), 3) for k in range(3)]
    for C in SIZES:
        per = FEE + spr / 2 * 1e-4 + np.nan_to_num(ntl * C / (2 * den) * 1e-4, nan=0.0)
        cd = pd.Series((ntl * per)[meas], index=fday[meas]).groupby(level=0).sum().reindex(g.index).fillna(0) * up
        out[int(C)] = g["gross"] + g["funding"] - cd; extra[f"cost_bps_a_side_{int(C)}"] = round(float((per[meas] * w).sum()) * 1e4, 2)
        extra[f"cost_pct_yr_{int(C)}"] = round(float(cd.mean()) * 36500, 1)
    return out, extra, spr[meas]


def ic(cx, sig, w0, end, times):
    z = LB.resid2_fwd(cx, 18, vol_scaled=True, demean_within={"feature": "vol_bucket", "params": {"n": 5}}, clip=4, net_of_funding=True)
    a, b = pd.DataFrame(np.where(cx.universe, sig, np.nan)), pd.DataFrame(z)
    m = (times >= pd.Timestamp(w0).value) & (times < pd.Timestamp(end).value)
    r = a[m].rank(axis=1).corrwith(b[m].rank(axis=1), axis=1)
    r = r[(a[m].notna() & b[m].notna()).sum(1) >= 20]
    return round(float(r.mean()), 4)


def stats(d: pd.Series) -> dict:
    sd = d.std(); cum = np.concatenate([[0.0], d.cumsum().to_numpy()])
    return {"net_pct_yr": round(float(d.mean()) * 36500, 1), "t": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else None,
            "sharpe": round(float(d.mean() / sd * np.sqrt(365)), 2) if sd > 0 else None, "vol_pct": round(float(sd * np.sqrt(365) * 100), 1),
            "maxdd_pct": round(float((np.maximum.accumulate(cum) - cum).max() * 100), 1),
            "by_year": {int(y): round(float(v.sum()) * 100, 1) for y, v in d.groupby(pd.DatetimeIndex(d.index).year)}}


def save(out_dir, name, o, series, extra, P, s, sig, cx, mv):
    r = {"variant": name, "engine_flat": {k: round(float(o["metrics"][k]), 2) for k in ("net", "tstat", "maxdd", "cost", "funding", "gross")}, **extra,
         "universe_coins_avg": round(float(cx.universe[(mv.times >= pd.Timestamp(I2.SET['hl']['w0']).value)].sum(1).mean()), 1),
         "ic": ic(cx, sig, I2.SET["hl"]["w0"], I2.END, np.asarray(mv.times, np.int64)) if sig is not None else None}
    for k, d in series.items():
        r[f"measured_{k}" if k != "flat" else "flat"] = stats(d); r[f"days_{k}"] = [str(x)[:10] for x in d.index]; r[f"daily_{k}"] = [float(x) for x in d]
    json.dump(r, open(os.path.join(out_dir, f"{name}.json"), "w")); print(name, {k: r[k] for k in ("engine_flat", "ic", "universe_coins_avg")},
                                                                         {k: {kk: v[kk] for kk in ("net_pct_yr", "sharpe", "maxdd_pct")} for k, v in r.items() if k.startswith("measured_")}, flush=True)


def run(cfg_path, out_dir, names=ORDER):
    done = lambda n: os.path.exists(os.path.join(out_dir, f"{n}.json"))
    todo = [n for n in names if not done(n)]
    if any(n != "B_more_history" for n in todo):
        P = pilot(cfg_path, "main"); P.refit = dict(P.refit, seeds=list(range(16))); print("refit", P.refit, flush=True)
        pn, mv, _ = context(P, spec_for(P, "base")); times, inst = np.asarray(mv.times, np.int64), list(mv.instruments)
        T, _src = C_.depth_tables(P.store.root, times, inst)
        p_edges = os.path.join(out_dir, "spread_tercile_edges.json")
        s_base = spec_for(P, "base"); P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect(); sig_base = np.asarray(P.ml_signal(s_base), float)
        pn, mv, cx = context(P, s_base)
        if not done("base"):
            o = api.backtest(s_base, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=sig_base)
            _, _, spr_b = measured(o["ledger"], T, times, inst, None); edges = [float(np.nanquantile(spr_b, 1 / 3)), float(np.nanquantile(spr_b, 2 / 3))]
            json.dump(edges, open(p_edges, "w")); series, extra, _ = measured(o["ledger"], T, times, inst, edges)
            save(out_dir, "base", o, series, extra, P, s_base, sig_base, cx, mv)
        edges = json.load(open(p_edges))
        for name, size in (("A_cheaper_picks", 1e5), ("A_cheaper_picks_1m", 1e6)):
            if name in todo:
                s2, y, cx2, rel = cheaper(P, s_base, sig_base, T, size); print(name, "median penalty / |score|", round(rel, 3), flush=True)
                o = api.backtest(s2, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=y, cx=cx2)
                series, extra, _ = measured(o["ledger"], T, times, inst, edges); extra["median_penalty_over_score"] = round(rel, 3)
                save(out_dir, name, o, series, extra, P, s2, sig_base, cx2, mv)
        if "C_wider_universe" in todo:
            s = spec_for(P, "C_wider_universe"); print("C train", [(t["data"], t["universe"].get("top_n_by_adv")) for t in s["signal"]["model_spec"]["train"]], flush=True)
            P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect(); sig = np.asarray(P.ml_signal(s), float)
            pn, mv, cx = context(P, s)
            o = api.backtest(s, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=sig)
            series, extra, _ = measured(o["ledger"], T, times, inst, edges); save(out_dir, "C_wider_universe", o, series, extra, P, s, sig, cx, mv)
        del P; gc.collect()
    if "B_more_history" in todo:
        P = pilot(cfg_path, "history", history=True); P.refit = dict(P.refit, seeds=list(range(16))); print("refit", P.refit, flush=True)
        s = spec_for(P, "B_more_history"); P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect(); sig = np.asarray(P.ml_signal(s), float)
        pn, mv, cx = context(P, s); times, inst = np.asarray(mv.times, np.int64), list(mv.instruments)
        T, _src = C_.depth_tables(P.store.root, times, inst); edges = json.load(open(os.path.join(out_dir, "spread_tercile_edges.json")))
        o = api.backtest(s, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=sig)
        series, extra, _ = measured(o["ledger"], T, times, inst, edges); save(out_dir, "B_more_history", o, series, extra, P, s, sig, cx, mv)
    print("RUN DONE", flush=True)


def compare(out_dir):
    g = {n: json.load(open(os.path.join(out_dir, f"{n}.json"))) for n in ORDER if os.path.exists(os.path.join(out_dir, f"{n}.json"))}
    res = {"rule": json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve5_protocol.json")))["rule"], "candidates": {}}
    sel = lambda r, k: {"daily_net": r[f"daily_{k}"], "days": r[f"days_{k}"]}
    b = g["base"]
    for n in ("A_cheaper_picks", "B_more_history", "C_wider_universe", "A_cheaper_picks_1m"):
        if n not in g:
            continue
        c = g[n]; row = {}
        for k in ("100000", "1000000", "flat"):
            key = "measured_" + k if k != "flat" else "flat"
            row[k] = {"candidate": {kk: c[key][kk] for kk in ("net_pct_yr", "t", "sharpe", "vol_pct", "maxdd_pct")},
                      "baseline": {kk: b[key][kk] for kk in ("net_pct_yr", "t", "sharpe", "vol_pct", "maxdd_pct")}, "vs_baseline": I4.against(sel(c, k), sel(b, k))}
        j = row["1000000" if n == "A_cheaper_picks_1m" else "100000"]
        c1 = j["candidate"]["sharpe"] > j["baseline"]["sharpe"]; c2 = j["vs_baseline"]["maxdd_at_reference_vol"] <= j["vs_baseline"]["reference_maxdd"]; c3 = j["vs_baseline"]["nw_t_equal_vol"] >= 2
        row["verdict"] = ("ADOPTED" if c1 and c2 and c3 else "AHEAD (unproven)" if c1 and c2 else "NOT BETTER") if n != "A_cheaper_picks_1m" else "reported only"
        row["detail"] = {k: c.get(k) for k in ("ic", "universe_coins_avg", "turnover_per_day", "cost_bps_a_side_100000", "cost_bps_a_side_1000000", "notional_share_by_spread_tercile", "median_penalty_over_score")}
        row["baseline_detail"] = {k: b.get(k) for k in ("ic", "universe_coins_avg", "turnover_per_day", "cost_bps_a_side_100000", "cost_bps_a_side_1000000", "notional_share_by_spread_tercile")}
        res["candidates"][n] = row
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps({n: r["verdict"] for n, r in res["candidates"].items()}), "COMPARE DONE")


if __name__ == "__main__":
    cfg, cmd, out = sys.argv[1:4]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if cmd == "compare" else run(cfg, out, tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ORDER)
