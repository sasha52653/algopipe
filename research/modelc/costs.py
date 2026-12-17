"""What the ranking model's trades cost on Hyperliquid from measured spreads and depth, by book size, and one cost-aware
variant; rules in costs_protocol.json (frozen before any run). Usage: costs.py pilots/council_tf_11.json OUT_DIR"""
import copy, gc, glob, json, math, os, sys
import numpy as np, pandas as pd
import features as F
import improve2 as I2
from pilot.loop import Pilot
from bt import api

SIZES = (1e4, 1e5, 1e6, 1e7); FEE = 4.5e-4; FLAT = 10.4e-4; W0 = I2.SET["hl"]["w0"]; SEEDS = list(range(8))


def ns(x):
    """Times as int64 nanoseconds whatever they came as."""
    a = np.asarray(x)
    return a.astype("datetime64[ns]").astype(np.int64) if not np.issubdtype(a.dtype, np.integer) else a.astype(np.int64)


def on_grid(p: pd.DataFrame, times: np.ndarray):
    """A snapshot table (index: time ns, columns: instruments) on the panel's bars: (value, source), source 0 = a snapshot
    of that coin at most 9 hours old, 1 = the coin's own median over its snapshots of the 30 days before, 2 = that bar's
    median over coins. Nothing after a bar is used for it."""
    st = p.index.to_numpy(np.int64); V = p.to_numpy(float); k = np.searchsorted(st, times, side="right") - 1          # the last snapshot row at or before each bar
    filled = pd.DataFrame(V).ffill().to_numpy(); stamp = pd.DataFrame(np.where(np.isfinite(V), st[:, None], np.nan)).ffill().to_numpy()
    own = pd.DataFrame(V).rolling(120, min_periods=5).median().ffill().to_numpy()                                     # about 30 days at four snapshots a day
    ok = k >= 0; kk = np.where(ok, k, 0)
    a = np.where(ok[:, None] & ((times[:, None] - stamp[kk]) <= 9 * 3600e9), filled[kk], np.nan); b = np.where(ok[:, None], own[kk], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning); cs = np.nanmedian(a, axis=1)
    cs = np.where(np.isfinite(cs), cs, np.nanmedian(V))                        # a bar with no snapshot of any coin: the table's median
    v = np.where(np.isfinite(a), a, np.where(np.isfinite(b), b, cs[:, None])); src = np.where(np.isfinite(a), 0, np.where(np.isfinite(b), 1, 2))
    return v, src


def depth_tables(store_root, times, instruments):
    """spr (bps), den ($ per bp) and dep ($ in 20 levels, one side) on the panel's grid, and where the spread came from."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(store_root, "raw", "ext_hl_depth", "**", "*.parquet"), recursive=True))], ignore_index=True)
    d = d[d["field"].isin(["spr", "den", "dep_b", "dep_a"])]; d = d.assign(time=ns(d["time"]))
    piv = {f: d[d["field"] == f].pivot_table(index="time", columns="instrument", values="value", aggfunc="last").sort_index().reindex(columns=instruments) for f in ("spr", "den", "dep_b", "dep_a")}
    piv["dep"] = (piv.pop("dep_b") + piv.pop("dep_a")) / 2
    res = {}; src = None
    for f, p in piv.items():
        res[f], s_ = on_grid(p, np.asarray(times, np.int64))
        if f == "spr":
            src = s_
    return res, src


def recost(fills: pd.DataFrame, bars: pd.DataFrame, T: dict, src, times, instruments) -> dict:
    """The book's results at each size with every fill priced from its coin's spread and depth."""
    ft = ns(fills["time"]); ti = pd.Index(np.asarray(times, np.int64)).get_indexer(ft); ci = pd.Index(instruments).get_indexer(fills["instrument"].to_numpy()); ok = (ti >= 0) & (ci >= 0)
    f = fills[ok].copy(); ft = ft[ok]; ti, ci = ti[ok], ci[ok]; ntl = f["qty"].abs().to_numpy(float)                          # a fill's qty is its notional as a share of book capital
    spr, den, dep, sc = T["spr"][ti, ci], T["den"][ti, ci], T["dep"][ti, ci], src[ti, ci]
    m = bars[bars["phase"] == "measure"].copy(); mt = ns(m["time"]); m["day"] = pd.to_datetime(mt - 1, unit="ns").floor("D")
    meas = np.isin(ft, mt); fday = pd.to_datetime(ft - 1, unit="ns").floor("D").to_numpy()
    base = m.groupby("day")[["gross", "funding"]].sum(); n = len(base); yr = 365 * 100
    fills_day = pd.Series(ntl[meas], index=fday[meas]).groupby(level=0).sum().reindex(base.index).fillna(0); turn_day = m.groupby("day")["turnover"].sum()
    up = (turn_day / fills_day.where(fills_day > 0)).fillna(1.0).clip(lower=1.0)   # the engine also charges the trades that hold weights at target (no fill rows): priced like that day's fills
    flat_cost = turn_day * FLAT

    def stats(cost_day):
        x = base["gross"] + base["funding"] - cost_day; eq = x.cumsum()
        by = {int(y): round(float(v.sum()) * 100, 1) for y, v in x.groupby(x.index.year)}
        return {"net_pct_yr": round(float(x.mean()) * yr, 1), "t": round(float(x.mean() / x.std() * math.sqrt(n)), 2), "maxdd_pct": round(float((eq.cummax() - eq).max()) * 100, 1),
                "cost_pct_yr": round(float(cost_day.mean()) * yr, 1), "by_year_net_pct": by}
    out = {"days": n, "before_costs_pct_yr": round(float(base["gross"].mean()) * yr, 1), "funding_pct_yr": round(float(base["funding"].mean()) * yr, 1),
           "traded_notional_per_day": round(float(turn_day.sum() / n), 3), "of_which_in_fill_rows": round(float(ntl[meas].sum() / turn_day.sum()), 3), "fills": int(meas.sum()), "flat_10.4bps": stats(flat_cost),
           "priced_from": {"fresh_snapshot": round(float((ntl[meas] * (sc[meas] == 0)).sum() / ntl[meas].sum()), 3), "own_30d_median": round(float((ntl[meas] * (sc[meas] == 1)).sum() / ntl[meas].sum()), 3),
                           "cross_section": round(float((ntl[meas] * (sc[meas] == 2)).sum() / ntl[meas].sum()), 3)},
           "median_spread_bps_of_traded": round(float(np.nanmedian(spr[meas])), 2), "sizes": {}}
    for C in SIZES:
        usd = ntl * C; imp = usd / (2 * den) * 1e-4; half = spr / 2 * 1e-4; per = FEE + half + imp
        cd = pd.Series((ntl * per)[meas], index=fday[meas]).groupby(level=0).sum().reindex(base.index).fillna(0) * up; w = ntl[meas] / ntl[meas].sum()
        s = stats(cd); s.update(cost_bps_a_side=round(float((per[meas] * w).sum()) * 1e4, 2), half_spread_bps=round(float((half[meas] * w).sum()) * 1e4, 2), impact_bps=round(float((imp[meas] * w).sum()) * 1e4, 2),
                                share_of_notional_beyond_20_levels=round(float((w * (usd[meas] > dep[meas])).sum()), 3), median_order_usd=round(float(np.median(usd[meas])), 0))
        if C == 1e6:
            g = pd.DataFrame({"coin": f["instrument"].to_numpy()[meas], "cost": (ntl * per)[meas], "ntl": ntl[meas]}).groupby("coin").sum()
            g["bps"] = g["cost"] / g["ntl"] * 1e4; s["costliest_coins"] = {k.split(":")[-1]: {"share_of_cost": round(float(v.cost / g.cost.sum()), 3), "bps_a_side": round(float(v.bps), 1)} for k, v in g.sort_values("cost", ascending=False).head(10).iterrows()}
        out["sizes"][f"${int(C):,}"] = s
    return out


def main(cfg_path, out_dir):
    out_dir = os.path.expanduser(out_dir); os.makedirs(out_dir, exist_ok=True)
    cfg = dict(I2.config(cfg_path, "hl"), name="modelc-costs-hl", campaign="modelc-costs-hl"); P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json")); base = I2.variant(ref, "c5_netfund_stop", {}); P.refit = dict(P.refit, seeds=SEEDS)
    s = P.ml_fill(copy.deepcopy(base)); P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()
    sig = np.asarray(P.ml_signal(s), float); pn = P.sess.panel(P.dk); mv = pn.main_view() if hasattr(pn, "main_view") else pn
    times = np.asarray(mv.times); inst = list(mv.instruments); T, src = depth_tables(P.store.root, times, inst)
    print("depth tables", {k: (round(float(np.nanmedian(v)), 2)) for k, v in T.items()}, flush=True)
    res = {"protocol": "research/modelc/costs_protocol.json"}
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(sig), T["den"], np.nan), axis=1)
    liquid = T["den"] > med[:, None]
    for name, sg in (("base", sig), ("liquid_half", np.where(liquid, sig, np.nan))):
        o = api.backtest(s, P.datas[P.dk], P.ex, P.store, W0, F.END, panel=P.sess.panel(P.dk), signal=sg); L = o["ledger"]; m = o["metrics"]
        r = recost(L.fills, L.bars, T, src, times, inst); r["engine"] = {k: round(float(m[k]), 2) for k in ("net", "tstat", "maxdd", "cost", "funding", "gross")}
        res[name] = r; print(name, "engine", r["engine"], "| flat", r["flat_10.4bps"]["net_pct_yr"], "|", {k: (v["net_pct_yr"], v["cost_bps_a_side"]) for k, v in r["sizes"].items()}, flush=True)
        json.dump(res, open(os.path.join(out_dir, "costs.json"), "w"), indent=1, default=str)
    b, l = res["base"]["sizes"], res["liquid_half"]["sizes"]; small = b["$10,000"]["net_pct_yr"]
    res["verdict"] = {"flat_assumption": {k: ("realistic" if abs(v["cost_bps_a_side"] / 10.4 - 1) <= 0.25 else "optimistic" if v["cost_bps_a_side"] > 10.4 else "pessimistic") for k, v in b.items()},
                      "capacity": max([k for k, v in b.items() if v["net_pct_yr"] >= small / 2], key=lambda k: float(k[1:].replace(",", "")), default=None) if small > 0 else None,
                      "liquid_half_candidate": bool(l["$100,000"]["net_pct_yr"] > b["$100,000"]["net_pct_yr"] and l["$1,000,000"]["net_pct_yr"] > b["$1,000,000"]["net_pct_yr"])}
    json.dump(res, open(os.path.join(out_dir, "costs.json"), "w"), indent=1, default=str); print("VERDICT", res["verdict"], "DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
