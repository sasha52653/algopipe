"""The execution study's simulation and verdict (research/execution/protocol.json, frozen before any run): every order of the
book filled TAKER at arrival, PASSIVE_N (a limit order at the touch for N minutes, then cross the rest) and LATE_N (cross after
N minutes), on Hyperliquid's own trades. Usage: simulate.py OUT_DIR   (reads orders.parquet, days.parquet, trades/; writes
sim_orders.parquet and execution.json)"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np, pandas as pd

NS = (2, 5, 15, 30, 50); RULES = ("cons", "opt"); SIZES = (1e5, 1e6)
FEE_T, FEE_M = 4.5e-4, 1.5e-4; ARR = 5 * 60_000; LOOK = 5 * 60_000; MIN = 60_000
SPLIT = pd.Timestamp("2026-02-24 00:00").value; TURN_PROTOCOL = 0.557


def coin_arrays(tr: pd.DataFrame) -> dict:
    out = {}
    for c, g in tr.groupby("coin", observed=True, sort=False):
        t = g["t"].to_numpy(np.int64); px = g["px"].to_numpy(float); sz = g["sz"].to_numpy(float); b = g["buy"].to_numpy(bool)
        o = np.argsort(t, kind="stable"); t, px, sz, b = t[o], px[o], sz[o], b[o]
        out[str(c)] = {"t": t, "px": px, "tb": t[b], "pb": px[b], "ts": t[~b], "ps": px[~b], "us": (px * sz)[~b], "ub": (px * sz)[b]}
    return out


def last_in(tt, pp, lo, hi):
    """Price of the last trade in (lo, hi], else nan."""
    j = np.searchsorted(tt, hi, side="right") - 1
    return pp[j] if j >= 0 and tt[j] > lo else np.nan


def quote_at(a, tau, mid_a, h_a):
    """(ask, bid) at time tau from the last buyer-/seller-initiated trades of the 5 minutes before it; protocol's fallbacks."""
    if a is None:
        return mid_a * (1 + h_a), mid_a * (1 - h_a)
    ask = last_in(a["tb"], a["pb"], tau - LOOK, tau); bid = last_in(a["ts"], a["ps"], tau - LOOK, tau)
    if np.isnan(ask) or np.isnan(bid):
        last = last_in(a["t"], a["px"], tau - LOOK, tau)
        if np.isnan(last):
            return (ask if np.isfinite(ask) else mid_a * (1 + h_a)), (bid if np.isfinite(bid) else mid_a * (1 - h_a))
        ask = ask if np.isfinite(ask) else last * (1 + h_a); bid = bid if np.isfinite(bid) else last * (1 - h_a)
    return ask, bid


def one_order(a, T_ms, side, q, close, h_snap, den):
    A = T_ms + ARR; r = {}
    ask = bid = np.nan
    if a is not None:
        ask = last_in(a["tb"], a["pb"], T_ms - 1, A); bid = last_in(a["ts"], a["ps"], T_ms - 1, A)
    if np.isfinite(ask) and np.isfinite(bid) and ask > bid:
        mid = (ask + bid) / 2; h = (ask - bid) / 2 / mid; r["quote_src"] = 0
    else:
        mid = close; h = h_snap; ask = mid * (1 + h); bid = mid * (1 - h); r["quote_src"] = 1
    r.update(h_bps=h * 1e4, drift_bps=side * (mid - close) / close * 1e4)
    p_take = ask if side > 0 else bid; L = bid if side > 0 else ask
    imp = lambda usd: usd / (2 * den) * 1e-4 if den > 0 and np.isfinite(den) else 0.0
    cross_at = {N: quote_at(a, A + N * MIN, mid, h) for N in NS}
    if a is not None:                                                   # the other side's trades after A, up to the longest wait
        if side > 0:
            tt, pp, uu = a["ts"], a["ps"], a["us"]; beyond_c = pp < L; beyond_o = pp <= L
        else:
            tt, pp, uu = a["tb"], a["pb"], a["ub"]; beyond_c = pp > L; beyond_o = pp >= L
        w = (tt > A) & (tt <= A + max(NS) * MIN)
    for C in SIZES:
        usd = q * C; k = int(C)
        r[f"is_TAKER_{k}"] = (side * (p_take - mid) / mid + FEE_T + imp(usd)) * 1e4
        for N in NS:
            ca, cb = cross_at[N]; pc = ca if side > 0 else cb
            late = side * (pc - mid) / mid + FEE_T + imp(usd); r[f"is_LATE{N}_{k}"] = late * 1e4
            for rule in RULES:
                f, ttf = 0.0, np.nan
                if a is not None:
                    m = w & (beyond_c if rule == "cons" else beyond_o) & (tt <= A + N * MIN)
                    if m.any():
                        cum = np.cumsum(uu[m]); f = min(1.0, cum[-1] / usd)
                        if f >= 1.0:
                            ttf = (tt[m][np.searchsorted(cum, usd)] - A) / MIN
                rest = 1.0 - f
                cost = f * (side * (L - mid) / mid + FEE_M) + rest * (side * (pc - mid) / mid + FEE_T + imp(rest * usd))
                r[f"is_P{N}_{rule}_{k}"] = cost * 1e4; r[f"f_P{N}_{rule}_{k}"] = f; r[f"ttf_P{N}_{rule}_{k}"] = ttf
    return r


def simulate(out: str) -> pd.DataFrame:
    od = pd.read_parquet(os.path.join(out, "orders.parquet")); od["dt"] = pd.to_datetime(od["T"], unit="ns")
    rows = []; missing_files = 0
    for (T, g) in od.groupby("T", sort=True):
        dt = pd.Timestamp(T); f = os.path.join(out, "trades", f"{dt:%Y%m%d}_{dt:%H}.parquet")
        arrays = coin_arrays(pd.read_parquet(f)) if os.path.exists(f) else None
        missing_files += arrays is None
        T_ms = int(T // 10**6)
        for o in g.itertuples(index=False):
            a = arrays.get(o.coin) if arrays is not None else None
            r = one_order(a, T_ms, int(o.side), float(o.q), float(o.close), float(o.half_spr_snap_bps) / 1e4, float(o.den))
            r.update(T=int(T), coin=o.coin, side=int(o.side), q=float(o.q), h_snap_bps=float(o.half_spr_snap_bps), has_file=arrays is not None, has_trades=a is not None)
            rows.append(r)
    s = pd.DataFrame(rows); s["day"] = pd.to_datetime(s["T"] - 1, unit="ns").dt.floor("D"); s["half"] = np.where(s["T"] < SPLIT, "first", "second")
    s.attrs["missing_files"] = missing_files
    return s


def wmean(x, w):
    return float((x * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def summary(s: pd.DataFrame, days: pd.DataFrame) -> dict:
    s = s[s["has_file"]]; res = {"orders": int(len(s)), "closes": int(s["T"].nunique()), "share_with_trade_quote": round(float((s["quote_src"] == 0).mean()), 3),
                                 "share_with_trades_in_the_hour": round(float(s["has_trades"].mean()), 3)}
    q = s["q"]
    res["spread_at_arrival_vs_snapshot"] = {"median_half_spread_bps_trade_quote": round(float(s.loc[s.quote_src == 0, "h_bps"].median()), 2),
                                            "median_half_spread_bps_snapshot_same_orders": round(float(s.loc[s.quote_src == 0, "h_snap_bps"].median()), 2),
                                            "median_ratio": round(float((s.loc[s.quote_src == 0, "h_bps"] / s.loc[s.quote_src == 0, "h_snap_bps"]).median()), 2)}
    res["drift_close_to_arrival_bps"] = round(wmean(s["drift_bps"], q), 2)
    variants = ["TAKER"] + [f"P{N}_{r}" for N in NS for r in RULES] + [f"LATE{N}" for N in NS]
    for C in SIZES:
        k = int(C); key = f"${k:,}"; res[key] = {}
        for half in ("first", "second", "whole"):
            h = s if half == "whole" else s[s["half"] == half]; w = h["q"]; out = {}
            daily = {v: (h["q"] * h[f"is_{v}_{k}"]).groupby(h["day"]).sum() / 1e4 for v in variants}          # share of capital per day
            for v in variants:
                c = wmean(h[f"is_{v}_{k}"], w); out[v] = {"cost_bps_a_side": round(c, 2)}
                if v != "TAKER":
                    sv = (daily["TAKER"] - daily[v]); out[v]["saving_bps_a_side"] = round(wmean(h[f"is_TAKER_{k}"] - h[f"is_{v}_{k}"], w), 2)
                    out[v]["t_daily"] = round(float(sv.mean() / sv.std() * np.sqrt(len(sv))), 2) if sv.std() > 0 else None
                    out[v]["points_a_year_at_0.557"] = round(out[v]["saving_bps_a_side"] * TURN_PROTOCOL * 365 / 100, 1)
                if v.startswith("P"):
                    out[v]["fill_rate"] = round(wmean(h[f"f_{v}_{k}"], w), 3)
                    out[v]["median_minutes_to_fill"] = round(float(h[f"ttf_{v}_{k}"].median()), 1) if h[f"ttf_{v}_{k}"].notna().any() else None
            out["days"] = int(h["day"].nunique()); res[key][half] = out
        if C == 1e5:                                                    # savings by spread tercile of the traded coins (whole window)
            terc = pd.qcut(s["h_snap_bps"].rank(method="first"), 3, labels=["tight", "middle", "wide"])
            res[key]["by_spread_tercile"] = {str(t): {f"P{N}_cons": round(wmean(g[f"is_TAKER_{k}"] - g[f"is_P{N}_cons_{k}"], g["q"]), 2) for N in NS}
                                             | {"median_half_spread_bps": round(float(g["h_snap_bps"].median()), 2)} for t, g in s.groupby(terc, observed=True)}
    first = res["$100,000"]["first"]; nstar = max(NS, key=lambda N: first[f"P{N}_cons"]["saving_bps_a_side"])
    sec = res["$100,000"]["second"][f"P{nstar}_cons"]
    res["verdict"] = {"N_star": nstar, "first_half_saving_bps": first[f"P{nstar}_cons"]["saving_bps_a_side"], "second_half_saving_bps": sec["saving_bps_a_side"],
                      "second_half_t": sec["t_daily"], "passes": bool(sec["saving_bps_a_side"] >= 1.0 and (sec["t_daily"] or 0) >= 2.0)}
    res["turnover_per_day_this_book"] = round(float(days["turnover"].mean()), 3)
    return res


def main(out):
    out = os.path.expanduser(out); s = simulate(out); miss = s.attrs.get("missing_files", 0)
    s.to_parquet(os.path.join(out, "sim_orders.parquet"), index=False)
    days = pd.read_parquet(os.path.join(out, "days.parquet")); res = summary(s, days); res["closes_without_a_trades_file"] = int(miss)
    p = os.path.join(out, "trades_progress.json")
    if os.path.exists(p):
        pr = json.load(open(p)); res["download"] = {"files": len(pr["files"]), "gb": round(pr["bytes"] / 1e9, 1), "usd": round(pr["bytes"] / 1e9 * 0.09, 2),
                                                    "missing_files": [k for k, v in pr["files"].items() if v["bytes"] < 0]}
    json.dump(res, open(os.path.join(out, "execution.json"), "w"), indent=1, default=float); print(json.dumps(res["verdict"]), "EXECUTION DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
