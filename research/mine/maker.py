"""Realistic maker fills for protocol 11's slow books: the daily re-picked 1-day and 3-day books executed by the backtester's
event engine, as taker trades (a check against protocol 11) and with resting limit orders. Uses protocol 8's features and
protocol 11's picks (OUT = mine8).
  maker.py run CFG OUT [13]   protocol13.json: every trade rests as a limit order -> OUT/maker.json
  maker.py run CFG OUT 14     protocol14.json: take to open or add, rest to reduce or close -> OUT/hybrid.json
  maker.py run CFG OUT 14a    protocol 14's addendum 1: both with fills on a touch -> OUT/hybrid_touch.json"""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol13.json"))
import mine as M
import profit as PR
P = M.P; log = M.log; DAY = 86400 * 10**9
T0, T1 = pd.Timestamp("2025-08-01").value, pd.Timestamp("2026-12-16").value       # trading days 1 Aug 2025 .. 15 Dec 2026 (protocol 11)
CELLS = (("1h", 24), ("1h", 72), ("4h", 6), ("4h", 18))
FEE, SLIP, MFEE = 4.5e-4, 5.9e-4, 1.5e-4
MK = {"type": "maker", "offset_sigma": 0.0, "through_bps": 5.0, "fallback_after_bars": None}
TK = {"type": "taker_flat"}
PROTOCOLS = {"13": {"file": "maker.json", "judge": ("maker", "stress"),
                    "runs": {"taker": (TK, None), "maker": (MK, None), "stress": ({**MK, "through_bps": 20.0}, None),
                             "maker_fallback_1": ({**MK, "fallback_after_bars": 1}, None), "maker_fallback_3": ({**MK, "fallback_after_bars": 3}, None)}},
             "14": {"file": "hybrid.json", "judge": ("hybrid", "stress"),
                    "runs": {"taker": (TK, None), "hybrid": (MK, ("enter", None)), "stress": ({**MK, "through_bps": 20.0}, ("enter", None)),
                             "hybrid_fallback_1": (MK, ("enter", 1)), "hybrid_fallback_3": (MK, ("enter", 3))}},
             "14a": {"file": "hybrid_touch.json", "judge": None,                 # protocol 14's addendum 1: fills on a touch, not judged
                     "runs": {"maker_touch": ({**MK, "through_bps": 0.0}, None), "hybrid_touch": ({**MK, "through_bps": 0.0}, ("enter", None))}}}


def take_to_enter(target, fb):
    """The engine's fallback for protocol 14: a trade that opens, adds to or flips a position (its sign is the target's) is taken at
    the close; a reduction or exit rests, crossed after fb unfilled bars if fb is set. target: the lots' total after each close."""
    def f(t, d, want, age, bars):
        tg = target[t]; go = want & (np.abs(tg) > 1e-9) & (np.sign(d) == np.sign(tg))
        return go | (want & (age >= fb)) if fb is not None else go
    return f


def bars_panel(cfg_path, tf, times, insts):
    """Each bar's high, low and close on the features' rows and columns, from a bars-only panel of the same store snapshot."""
    d = P["data"]
    spec = {"schema": "data/1", "snapshot": d["snapshot"], "venue": d["venue"], "bar": tf, "tables": ["bars", "funding"], "from": d["from"], "to": d["to"],
            "factor": "hl:perp:BTC", "funding_time_round": "none", "sources": ["hyperliquid_api", "hyperliquid_s3"], "precision": "float32"}
    pn = M.session(cfg_path, spec, "b").panel("b").main_view(); pt = np.asarray(pn.times, np.int64)
    ti = np.minimum(np.searchsorted(pt, times), len(pt) - 1); rt = np.flatnonzero(pt[ti] == times)
    col = {str(c): j for j, c in enumerate(pn.instruments)}; ci = np.array([col.get(c, -1) for c in insts]); cc = np.flatnonzero(ci >= 0)
    out = {}
    for f in ("high", "low", "close"):
        a = np.full((len(times), len(insts)), np.nan); a[np.ix_(rt, cc)] = np.asarray(pn[f], float)[np.ix_(ti[rt], ci[cc])]; out[f] = a
    return out, len(rt), len(cc)


def run(cfg_path, out, which="13"):
    from bt.engine.event import simulate_event
    from bt.strategy.expr import demean_groups
    t0 = time.time(); od = os.path.join(out, "daily"); picks = json.load(open(os.path.join(od, "picks.json")))
    p11 = json.load(open(os.path.join(out, "daily.json")))["cells"]; PC = PROTOCOLS[which]; res = {"protocol": f"protocol{which}.json", "cells": {}}
    for tf in ("1h", "4h"):
        fj = json.load(open(os.path.join(od, f"forms_{tf}.json"))); forms = fj["forms"]; d = os.path.join(out, tf); times = np.load(f"{d}/times.npy")
        idx = np.flatnonzero((times > T0) & (times <= T1 + DAY)); rows = slice(int(idx[0]), int(idx[-1]) + 1)     # protocol 11's rows
        tm, uni, X, _, info = M.load(tf, out, rows, min_cov=0.0); insts = [str(x) for x in np.load(f"{d}/insts.npy", allow_pickle=True)]; N = len(insts)
        ca = np.asarray(np.load(f"{d}/close.npy"), float)
        with np.errstate(all="ignore"):
            ra = np.vstack([np.full((1, N), np.nan), ca[1:] / ca[:-1] - 1.0])
        close, ret = ca[rows], ra[rows]; fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); bday = (tm - 1) // DAY
        trade = (bday >= T0 // DAY) & (bday < T1 // DAY); end = int(np.flatnonzero(trade)[-1]) + 1; bpd = 1440 // M.BAR_MIN[tf]
        B, nt, nc = bars_panel(cfg_path, tf, tm, insts); both = np.isfinite(B["close"]) & np.isfinite(close)
        dev = float(np.abs(B["close"][both] / close[both] - 1).max()) if both.any() else np.inf
        hl_ok = float((np.isfinite(B["high"]) & np.isfinite(B["low"]))[np.isfinite(close) & uni].mean())
        log(f"{tf}: {len(tm)} rows ({nt} found in the bars panel), {nc}/{N} coins; close differs from the features' by at most {dev:.1e}; "
            f"high and low present on {hl_ok:.4f} of the universe's bars ({time.time() - t0:.0f}s)")
        if not dev < 1e-5:
            raise RuntimeError(f"the bars panel's close differs from the features' by {dev:.2e}")
        R = {}

        def rnk(n):
            if n not in R:
                R[n] = M.rank_pct(np.asarray(X[n], float), uni)
            return R[n]
        for h in [h for t_, h in CELLS if t_ == tf]:
            key = f"{tf} {M.hname(tf, h)}"; sig = np.full(uni.shape, np.nan)
            for dstr, lst in picks[key].items():                                # protocol 11's signal (daily.py books)
                m = bday == int(dstr)
                if not m.any() or not lst:
                    continue
                vals = [s * M.combine(rnk(forms[i]["a"])[m], rnk(forms[i].get("b") or forms[i]["a"])[m], forms[i]["op"]) for i, s in lst]
                sig[m] = np.nanmean(np.stack(vals), axis=0)
            ip = PR.picks(demean_groups(M.rank_pct(sig, uni), vb)); ip[~trade] = -1; Wt = PR.targets(ip, N)
            target = PR.roll(np.cumsum(Wt, axis=0), h) / h
            v = p11[key]["variants"][f"N5_H{h}"]
            cell = {"protocol11_taker": {k: v[k] for k in ("pct_yr", "t", "months_positive", "gross_pct_yr", "cost_pct_yr", "maker_pct_yr")}, "runs": {}}
            for name, (spec, fbk) in PC["runs"].items():
                led, ex = simulate_event(Wt, h, tm, insts, close, B["high"], B["low"], ret, fund, np.zeros_like(close), np.full(N, FEE), np.full(N, SLIP),
                                         0, end, execution=spec, maker_fee=np.full(N, MFEE), bpd=bpd, fallback=take_to_enter(target, fbk[1]) if fbk else None)
                b = led.bars[led.bars["phase"] == "measure"]; bd = (b["time"].to_numpy() - 1) // DAY; kp = (bd >= T0 // DAY) & (bd < T1 // DAY)
                D = b[kp].groupby(bd[kp])[["gross", "fees", "slippage", "funding", "net", "turnover"]].sum(); D.index = pd.to_datetime(D.index * DAY)
                Q = np.zeros_like(close); ps = led.positions; ci = {c: j for j, c in enumerate(insts)}
                Q[np.searchsorted(tm, ps["time"].to_numpy()), ps["instrument"].map(ci).to_numpy()] = ps["weight"].to_numpy()
                lag = float(np.abs(target[:end - 1] - Q[1:end]).sum() / max(np.abs(target[:end - 1]).sum(), 1e-12))
                yr = lambda s: round(float(s.mean()) * 36500, 1)
                e = {**PR.summary(D.net), "gross_pct_yr": yr(D.gross), "fees_pct_yr": yr(D.fees), "slippage_pct_yr": yr(D.slippage), "funding_pct_yr": yr(D.funding),
                     "turnover_per_day": round(float(D.turnover.mean()), 3), "maker_fill_share": ex.get("maker_fill_share"), "taker_share": ex.get("taker_share"),
                     "lag_pct": round(lag * 100, 1), "cost_bps_per_unit": round(float(-(D.fees.sum() + D.slippage.sum()) / D.turnover.sum()) * 1e4, 2) if D.turnover.sum() > 0 else None}
                cell["runs"][name] = e
                log(f"{key} {name}: net {e['pct_yr']}%/yr t {e['t']} months {e['months_positive']} dd {e['maxdd_pct']}% | gross {e['gross_pct_yr']} fees {e['fees_pct_yr']} "
                    f"slippage {e['slippage_pct_yr']} funding {e['funding_pct_yr']} turnover {e['turnover_per_day']} | maker fills {e['maker_fill_share']} "
                    f"taker {e['taker_share']} lag {e['lag_pct']}% cost {e['cost_bps_per_unit']} bps/unit ({time.time() - t0:.0f}s)")
            if PC["judge"]:
                mk = cell["runs"][PC["judge"][0]]; mp_ = [int(x) for x in mk["months_positive"].split("/")]
                cell["works"] = bool(mk["pct_yr"] > 0 and (mk["t"] or 0) >= 2 and mp_[0] >= 0.6 * mp_[1] and cell["runs"][PC["judge"][1]]["pct_yr"] > 0)
            res["cells"][key] = cell; log(f"{key}: protocol 11 taker {cell['protocol11_taker']} works {cell.get('works')}")
        del X, R
    json.dump(res, open(os.path.join(out, PC["file"]), "w"), indent=1)
    log(f"MAKER DONE: {[k for k, c in res['cells'].items() if c.get('works')]} work ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], os.path.expanduser(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "13")
