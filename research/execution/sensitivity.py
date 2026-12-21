"""Execution study, a sensitivity OUTSIDE the protocol: written after the smoke test (25 days of the first half) showed that the
protocol's quote at arrival (last buyer- and seller-initiated trades) is about 3x wider than the 4h order-book snapshots. The
same simulation with a different quote: the mid at any time = the midpoint of the last trades of each side in the 5 minutes
before it when both exist and are not crossed, else the last trade, else the 4h close (at arrival) or the arrival mid (later);
the half spread is always the 4h snapshot's, as in the cost study. Not judged; reported beside the protocol's result.
Usage: sensitivity.py OUT_DIR   (writes sensitivity.json)"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulate as S


def mid_at(a, lo, hi, fallback):
    if a is None:
        return fallback, 1
    ask = S.last_in(a["tb"], a["pb"], lo, hi); bid = S.last_in(a["ts"], a["ps"], lo, hi)
    if np.isfinite(ask) and np.isfinite(bid) and ask > bid:
        return (ask + bid) / 2, 0
    last = S.last_in(a["t"], a["px"], lo, hi)
    return (last, 0) if np.isfinite(last) else (fallback, 1)


def one_order(a, T_ms, side, q, close, h, den):
    A = T_ms + S.ARR; r = {}
    mid, src = mid_at(a, T_ms - 1, A, close)
    r.update(quote_src=src, h_bps=h * 1e4, drift_bps=side * (mid - close) / close * 1e4)
    p_take = mid * (1 + side * h); L = mid * (1 - side * h)
    imp = lambda usd: usd / (2 * den) * 1e-4 if den > 0 and np.isfinite(den) else 0.0
    pc_at = {N: mid_at(a, A + N * S.MIN - S.LOOK, A + N * S.MIN, mid)[0] * (1 + side * h) for N in S.NS}
    if a is not None:
        if side > 0:
            tt, pp, uu = a["ts"], a["ps"], a["us"]; beyond_c = pp < L; beyond_o = pp <= L
        else:
            tt, pp, uu = a["tb"], a["pb"], a["ub"]; beyond_c = pp > L; beyond_o = pp >= L
        w = (tt > A) & (tt <= A + max(S.NS) * S.MIN)
    for C in S.SIZES:
        usd = q * C; k = int(C)
        r[f"is_TAKER_{k}"] = (side * (p_take - mid) / mid + S.FEE_T + imp(usd)) * 1e4
        for N in S.NS:
            pc = pc_at[N]; r[f"is_LATE{N}_{k}"] = (side * (pc - mid) / mid + S.FEE_T + imp(usd)) * 1e4
            for rule in S.RULES:
                f, ttf = 0.0, np.nan
                if a is not None:
                    m = w & (beyond_c if rule == "cons" else beyond_o) & (tt <= A + N * S.MIN)
                    if m.any():
                        cum = np.cumsum(uu[m]); f = min(1.0, cum[-1] / usd)
                        if f >= 1.0:
                            ttf = (tt[m][np.searchsorted(cum, usd)] - A) / S.MIN
                rest = 1.0 - f
                cost = f * (side * (L - mid) / mid + S.FEE_M) + rest * (side * (pc - mid) / mid + S.FEE_T + imp(rest * usd))
                r[f"is_P{N}_{rule}_{k}"] = cost * 1e4; r[f"f_P{N}_{rule}_{k}"] = f; r[f"ttf_P{N}_{rule}_{k}"] = ttf
    return r


def main(out):
    out = os.path.expanduser(out); S.one_order = one_order                 # the protocol's loop and summary, this quote
    s = S.simulate(out); days = pd.read_parquet(os.path.join(out, "days.parquet")); res = S.summary(s, days)
    res["note"] = ("OUTSIDE THE PROTOCOL: mid from the last trades of each side, half spread from the 4h snapshot; "
                   "the protocol's own result is execution.json")
    json.dump(res, open(os.path.join(out, "sensitivity.json"), "w"), indent=1, default=float); print(json.dumps(res["verdict"]), "SENSITIVITY DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
