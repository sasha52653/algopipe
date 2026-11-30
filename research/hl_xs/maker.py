"""Residual reversal (strat4 test 3) with maker execution on 4h bars. Spec: out/maker_spec.json (frozen before running).
Limit orders at the decision close +- c*sigma; fill only if the next 4h bar trades through the price by eps; unfilled orders
are re-posted next bar; optional taker fallback after m unfilled bars.
  python3 maker.py check | run   -> out/results_maker.json
"""
import json, sys, time
import numpy as np, pandas as pd
import neutral as N, blong as L, strat4 as T

DAYB = 6
TAKER = 7.5e-4


def msim(P, tau, a0, a1, H, Fd, mode="maker", c=0.25, eps=5e-4, fee_m=2e-4, fb_m=None):
    """tau: target weights (T x N). Returns per-bar net from a0+H to a1-1 and component totals."""
    cols = np.nonzero(np.abs(tau[a0:a1]).sum(axis=0) > 0)[0]
    tau = tau[:, cols]; C = P.close.values[:, cols]; Hh = P.high.values[:, cols]; Lw = P.low.values[:, cols]
    r = np.nan_to_num(P.ret.values[:, cols]); sig = P.sigma.values[:, cols]; F = np.nan_to_num(Fd[:, cols])
    n = len(cols); q = np.zeros(n); age = np.zeros(n); tiny = 1e-7
    out = np.zeros(a1 - a0); comp = dict(hold=0.0, exec_edge=0.0, fees=0.0, taker=0.0, fund=0.0, req=0.0, filled_maker=0.0, filled_taker=0.0)
    for t in range(a0, a1 - 1):
        d = tau[t] - q; want = np.abs(d) > tiny
        hold = (q * r[t + 1]).sum()
        if mode == "taker":
            dt = np.where(want, d, 0.0); tk = (dt * r[t + 1]).sum() - TAKER * np.abs(dt).sum(); dm = np.zeros(n); edge = fee = 0.0
        else:
            # taker fallback is decided at the close of bar t from what is already known (orders unfilled in earlier bars)
            go = want & (age >= fb_m) & np.isfinite(C[t]) if fb_m is not None else np.zeros(n, bool)
            dt = np.where(go, d, 0.0); tk = (dt * r[t + 1]).sum() - TAKER * np.abs(dt).sum()
            post = want & ~go
            if mode == "close_fill":                                  # upper bound: every order fills at the close, maker fee
                dm = np.where(post, d, 0.0); edge = (dm * r[t + 1]).sum(); fill = post
            else:
                ok = np.isfinite(C[t]) & np.isfinite(sig[t]) & np.isfinite(C[t + 1]) & np.isfinite(Lw[t + 1]) & np.isfinite(Hh[t + 1])
                lb = C[t] * (1 - c * sig[t]); ls = C[t] * (1 + c * sig[t])
                fb = post & ok & (d > 0) & (Lw[t + 1] <= lb * (1 - eps))
                fs = post & ok & (d < 0) & (Hh[t + 1] >= ls * (1 + eps))
                fill = fb | fs; px = np.where(fb, lb, ls)
                dm = np.where(fill, d, 0.0)
                edge = np.where(fill, dm * (C[t + 1] / np.where(fill, px, 1.0) - 1), 0.0).sum()
            fee = fee_m * np.abs(dm).sum()
            age = np.where(post & ~fill, age + 1, 0.0)                # learned only after bar t+1; used from the next decision on
        q = q + dm + dt
        fu = -(q * F[t + 1]).sum()
        out[t + 1 - a0] = hold + edge - fee + tk + fu
        if t + 1 >= a0 + H:
            comp["hold"] += hold; comp["exec_edge"] += edge; comp["fees"] -= fee; comp["taker"] += tk; comp["fund"] += fu
            comp["req"] += np.abs(d[want]).sum(); comp["filled_maker"] += np.abs(dm).sum(); comp["filled_taker"] += np.abs(dt).sum()
    nf = out[H:]
    y = len(nf) / (DAYB * 365); eq = np.cumsum(nf); d_ = N.day(nf, DAYB)
    res = {"net": round(nf.sum() / y * 100, 1), "sharpe": round(float(nf.mean() / nf.std() * np.sqrt(DAYB * 365)), 2) if nf.std() > 0 else 0.0,
           "maxdd": round(float((np.maximum.accumulate(eq) - eq).max() * 100), 1), "worst_day": round(float(d_.min() * 100), 1)}
    for k in ("hold", "exec_edge", "fees", "taker", "fund"):
        res[k] = round(comp[k] / y * 100, 1)
    res["fill_share_maker"] = round(comp["filled_maker"] / max(comp["req"], 1e-12), 3)
    res["share_traded_taker"] = round(comp["filled_taker"] / max(comp["filled_maker"] + comp["filled_taker"], 1e-12), 3)
    res["turn_day"] = round((comp["filled_maker"] + comp["filled_taker"]) / (len(nf) / DAYB), 2)
    return res, nf, a0 + H


def cmd_check():
    for name, P, Fd, a0, a1, model, _ in T.windows():
        sg = T.reversal_signal(P, 1); Wt = N.book_top5(P, sg)
        for H in (3, 12):
            ref, _, _ = T.run(P, Wt, H, a0, a1, Fd)
            t0 = time.time(); mine, _, _ = msim(P, N.overlap(Wt, H), a0, a1, H, Fd, mode="taker")
            print(name, "H", H, "existing", ref["net"], ref["sharpe"], "| new taker", mine["net"], mine["sharpe"], round(time.time() - t0, 1), "s", flush=True)
            t0 = time.time(); mk, _, _ = msim(P, N.overlap(Wt, H), a0, a1, H, Fd, mode="maker", c=0.25)
            print("   maker c0.25", json.dumps(mk), round(time.time() - t0, 1), "s", flush=True)
        break


def cmd_run():
    res = {}; sel = None
    for name, P, Fd, a0, a1, model, _ in T.windows():
        print("==", name, flush=True)
        ref, refnf, _ = T.run(P, N.book_top5(P, N.bucket_demean(P, model)), L.H, a0, a1, Fd); refd = (refnf, a0 + L.H)
        r = {"model_top5": ref}
        sigs = {}
        def book(k, bk):
            if (k, bk) not in sigs:
                sg = T.reversal_signal(P, k); sigs[(k, bk)] = N.book_top5(P, sg) if bk == "top5" else N.book_bucketed(P, sg)
            return sigs[(k, bk)]
        if name == "binance_2021_2024":
            grid = {}
            for k in (1, 3, 6):
                for bk in ("top5", "neutral"):
                    for H in (3, 6, 12):
                        tau = N.overlap(book(k, bk), H)
                        grid[f"k{k}_H{H}_{bk}_taker"], _, _ = msim(P, tau, a0, a1, H, Fd, mode="taker")
                        for c in (0.1, 0.25, 0.5):
                            for fb in (None, 2):
                                key = f"k{k}_H{H}_{bk}_c{c}_fb{fb or 'none'}"
                                grid[key], _, _ = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb)
                                print(" ", key, grid[key]["net"], grid[key]["sharpe"], grid[key]["fill_share_maker"], flush=True)
            mk = {k: v for k, v in grid.items() if not k.endswith("taker") and v["net"] > 0}
            sel = max(mk, key=lambda k: mk[k]["sharpe"]) if mk else None
            r["dev_grid"] = grid; res["selected"] = sel; print("SELECTED", sel, flush=True)
        if sel:
            p = sel.split("_"); k, H, bk, c = int(p[0][1:]), int(p[1][1:]), p[2], float(p[3][1:]); fb = None if p[4] == "fbnone" else int(p[4][2:])
            tau = N.overlap(book(k, bk), H)
            base, nf, st = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb); base["corr_with_model_top5"] = T.corr_daily((nf, st), refd)
            q = pd.Series(nf, index=P.idx[st:st + len(nf)]); base["by_year_net"] = (q.groupby(q.index.year).sum() * 100).round(1).to_dict()
            r["selected"] = base
            r["eps0"], _, _ = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb, eps=0.0)
            r["eps20"], _, _ = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb, eps=2e-3)
            r["fee0"], _, _ = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb, fee_m=0.0)
            r["fee4"], _, _ = msim(P, tau, a0, a1, H, Fd, c=c, fb_m=fb, fee_m=4e-4)
            r["taker_same_signal"], _, _ = msim(P, tau, a0, a1, H, Fd, mode="taker")
            r["upper_bound_close_fill"], _, _ = msim(P, tau, a0, a1, H, Fd, mode="close_fill")
            for kk in ("selected", "eps0", "eps20", "fee0", "fee4", "taker_same_signal", "upper_bound_close_fill"):
                print(" ", kk, json.dumps({a: b for a, b in r[kk].items() if a != "by_year_net"}), flush=True)
        res[name] = r
    ws = [res.get(w, {}) for w in ("binance_2024_2026", "hyperliquid_2025_2026")]
    res["pass"] = bool(sel and all(w["selected"]["net"] > 0 and w["selected"]["sharpe"] >= 1 and w["eps20"]["net"] > 0 for w in ws))
    json.dump(res, open("out/results_maker.json", "w"), indent=1); print("PASS", res["pass"], flush=True)


if __name__ == "__main__":
    {"check": cmd_check, "run": cmd_run}[sys.argv[1]]()
