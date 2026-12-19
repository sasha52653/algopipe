"""For each bar size and horizon: the 3 best distinct formulas by month IC t (near-copies: mean per-bar correlation
>= 0.5 over the month), with their month IC and their IC over the history window. Usage: month_top.py OUT"""
import os, sys, json, math
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
import mine as M, screen as S

out = os.path.expanduser(sys.argv[1]); K = 3
v = json.load(open(os.path.join(out, "validate.json"))); held = {(c["tf"], c["h"], c["a"], c.get("b"), c["op"]) for c in v["holds"]}
res = []
for tf in M.P["horizons"]:
    C = json.load(open(os.path.join(out, tf, "candidates.json")))["candidates"]; WT = M.win(tf)
    times = np.load(os.path.join(out, tf, "times.npy"))
    mrows = np.flatnonzero((times >= WT["month"][0]) & (times < WT["month"][1]))
    _, uni, X, Y, info = M.load(tf, out, mrows); R = {}
    st = int(M.P.get("validate", {}).get("stride", {}).get(tf, 1))
    hrows = np.flatnonzero((times >= WT["history"][0]) & (times < WT["history"][1]))[::st]
    _, uh, XH, YH, _ = M.load(tf, out, hrows); RH = {}
    for h in M.P["horizons"][tf]:
        cell = sorted([c for c in C if c["h"] == h], key=lambda c: -abs(c["month_t"])); got = []
        for c in cell:
            for n in (c["a"], c.get("b")):
                if n and n not in R:
                    R[n] = M.rank_pct(np.asarray(X[n], float), uni)
            f = M.combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]) * c["sign"]
            cor = [(M.mean_corr(f, g["_f"]), g) for g in got]; dup = max(cor, key=lambda x: x[0]) if cor else None
            if dup and dup[0] >= 0.5:
                dup[1]["copies"] += 1; continue
            if len(got) < K:
                got.append({**c, "_f": f, "copies": 0})
        for g in got:
            for n in (g["a"], g.get("b")):
                if n and n not in RH:
                    RH[n] = M.rank_pct(np.asarray(XH[n], float), uh)
            fh = M.combine(RH[g["a"]], RH.get(g.get("b"), RH[g["a"]]), g["op"]) * g["sign"]
            ic = S.ic_series(np.asarray(fh, float), np.asarray(YH[h], float), uh)

            ms = pd.Series(ic).groupby(pd.to_datetime(times[hrows]).to_period("M").astype(str)).mean().dropna()
            res.append({"tf": tf, "h": h, "horizon": M.hname(tf, h), "text": ("-(" + g["text"] + ")") if g["sign"] < 0 else g["text"],
                        "month_ic": round(g["sign"] * g["month_ic"], 4), "month_t": round(g["sign"] * g["month_t"], 2), "copies_in_top100": g["copies"],
                        "hist_ic": round(float(np.nanmean(ic)), 4), "hist_t": S.nw_t(ic, int(math.ceil((2 * h + 6) / st))),
                        "months_right": f"{int((ms > 0).sum())}/{len(ms)}", "held": (g["tf"], g["h"], g["a"], g.get("b"), g["op"]) in held})
        print(tf, M.hname(tf, h), "done", flush=True)
json.dump(res, open(os.path.join(out, "month_top.json"), "w"), indent=1)
for r in res:
    print("%-3s %-4s %-62s month IC %+.4f t %+6.2f (copies %3d) | history IC %+.4f t %+6.2f %s %s" % (
        r["tf"], r["horizon"], r["text"][:62], r["month_ic"], r["month_t"], r["copies_in_top100"], r["hist_ic"], r["hist_t"], r["months_right"], "HELD" if r["held"] else "failed"))
