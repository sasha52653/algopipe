"""Find in May 2026, trade in June 2026 (protocol7.json). Run after mine.py features (1h, 4h), search (1h, 4h) and validate:
  forward.py OUT  -> OUT/forward.json: the June IC of every candidate (split by whether it held over the 11 months before May),
                     and the picks and composites of each bar size and horizon, with books whose settings are chosen on May, traded in June."""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol7.json"))
import mine as M
import screen as S
P = M.P; log = M.log; TAKER = 10.4; K_PICKS = 4


def daily(x, day, m):
    return pd.Series(x[m]).groupby(day[m]).sum()


def summary(s):
    n = len(s)
    return {"total_pct": round(float(s.sum()) * 100, 2), "pct_yr": round(float(s.mean()) * 36500, 1),
            "t": round(float(s.mean() / s.std() * np.sqrt(n)), 2) if n > 2 and s.std() > 0 else None, "days": int(n)}


def book_runs(f, uni, vb, close, fund, mask, day, h):
    """Every variant's daily net after taker costs over the rows of mask (the book starts empty)."""
    from bt.strategy.expr import demean_groups
    dm = demean_groups(M.rank_pct(f, uni), vb); out = {}
    for N in (5, 10):
        for Hb in (h, 3 * h):
            g, fu, tr = M.top_bottom(dm, close, fund, mask, Hb, n=N)
            out[f"N{N}_H{Hb}"] = {"net": daily(g + fu - TAKER * 1e-4 * tr, day, mask), "gross": daily(g, day, mask), "funding": daily(fu, day, mask),
                                  "turnover": daily(tr, day, mask)}
    return out


def main(out):
    t0 = time.time(); v = json.load(open(os.path.join(out, "validate.json"))); held = {(c["tf"], c["h"], c["a"], c.get("b"), c["op"]) for c in v["holds"]}
    cells, strategies = [], []
    for tf in P["horizons"]:
        C = json.load(open(os.path.join(out, tf, "candidates.json")))["candidates"]; WT = M.win(tf); d = os.path.join(out, tf)
        times = np.load(f"{d}/times.npy"); idx = np.flatnonzero((times >= WT["month"][0]) & (times < WT["test"][1])); rows = slice(int(idx[0]), int(idx[-1]) + 1)
        tm, uni, X, Y, info = M.load(tf, out, rows)
        may = (tm >= WT["month"][0]) & (tm < WT["month"][1]); jun = (tm >= WT["test"][0]) & (tm < WT["test"][1])
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float); fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); day = pd.to_datetime(tm - 1, unit="ns").floor("D").to_numpy(); R = {}

        def formula(c):
            for n in (c["a"], c.get("b")):
                if n and n not in R:
                    R[n] = M.rank_pct(np.asarray(X[n], float), uni)
            return M.combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]) * c["sign"]

        for h in P["horizons"][tf]:
            cell = sorted([c for c in C if c["h"] == h], key=lambda c: -abs(c["month_t"])); y = np.asarray(Y[h], float); rows_out, picks = [], []
            for c in cell:
                f = formula(c); ic = S.ic_series(f[jun], y[jun], uni[jun])
                r = {"text": ("-(" + c["text"] + ")") if c["sign"] < 0 else c["text"], "may_ic": round(c["sign"] * c["month_ic"], 4), "may_t": round(c["sign"] * c["month_t"], 2),
                     "june_ic": round(float(np.nanmean(ic)), 4), "june_t": S.nw_t(ic, 2 * h + 6), "held_history": (tf, h, c["a"], c.get("b"), c["op"]) in held}
                rows_out.append(r)
                cor = [M.mean_corr(f[may], p["_f"][may]) for p in picks]
                if len(picks) < K_PICKS and (not cor or max(cor) < 0.5):
                    picks.append({**r, "_f": f, "copies": 0})
                elif cor and max(cor) >= 0.5:
                    picks[int(np.argmax(cor))]["copies"] += 1
            J = pd.DataFrame(rows_out); J["june_t"] = pd.to_numeric(J["june_t"], errors="coerce"); hz = M.hname(tf, h)
            grp = lambda q: {"n": int(len(q)), "june_ic_mean": round(float(q.june_ic.mean()), 4) if len(q) else None, "share_positive": round(float((q.june_ic > 0).mean()), 2) if len(q) else None,
                             "june_t_ge_2": int((q.june_t >= 2).sum()), "june_t_le_-2": int((q.june_t <= -2).sum())}
            cells.append({"tf": tf, "h": h, "horizon": hz, "all": grp(J), "held_history": grp(J[J.held_history]), "not_held": grp(J[~J.held_history]),
                          "top10_by_may": grp(J.head(10)), "candidates": rows_out})
            comp = np.nanmean(np.stack([p["_f"] for p in picks]), axis=0) if picks else None
            for name, f, meta in [(f"pick{i + 1}", p["_f"], {k: p[k] for k in ("text", "may_ic", "may_t", "june_ic", "june_t", "held_history", "copies")}) for i, p in enumerate(picks)] + \
                                 ([("composite", comp, {"text": " + ".join(p["text"] for p in picks)})] if comp is not None else []):
                vm = book_runs(f, uni, vb, close, fund, may, day, h)
                best = max(vm, key=lambda k: float(vm[k]["net"].mean())); N, Hb = int(best.split("_")[0][1:]), int(best.split("_")[1][1:])
                vj = book_runs(f, uni, vb, close, fund, jun, day, h)[best]
                tr = float(vj["turnover"].sum()); be = float((vj["gross"].sum() + vj["funding"].sum()) / tr) * 1e4 if tr > 0 else None
                strategies.append({"tf": tf, "h": h, "horizon": hz, "name": name, **meta, "variant": best, "may": summary(vm[best]["net"]),
                                   "may_all_variants": {k: summary(x["net"]) for k, x in vm.items()}, "june": summary(vj["net"]),
                                   "june_gross_pct": round(float(vj["gross"].sum()) * 100, 2), "june_funding_pct": round(float(vj["funding"].sum()) * 100, 2),
                                   "june_breakeven_bps": round(be, 2) if be is not None else None})
            log(f"{tf} {hz}: June IC of May's top 100: {cells[-1]['all']} | held {cells[-1]['held_history']} | not held {cells[-1]['not_held']} ({time.time() - t0:.0f}s)")
        del X, Y, R
    top = sorted(strategies, key=lambda s: -s["may"]["pct_yr"])[:10]
    verdict = {"top10_june_mean_total_pct": round(float(np.mean([s["june"]["total_pct"] for s in top])), 2), "top10_positive_in_june": int(sum(s["june"]["total_pct"] > 0 for s in top))}
    verdict["works"] = bool(verdict["top10_june_mean_total_pct"] > 0 and verdict["top10_positive_in_june"] >= 6)
    json.dump({"cells": cells, "strategies": strategies, "top10": top, "verdict": verdict}, open(os.path.join(out, "forward.json"), "w"), indent=1)
    log(f"FORWARD DONE: {len(strategies)} strategies; top 10 by May: {verdict}")


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
