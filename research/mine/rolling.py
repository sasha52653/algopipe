"""Find in one month, trade the next (protocol8.json): 17 pairs from July 2025 to November 2026.
Run after `mine.py features CFG 1h|4h OUT` (one panel per bar size for the whole span):
  rolling.py OUT          every pair in turn (search, history check, next month), saved as it goes -> OUT/rolling/pair_<month>.json
  rolling.py OUT summary  the aggregate over the pairs -> OUT/rolling.json"""
import itertools, json, math, os, sys, time
from statistics import NormalDist
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol8.json"))
import mine as M
import screen as S
import forward as FW
P = M.P; log = M.log; TAKER = 10.4; NS_MIN = 60_000_000_000; K_PICKS = 4; BAR_HIST = 3.26
ts = lambda s: pd.Timestamp(s).value


def search_month(tf, out, sw, test0):
    times = np.load(os.path.join(out, tf, "times.npy")); rows = np.flatnonzero((times >= sw[0]) & (times < sw[1]))
    tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0)
    names = [b["name"] for b in info if np.isfinite(np.where(uni, np.asarray(X[b["name"]], float), np.nan)).sum() >= 0.5 * uni.sum()]
    Y = {h: np.where((tm + h * M.BAR_MIN[tf] * NS_MIN)[:, None] > test0, np.nan, np.asarray(y, float)) for h, y in Y.items()}
    R = {n: M.rank_pct(np.asarray(X[n], float), uni) for n in names}
    YR = {h: S.rk(y, uni & np.isfinite(y)) for h, y in Y.items()}
    forms = [{"a": n, "op": "one"} for n in names] + [{"a": a, "b": b, "op": op} for a, b in itertools.combinations(names, 2) for op in M.OPS]
    res = {h: [] for h in Y}
    for k, f in enumerate(forms):
        rx = pd.DataFrame(M.combine(R[f["a"]], R.get(f.get("b"), R[f["a"]]), f["op"])).rank(axis=1).to_numpy()
        for h, yr in YR.items():
            both = np.isfinite(rx) & np.isfinite(yr)
            ic = S.rowcorr(np.where(both, rx, np.nan), np.where(both, yr, np.nan)); ic[both.sum(1) < S.MIN_COINS] = np.nan
            t = S.nw_t(ic, 2 * h + 6)
            if t is not None:
                res[h].append((abs(t), t, float(np.nanmean(ic)), k))
    n_tests = sum(len(v) for v in res.values()); bar = NormalDist().inv_cdf(1 - 1 / (2 * n_tests + 1)); cands, beyond = [], {}
    for h, v in res.items():
        v.sort(reverse=True); beyond[h] = sum(1 for x in v if x[0] >= bar)
        for a_t, t, m, k in v[:100]:
            cands.append({**forms[k], "tf": tf, "h": h, "sign": 1 if t > 0 else -1, "month_ic": round(m, 4), "month_t": round(t, 2), "text": M.text(forms[k])})
    return {"inputs": len(names), "formulas": len(forms), "tests": n_tests, "bar": round(bar, 2), "beyond_bar": beyond, "candidates": cands}


def history_check(tf, out, cands, hw):
    times = np.load(os.path.join(out, tf, "times.npy")); rows = np.flatnonzero((times >= hw[0]) & (times < hw[1]))
    tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0); R = {}; mon = pd.to_datetime(tm).to_period("M").astype(str)
    for c in cands:
        for n in (c["a"], c.get("b")):
            if n and n not in R:
                R[n] = M.rank_pct(np.asarray(X[n], float), uni)
        ic = S.ic_series(np.asarray(M.combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]), float), np.asarray(Y[c["h"]], float), uni) * c["sign"]
        ms = pd.Series(ic).groupby(mon).mean().dropna(); t = S.nw_t(ic, 2 * c["h"] + 6)
        c.update(hist_ic=round(float(np.nanmean(ic)), 4) if np.isfinite(ic).any() else None, hist_t=t, hist_months=int(len(ms)), hist_right=int((ms > 0).sum()))
        c["held"] = bool(t is not None and t >= BAR_HIST and len(ms) and c["hist_right"] >= 0.6 * len(ms))


def next_month(tf, out, cands, sw, tw):
    d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); idx = np.flatnonzero((times >= sw[0]) & (times < tw[1])); rows = slice(int(idx[0]), int(idx[-1]) + 1)
    tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0)
    srch = (tm >= sw[0]) & (tm < sw[1]); test = (tm >= tw[0]) & (tm < tw[1])
    close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float); fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
    vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); day = pd.to_datetime(tm - 1, unit="ns").floor("D").to_numpy(); R = {}

    def formula(c):
        for n in (c["a"], c.get("b")):
            if n and n not in R:
                R[n] = M.rank_pct(np.asarray(X[n], float), uni)
        return M.combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]) * c["sign"]

    cells, strategies = [], []
    for h in P["horizons"][tf]:
        cell = sorted([c for c in cands if c["h"] == h], key=lambda c: -abs(c["month_t"])); y = np.asarray(Y[h], float); F = {}
        for i, c in enumerate(cell):
            F[i] = formula(c); ic = S.ic_series(F[i][test], y[test], uni[test]); c["next_ic"] = round(float(np.nanmean(ic)), 4) if np.isfinite(ic).any() else None
        J = pd.DataFrame([{"held": c["held"], "ic": c["next_ic"]} for c in cell]).dropna()
        g = lambda q: {"n": int(len(q)), "share_positive": round(float((q.ic > 0).mean()), 3) if len(q) else None, "mean_ic": round(float(q.ic.mean()), 4) if len(q) else None}
        cells.append({"tf": tf, "h": h, "horizon": M.hname(tf, h), "all": g(J), "held": g(J[J.held]), "not_held": g(J[~J.held])})
        for sname, pool in (("ALL", list(range(len(cell)))), ("HELD", [i for i, c in enumerate(cell) if c["held"]])):
            picks = []
            for i in pool:
                cor = [M.mean_corr(F[i][srch], F[j][srch]) for j in picks]
                if not cor or max(cor) < 0.5:
                    picks.append(i)
                if len(picks) == K_PICKS:
                    break
            items = [(f"pick{k + 1}", F[i], cell[i]) for k, i in enumerate(picks)]
            if picks:
                items.append(("composite", np.nanmean(np.stack([F[i] for i in picks]), axis=0), None))
            for name, f, c in items:
                vs = FW.book_runs(f, uni, vb, close, fund, srch, day, h); best = max(vs, key=lambda k: float(vs[k]["net"].mean()))
                vt = FW.book_runs(f, uni, vb, close, fund, test, day, h)[best]; tr = float(vt["turnover"].sum())
                strategies.append({"set": sname, "tf": tf, "h": h, "horizon": M.hname(tf, h), "name": name, "text": c["text"] if c else None, "sign": c["sign"] if c else None,
                                   "held": c["held"] if c else None, "variant": best, "search": FW.summary(vs[best]["net"]), "next": FW.summary(vt["net"]),
                                   "next_gross_pct": round(float(vt["gross"].sum()) * 100, 2),
                                   "next_breakeven_bps": round(float((vt["gross"].sum() + vt["funding"].sum()) / tr) * 1e4, 2) if tr > 0 else None})
    return cells, strategies


def run(out):
    od = os.path.join(out, "rolling"); os.makedirs(od, exist_ok=True); t0 = time.time()
    for pr in P["pairs"]:
        tag = pr["search"][0][:7]; f = os.path.join(od, f"pair_{tag}.json")
        if os.path.exists(f):
            log(f"{tag}: done already"); continue
        sw, tw, hw = [tuple(ts(x) for x in pr[k]) for k in ("search", "test", "history")]; rec = {"pair": pr, "bars": {}}
        for tf in P["horizons"]:
            s = search_month(tf, out, sw, tw[0]); history_check(tf, out, s["candidates"], hw); cells, strat = next_month(tf, out, s["candidates"], sw, tw)
            rec["bars"][tf] = {k: s[k] for k in ("inputs", "formulas", "tests", "bar", "beyond_bar")} | {"held": sum(c["held"] for c in s["candidates"]), "cells": cells,
                                                                                                     "strategies": strat, "candidates": s["candidates"]}
            log(f"{tag} {tf}: {s['inputs']} inputs, beyond the month's bar {s['beyond_bar']}, held {rec['bars'][tf]['held']} of {len(s['candidates'])} ({time.time() - t0:.0f}s)")
        for sname in ("ALL", "HELD"):
            S_ = [x for tf in rec["bars"] for x in rec["bars"][tf]["strategies"] if x["set"] == sname]
            top = sorted(S_, key=lambda x: -x["search"]["pct_yr"])[:10]
            rec[f"top10_{sname}"] = {"n": len(top), "search_mean_total_pct": round(float(np.mean([x["search"]["total_pct"] for x in top])), 2) if top else None,
                                    "next_mean_total_pct": round(float(np.mean([x["next"]["total_pct"] for x in top])), 2) if top else None,
                                    "next_positive": int(sum(x["next"]["total_pct"] > 0 for x in top))}
        json.dump(rec, open(f, "w")); log(f"PAIR {tag}: ALL {rec['top10_ALL']} | HELD {rec['top10_HELD']} ({time.time() - t0:.0f}s)")
    summary(out)


def summary(out):
    od = os.path.join(out, "rolling"); recs = [json.load(open(os.path.join(od, f))) for f in sorted(os.listdir(od)) if f.startswith("pair_")]; res = {"pairs": len(recs), "sets": {}}
    for sname in ("ALL", "HELD"):
        v = np.array([r[f"top10_{sname}"]["next_mean_total_pct"] for r in recs if r[f"top10_{sname}"]["next_mean_total_pct"] is not None], float)
        s_ = np.array([r[f"top10_{sname}"]["search_mean_total_pct"] for r in recs if r[f"top10_{sname}"]["search_mean_total_pct"] is not None], float)
        t = float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))) if len(v) > 2 and v.std(ddof=1) > 0 else None
        res["sets"][sname] = {"months": int(len(v)), "next_by_month": [round(x, 2) for x in v], "search_by_month": [round(x, 2) for x in s_],
                              "next_mean_pct": round(float(v.mean()), 2) if len(v) else None, "next_t": round(t, 2) if t is not None else None,
                              "share_months_positive": round(float((v > 0).mean()), 2) if len(v) else None,
                              "works": bool(len(v) and (v > 0).mean() >= 0.6 and v.mean() > 0 and (t or 0) >= 2)}
    cells = {}
    for r in recs:
        for tf in r["bars"]:
            for c in r["bars"][tf]["cells"]:
                k = f"{tf} {c['horizon']}"; a = cells.setdefault(k, {"all": [], "held": [], "not_held": [], "ALL_composite_next": [], "HELD_composite_next": []})
                for g in ("all", "held", "not_held"):
                    if c[g]["n"]:
                        a[g].append((c[g]["share_positive"], c[g]["mean_ic"], c[g]["n"]))
            for x in r["bars"][tf]["strategies"]:
                if x["name"] == "composite":
                    cells[f"{tf} {x['horizon']}"][f"{x['set']}_composite_next"].append(x["next"]["total_pct"])
    res["cells"] = {k: {g: {"months": len(a[g]), "share_positive": round(float(np.mean([x[0] for x in a[g]])), 2) if a[g] else None,
                            "mean_ic": round(float(np.mean([x[1] for x in a[g]])), 4) if a[g] else None} for g in ("all", "held", "not_held")} |
                    {g: {"months": len(a[g]), "mean_total_pct": round(float(np.mean(a[g])), 2) if a[g] else None, "positive": int(sum(x > 0 for x in a[g]))}
                     for g in ("ALL_composite_next", "HELD_composite_next")} for k, a in cells.items()}
    json.dump(res, open(os.path.join(out, "rolling.json"), "w"), indent=1); log(f"ROLLING SUMMARY: {res['sets']}")


if __name__ == "__main__":
    o = os.path.expanduser(sys.argv[1])
    summary(o) if len(sys.argv) > 2 and sys.argv[2] == "summary" else run(o)
