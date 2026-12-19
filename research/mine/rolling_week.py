"""Find in one month, trade only the first week after (protocol9.json), on protocol 8's saved pairs (nothing is searched again).
  rolling_week.py OUT -> OUT/rolling_week.json"""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol9.json"))
import mine as M
import screen as S
import forward as FW
P = M.P; log = M.log; K_PICKS = 4; CLOSE_PCT = 0.104; WEEK = 7 * 86400 * 10**9
ts = lambda s: pd.Timestamp(s).value


def one_variant(f, uni, vb, close, fund, mask, day, variant):
    """The chosen variant's daily net after taker costs over the rows of mask (the book starts empty), as forward.book_runs computes it."""
    from bt.strategy.expr import demean_groups
    N, Hb = int(variant.split("_")[0][1:]), int(variant.split("_")[1][1:])
    g, fu, tr = M.top_bottom(demean_groups(M.rank_pct(f, uni), vb), close, fund, mask, Hb, n=N)
    return FW.daily(g + fu - FW.TAKER * 1e-4 * tr, day, mask)


def pair_weeks(out, rec):
    pr = rec["pair"]; sw = (ts(pr["search"][0]), ts(pr["search"][1])); tw = (ts(pr["test"][0]), ts(pr["test"][1])); strategies, icw = [], []
    for tf in P["horizons"]:
        cands = rec["bars"][tf]["candidates"]; d = os.path.join(out, tf); times = np.load(f"{d}/times.npy")
        idx = np.flatnonzero((times >= sw[0]) & (times < tw[1])); rows = slice(int(idx[0]), int(idx[-1]) + 1)
        tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0)
        srch = (tm >= sw[0]) & (tm < sw[1]); test = (tm >= tw[0]) & (tm < tw[1]); wk = np.minimum((tm - tw[0]) // WEEK + 1, 4)
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float); fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); day = pd.to_datetime(tm - 1, unit="ns").floor("D").to_numpy(); R = {}

        def formula(c):
            for n in (c["a"], c.get("b")):
                if n and n not in R:
                    R[n] = M.rank_pct(np.asarray(X[n], float), uni)
            return M.combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]) * c["sign"]

        for h in P["horizons"][tf]:
            cell = sorted([c for c in cands if c["h"] == h], key=lambda c: -abs(c["month_t"])); y = np.asarray(Y[h], float); F = {}
            for i, c in enumerate(cell):
                F[i] = formula(c); ic = S.ic_series(F[i][test], y[test], uni[test]); w = wk[test]
                icw.append({"tf": tf, "h": h, "held": c["held"], "w1": float(np.nanmean(ic[w == 1])) if np.isfinite(ic[w == 1]).any() else None,
                            "w234": float(np.nanmean(ic[w > 1])) if np.isfinite(ic[w > 1]).any() else None})
            for sname, pool in (("ALL", list(range(len(cell)))), ("HELD", [i for i, c in enumerate(cell) if c["held"]])):
                picks = []
                for i in pool:
                    cor = [M.mean_corr(F[i][srch], F[j][srch]) for j in picks]
                    if not cor or max(cor) < 0.5:
                        picks.append(i)
                    if len(picks) == K_PICKS:
                        break
                items = [(f"pick{k + 1}", F[i]) for k, i in enumerate(picks)] + ([("composite", np.nanmean(np.stack([F[i] for i in picks]), axis=0))] if picks else [])
                for name, f in items:
                    vs = FW.book_runs(f, uni, vb, close, fund, srch, day, h); best = max(vs, key=lambda k: float(vs[k]["net"].mean()))
                    net = one_variant(f, uni, vb, close, fund, test, day, best)
                    wkd = np.minimum((pd.to_datetime(net.index) - pd.Timestamp(pr["test"][0])).days // 7 + 1, 4)
                    weeks = {int(k): round(float(net[wkd == k].sum()) * 100, 3) for k in (1, 2, 3, 4) if (wkd == k).any()}
                    dd = (pd.to_datetime(net.index) - pd.Timestamp(pr["test"][0])).days + 1; Hb = int(best.split("_")[1][1:])
                    days = {int(k): round(float(net[dd == k].sum()) * 100, 4) for k in range(1, 8) if (dd == k).any()}
                    built = min(1.0, (1440 // M.BAR_MIN[tf]) / Hb)
                    strategies.append({"set": sname, "tf": tf, "h": h, "horizon": M.hname(tf, h), "name": name, "variant": best,
                                       "search_pct_yr": FW.summary(vs[best]["net"])["pct_yr"], "next_total_pct": round(float(net.sum()) * 100, 3), "weeks_pct": weeks,
                                       "week1_only_pct": round(weeks.get(1, 0.0) - CLOSE_PCT, 3), "days_pct": days, "built_day1": round(built, 3),
                                       "day1_only_pct": round(days.get(1, 0.0) - CLOSE_PCT * built, 4)})
    return strategies, icw


def main(out):
    od = os.path.join(out, "rolling"); t0 = time.time(); pairs, icall = [], []
    for f in sorted(os.listdir(od)):
        if not f.startswith("pair_"):
            continue
        rec = json.load(open(os.path.join(od, f))); strat, icw = pair_weeks(out, rec); icall += icw; row = {"search": rec["pair"]["search"][0][:7]}
        for sname in ("ALL", "HELD"):
            top = sorted([x for x in strat if x["set"] == sname], key=lambda x: -x["search_pct_yr"])[:10]
            row[sname] = {"week1_only": round(float(np.mean([x["week1_only_pct"] for x in top])), 3),
                          "weeks": {k: round(float(np.mean([x["weeks_pct"].get(k, 0.0) for x in top])), 3) for k in (1, 2, 3, 4)},
                          "next_total": round(float(np.mean([x["next_total_pct"] for x in top])), 3), "week1_positive": int(sum(x["week1_only_pct"] > 0 for x in top))}
        row["by_cell"] = {}
        for x in strat:
            row["by_cell"].setdefault(f"{x['set']} {x['tf']} {x['horizon']}", []).append(x["week1_only_pct"])
        pairs.append(row); log(f"{row['search']}: ALL {row['ALL']} | HELD {row['HELD']} ({time.time() - t0:.0f}s)")
    res = {"pairs": pairs, "sets": {}}
    for sname in ("ALL", "HELD"):
        v = np.array([p[sname]["week1_only"] for p in pairs]); t = float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))) if v.std(ddof=1) > 0 else None
        res["sets"][sname] = {"week1_only_mean_pct": round(float(v.mean()), 3), "t": round(t, 2) if t is not None else None, "share_positive": round(float((v > 0).mean()), 2),
                              "weeks_mean_pct": {k: round(float(np.mean([p[sname]["weeks"][k] for p in pairs])), 3) for k in (1, 2, 3, 4)},
                              "works": bool((v > 0).mean() >= 0.6 and v.mean() > 0 and (t or 0) >= 2)}
    cells = {}
    for p in pairs:
        for k, v in p["by_cell"].items():
            cells.setdefault(k, []).extend(v)
    res["by_cell_week1_only"] = {k: {"n": len(v), "mean_pct": round(float(np.mean(v)), 3), "share_positive": round(float(np.mean(np.array(v) > 0)), 2)} for k, v in sorted(cells.items())}
    I = pd.DataFrame(icall)
    res["ic_by_week"] = {f"{tf} {M.hname(tf, h)}": {"w1": round(float(g.w1.mean()), 4), "w234": round(float(g.w234.mean()), 4),
                                                    "w1_share_positive": round(float((g.w1 > 0).mean()), 2), "w234_share_positive": round(float((g.w234 > 0).mean()), 2)}
                         for (tf, h), g in I.groupby(["tf", "h"])}
    json.dump(res, open(os.path.join(out, "rolling_week.json"), "w"), indent=1); log(f"WEEK DONE: {res['sets']}")


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
