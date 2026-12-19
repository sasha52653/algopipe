"""Re-pick formulas every day on the last 30 days, trade the next day (protocol11.json). Uses protocol 8's features (OUT = mine8).
  daily.py ics TF OUT     every formula's daily IC sums and counts per horizon -> OUT/daily/ic_TF.npz, forms_TF.json
  daily.py select OUT     each trading day's 5 formulas per bar size and horizon -> OUT/daily/picks.json
  daily.py books OUT      the continuous books on the daily signals -> OUT/daily.json"""
import itertools, json, math, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol11.json"))
import mine as M
import screen as S
P = M.P; log = M.log; DAY = 86400 * 10**9; TAKER, MAKER = 10.4, 1.5; K = 5; WINDOW = 30; MIN_DAYS = 20
IC0, IC1 = pd.Timestamp("2025-06-15").value, pd.Timestamp("2026-12-16").value
T0, T1 = pd.Timestamp("2025-08-01").value, pd.Timestamp("2026-12-16").value          # trading days 1 Aug 2025 .. 15 Dec 2026


def ics(tf, out):
    t0 = time.time(); od = os.path.join(out, "daily"); os.makedirs(od, exist_ok=True)
    times = np.load(os.path.join(out, tf, "times.npy")); rows = np.flatnonzero((times > IC0) & (times <= IC1))   # bars closing in (day0, last day]
    tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0); names = [b["name"] for b in info]
    R = {n: M.rank_pct(np.asarray(X[n], float), uni) for n in names}; H = P["horizons"][tf]
    YR = [S.rk(np.asarray(Y[h], float), uni & np.isfinite(np.asarray(Y[h], float))) for h in H]
    day = ((tm - 1) // DAY - IC0 // DAY).astype(int); nd = int(day.max()) + 1
    forms = [{"a": n, "op": "one"} for n in names] + [{"a": a, "b": b, "op": op} for a, b in itertools.combinations(names, 2) for op in M.OPS]
    Ds = np.zeros((len(forms), len(H), nd), np.float32); Dc = np.zeros((len(forms), len(H), nd), np.int16)
    log(f"{tf}: {len(names)} inputs, {len(forms)} formulas, {len(H)} horizons, {len(tm)} bars, {nd} days")
    for k, f in enumerate(forms):
        rx = pd.DataFrame(M.combine(R[f["a"]], R.get(f.get("b"), R[f["a"]]), f["op"])).rank(axis=1).to_numpy()
        for j, yr in enumerate(YR):
            both = np.isfinite(rx) & np.isfinite(yr)
            ic = S.rowcorr(np.where(both, rx, np.nan), np.where(both, yr, np.nan)); ic[both.sum(1) < S.MIN_COINS] = np.nan; ok = np.isfinite(ic)
            Ds[k, j] = np.bincount(day[ok], weights=ic[ok], minlength=nd); Dc[k, j] = np.bincount(day[ok], minlength=nd)
        if (k + 1) % 2000 == 0:
            log(f"  {tf} {k + 1}/{len(forms)} ({time.time() - t0:.0f}s)")
    np.savez(os.path.join(od, f"ic_{tf}.npz"), sum=Ds, cnt=Dc, day0=np.int64(IC0 // DAY))
    json.dump({"horizons": H, "forms": forms}, open(os.path.join(od, f"forms_{tf}.json"), "w"))
    log(f"ICS DONE {tf} ({time.time() - t0:.0f}s)")


def nw_t_matrix(A, lag):
    """t of each row's mean over its finite columns, Newey-West with `lag` (columns are days)."""
    ok = np.isfinite(A); n = ok.sum(1); m = np.where(ok, A, 0).sum(1) / np.maximum(n, 1); D = np.where(ok, A - m[:, None], 0.0)
    v = (D * D).sum(1) / np.maximum(n, 1)
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (D[:, l:] * D[:, :-l]).sum(1) / np.maximum(n, 1)
    t = m / np.sqrt(np.maximum(v, 1e-18) / np.maximum(n, 1)); t[n < MIN_DAYS] = np.nan
    return t


def select(out):
    t0 = time.time(); od = os.path.join(out, "daily"); picks = {}
    tdays = list(range(T0 // DAY, T1 // DAY))
    for tf in P["horizons"]:
        z = np.load(os.path.join(od, f"ic_{tf}.npz")); fj = json.load(open(os.path.join(od, f"forms_{tf}.json"))); day0 = int(z["day0"])
        with np.errstate(all="ignore"):
            Mn = np.where(z["cnt"] > 0, z["sum"] / np.maximum(z["cnt"], 1), np.nan).astype(np.float32)
        for j, h in enumerate(fj["horizons"]):
            E = max(1, math.ceil(h * M.BAR_MIN[tf] / 1440)); key = f"{tf} {M.hname(tf, h)}"; picks[key] = {}
            for d in tdays:
                hi = d - 1 - E - day0 + 1; lo = hi - WINDOW
                if lo < 0:
                    continue
                t = nw_t_matrix(Mn[:, j, lo:hi], E); order = np.argsort(-np.nan_to_num(np.abs(t), nan=-1))[:K]
                picks[key][str(d)] = [[int(i), int(np.sign(t[i]))] for i in order if np.isfinite(t[i])]
            log(f"selected {key}: {len(picks[key])} days ({time.time() - t0:.0f}s)")
    json.dump(picks, open(os.path.join(od, "picks.json"), "w"))


def books(out):
    from bt.strategy.expr import demean_groups
    import forward as FW
    t0 = time.time(); od = os.path.join(out, "daily"); picks = json.load(open(os.path.join(od, "picks.json"))); res = {"cells": {}}; prim = {}
    for tf in P["horizons"]:
        fj = json.load(open(os.path.join(od, f"forms_{tf}.json"))); forms = fj["forms"]; d = os.path.join(out, tf); times = np.load(f"{d}/times.npy")
        idx = np.flatnonzero((times > T0) & (times <= T1 + DAY)); rows = slice(int(idx[0]), int(idx[-1]) + 1)
        tm, uni, X, Y, info = M.load(tf, out, rows, min_cov=0.0); R = {}
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float); fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); bday = (tm - 1) // DAY; trade = (bday >= T0 // DAY) & (bday < T1 // DAY)
        dts = pd.to_datetime(bday * DAY).to_numpy()

        def rnk(n):
            if n not in R:
                R[n] = M.rank_pct(np.asarray(X[n], float), uni)
            return R[n]
        for h in fj["horizons"]:
            key = f"{tf} {M.hname(tf, h)}"; pk = picks[key]; sig = np.full(uni.shape, np.nan); top = []
            for dstr, lst in pk.items():
                m = bday == int(dstr)
                if not m.any() or not lst:
                    continue
                acc = [forms[i] for i, s in lst]; top.append(lst[0][0])
                vals = [s * M.combine(rnk(f["a"])[m], rnk(f.get("b") or f["a"])[m], f["op"]) for (i, s), f in zip(lst, acc)]
                sig[m] = np.nanmean(np.stack(vals), axis=0)
            dm = demean_groups(M.rank_pct(sig, uni), vb); cell = {"variants": {}}
            for N in (5, 10):
                for Hb in (h, 3 * h):
                    g, fu, tr = M.top_bottom(dm, close, fund, trade, Hb, n=N)
                    D = pd.DataFrame({"g": g[trade], "f": fu[trade], "tr": tr[trade]}).groupby(dts[trade]).sum(); net = D.g + D.f - TAKER * 1e-4 * D.tr
                    mon = net.groupby(pd.to_datetime(net.index).to_period("M")).sum()
                    cell["variants"][f"N{N}_H{Hb}"] = {**FW.summary(net), "maxdd_pct": round(float((net.cumsum().cummax() - net.cumsum()).max()) * 100, 1),
                                                       "months_positive": f"{int((mon > 0).sum())}/{len(mon)}", "gross_pct_yr": round(float(D.g.mean()) * 36500, 1),
                                                       "funding_pct_yr": round(float(D.f.mean()) * 36500, 1), "cost_pct_yr": round(float(-(TAKER * 1e-4 * D.tr).mean()) * 36500, 1),
                                                       "turnover_per_day": round(float(D.tr.mean()), 2),
                                                       "breakeven_bps": round(float((D.g.sum() + D.f.sum()) / D.tr.sum()) * 1e4, 2) if D.tr.sum() > 0 else None,
                                                       "maker_pct_yr": round(float((D.g + D.f - MAKER * 1e-4 * D.tr).mean()) * 36500, 1)}
                    if N == 5 and Hb == h:
                        prim[key] = net
            pv = cell["variants"][f"N5_H{h}"]; mp = [int(x) for x in pv["months_positive"].split("/")]
            cell["works"] = bool(pv["pct_yr"] > 0 and (pv["t"] or 0) >= 2 and mp[0] >= 0.6 * mp[1])
            ch = np.mean([a != b for a, b in zip(top[1:], top[:-1])]) if len(top) > 1 else None
            freq = pd.Series(top).value_counts().head(5)
            cell["top_formula_changes_daily"] = round(float(ch), 2) if ch is not None else None
            cell["most_picked"] = [{"formula": M.text(forms[int(i)]), "days": int(c)} for i, c in freq.items()]
            res["cells"][key] = cell; log(f"{key}: primary {pv} works {cell['works']} ({time.time() - t0:.0f}s)")
        del X, Y, R
    port = pd.concat(prim, axis=1).fillna(0).mean(axis=1); mon = port.groupby(pd.to_datetime(port.index).to_period("M")).sum()
    res["portfolio"] = {**FW.summary(port), "months_positive": f"{int((mon > 0).sum())}/{len(mon)}", "maxdd_pct": round(float((port.cumsum().cummax() - port.cumsum()).max()) * 100, 1)}
    json.dump(res, open(os.path.join(out, "daily.json"), "w"), indent=1); log(f"DAILY DONE: portfolio {res['portfolio']}")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "ics":
        ics(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif m == "select":
        select(os.path.expanduser(sys.argv[2]))
    elif m == "books":
        books(os.path.expanduser(sys.argv[2]))
