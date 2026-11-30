"""Four strategies related to the top-5 book (spec: out/strat4_spec.json, frozen before running).
  1. one-sided top-5 books with a BTC or majors hedge     2. ranking within return-correlation groups
  3. short-horizon residual reversal                       4. short basket of newly listed perps
  python3 strat4.py t12 | t34   -> out/results_strat4_t12.json, out/results_strat4_t34.json
"""
import gc, json, sys
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import study as S, neutral as N, bpanel as B, blong as L, improve as I

DAYB = 6


# ------------------------------------------------------------------------------------------------ windows
def windows(need_model=True):
    """Yields (name, P, Fd, a0, a1, model_raw, first_ts). first_ts: asset -> first bar in the full archive (None if
    present from the archive's first day)."""
    W = B.load_binance()
    first = W["close"].notna().idxmax(); t00 = W["close"].index[0]
    first_ts = {a: (None if first[a] == t00 else first[a]) for a in W["close"].columns}
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    z = np.load("out/imp_E0_baseline.npz", allow_pickle=False)
    yield ("binance_2021_2024", P, B.binance_funding(P), int(P.idx.get_indexer([I.DEV_FROM])[0]), int(P.idx.get_indexer([I.DEV_TO])[0]),
           L.to_wide(P, z["t"], z["sym"], z["pred"]), first_ts)
    del P; gc.collect()
    z = np.load("out/predL_bcont.npz", allow_pickle=False); end = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    yield ("binance_2024_2026", P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]), first_ts)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load("out/predL_C_pooled.npz", allow_pickle=False)
    f = P.close.notna().idxmax(); hl_first = {a: (None if f[a] == P.idx[0] else f[a]) for a in P.assets}
    yield ("hyperliquid_2025_2026", P, Fd, t0, len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]), hl_first)


def run(P, Wt, H, a0, a1, Fd, hedge_btc=False, delay=0):
    s = N.simulate(P, Wt, H, a0, a1, hedge_btc=hedge_btc, Fd=Fd, delay=delay)
    g, c, fu = s["gross"], s["cost"], s["fund"]; nf = g - c + fu; y = len(g) / (DAYB * 365); st = N.stats(s, DAYB); d = N.day(nf, DAYB)
    net = nf.sum() / y * 100
    out = {"net": round(net, 1), "gross": round(g.sum() / y * 100, 1), "cost": round(-c.sum() / y * 100, 1), "fund": round(fu.sum() / y * 100, 1),
           "sharpe": round(float(nf.mean() / nf.std() * np.sqrt(DAYB * 365)), 2) if nf.std() > 0 else 0.0, "maxdd": round(st["maxdd"], 1),
           "calmar": round(net / st["maxdd"], 2) if st["maxdd"] > 0 else None, "worst_day": round(st["worst_day"], 1),
           "beta_btc": round(st["beta_btc"], 2), "beta_alt": round(st["beta_alt"], 2), "turn_day": round(st["turn_day"], 2), "fund_cov": round(st["fund_cov"], 2)}
    return out, nf, a0 + H + delay


def corr_daily(a, b):
    (na, sa), (nb, sb) = a, b
    st = max(sa, sb); x, y = na[st - sa:], nb[st - sb:]; n = min(len(x), len(y)) // DAYB * DAYB
    return round(float(np.corrcoef(N.day(x[:n], DAYB), N.day(y[:n], DAYB))[0, 1]), 2)


def majors(P, sign, total=0.5, n=10):
    rk = P.adv.where(P.elig).rank(axis=1, ascending=False).values
    return np.where(rk <= n, sign * total / n, 0.0)


# ------------------------------------------------------------------------------------------------ test 2 groups
def groups(P, K, every=180, look=360):
    T, Na = len(P.idx), len(P.assets)
    lab = np.full((T, Na), np.nan); el = P.elig.values
    res = (P.lret - P.beta.mul(P.f, axis=0)).values
    sizes = []
    for tau in range(look // 2, T, every):
        ids = np.nonzero(el[tau])[0]
        R = res[max(0, tau - look + 1):tau + 1][:, ids]
        good = np.isfinite(R).mean(axis=0) >= 0.8
        lab_t = np.full(Na, float(K))                                      # default: own group (not enough history / new)
        if good.sum() >= 3 * K:
            C = pd.DataFrame(R[:, good]).corr(min_periods=len(R) // 2).values
            C = np.nan_to_num(C, nan=0.0); np.fill_diagonal(C, 1.0)
            D = np.sqrt(np.clip(2 * (1 - C), 0, None)); np.fill_diagonal(D, 0.0)
            cl = fcluster(linkage(squareform(D, checks=False), method="ward"), K, criterion="maxclust") - 1
            lab_t[ids[good]] = cl
            sizes.append(sorted(np.bincount(cl, minlength=K).tolist(), reverse=True))
        hi = min(tau + every, T)
        lab[tau:hi] = np.where(el[tau:hi], lab_t[None, :], np.nan)
    return pd.DataFrame(lab, index=P.idx, columns=P.assets), np.mean(np.array(sizes), axis=0).round(1).tolist() if sizes else []


def with_buckets(P, lab, nb, fn):
    old_b, old_nb = P.bucket, N.NB
    P.bucket, N.NB = lab, nb
    try:
        return fn()
    finally:
        P.bucket, N.NB = old_b, old_nb


def cmd_t12():
    res = {}
    for name, P, Fd, a0, a1, model, _ in windows():
        print("==", name, flush=True); r = {}
        Sg = N.bucket_demean(P, model); top5 = N.book_top5(P, Sg); live = (np.abs(top5).sum(axis=1) > 0)[:, None]
        r["current_top5"], ref, _ = run(P, top5, L.H, a0, a1, Fd); refd = (ref, a0 + L.H)
        r["current_neutral"], _, _ = run(P, N.book_bucketed(P, Sg), L.H, a0, a1, Fd)
        long5, short5 = np.clip(top5, 0, None), np.clip(top5, None, 0)
        for nm, Wt, hb in (("long5_btc", long5, True), ("long5_majors", long5 + majors(P, -1) * live, False),
                           ("short5_btc", short5, True), ("short5_majors", short5 + majors(P, +1) * live, False)):
            o, nf, st = run(P, Wt, L.H, a0, a1, Fd, hedge_btc=hb); o["corr_with_current"] = corr_daily((nf, st), refd); r[nm] = o
        for K in (6, 4, 10):
            lab, sizes = groups(P, K); r[f"group_sizes_K{K}"] = sizes
            Sc = with_buckets(P, lab, K + 1, lambda: N.bucket_demean(P, model))
            Svc = with_buckets(P, lab, K + 1, lambda: N.bucket_demean(P, Sg))
            for vn, sg in (("cluster", Sc), ("vol_then_cluster", Svc)):
                r[f"{vn}_K{K}_top5"], _, _ = run(P, N.book_top5(P, sg), L.H, a0, a1, Fd)
                r[f"{vn}_K{K}_neutral"], _, _ = run(P, with_buckets(P, lab, K + 1, lambda: N.book_bucketed(P, sg)), L.H, a0, a1, Fd)
        for k, v in r.items(): print(" ", k, json.dumps(v), flush=True)
        res[name] = r
    ws = list(res.values()); dec = {}
    for v in ("long5_btc", "long5_majors", "short5_btc", "short5_majors"):
        dec[f"test1_{v}"] = bool(all(w[v]["sharpe"] > w["current_top5"]["sharpe"] and (w[v]["calmar"] or -9) > (w["current_top5"]["calmar"] or -9) for w in ws))
    for vn in ("cluster", "vol_then_cluster"):
        for bk in ("top5", "neutral"):
            dec[f"test2_{vn}_K6_{bk}"] = bool(all(w[f"{vn}_K6_{bk}"]["net"] > w[f"current_{bk}"]["net"] and w[f"{vn}_K6_{bk}"]["sharpe"] > w[f"current_{bk}"]["sharpe"] for w in ws))
    res["decisions"] = dec; json.dump(res, open("out/results_strat4_t12.json", "w"), indent=1); print("DECISIONS", dec, flush=True)


# ------------------------------------------------------------------------------------------------ tests 3 and 4
def reversal_signal(P, k):
    res = P.lret - P.bf.mul(P.f, axis=0) - P.ba.mul(P.a, axis=0)
    z = -(res.rolling(k, min_periods=k).sum() / (P.sigma * np.sqrt(k))).where(P.elig)
    return N.bucket_demean(P, z)


def listing_book(P, first_ts, d0, d1, hedge, stop, dv_min):
    T, Na = len(P.idx), len(P.assets); idx = P.idx
    age = np.full((T, Na), np.nan)
    for j, a in enumerate(P.assets):
        f = first_ts.get(a)
        if f is not None and f <= idx[-1]:
            age[:, j] = (idx - f).total_seconds().values / 86400.0
    c = P.close.values; dv24 = P.dv.rolling(6, min_periods=1).sum().values
    mem = (age >= d0) & (age < d1) & (dv24 >= dv_min) & np.isfinite(c)
    if stop:
        base = P.close.shift(18).values
        firstp = P.close.bfill().iloc[0].values                                       # each coin's first price in the panel
        base = np.where(np.isfinite(base), base, firstp[None, :])                       # coins younger than 3 days: their first price
        hit = mem & (c / base - 1 > stop)
        banned = np.maximum.accumulate(hit.astype(np.int8), axis=0).astype(bool)        # once hit, out for the rest of its window
        mem &= ~banned
    n = mem.sum(axis=1)
    Wt = np.where(mem, -0.5 / np.maximum(n, 1)[:, None], 0.0)
    on = (n > 0)[:, None]
    if hedge == "majors":
        Wt = Wt + majors(P, +1) * on
    else:
        fi = P.assets.index(P.factor); Wt[:, fi] += 0.5 * on[:, 0]
    return Wt, float(n.mean()), float((n > 0).mean())


def cmd_t34():
    res = {"test3": {}, "test4": {}}; sel3 = sel4 = None
    for name, P, Fd, a0, a1, model, first_ts in windows():
        print("==", name, flush=True)
        Sg = N.bucket_demean(P, model); top5 = N.book_top5(P, Sg)
        refo, refnf, _ = run(P, top5, L.H, a0, a1, Fd); refd = (refnf, a0 + L.H)
        dv_min = 1e6 if name.startswith("hyper") else 5e6
        if name == "binance_2021_2024":
            g3 = {}
            for k in (1, 3, 6):
                sg = reversal_signal(P, k)
                for H in (3, 6, 12):
                    for bk, Wt in (("top5", N.book_top5(P, sg)), ("neutral", N.book_bucketed(P, sg))):
                        o, nf, st = run(P, Wt, H, a0, a1, Fd); o["corr_with_model_top5"] = corr_daily((nf, st), refd); g3[f"k{k}_H{H}_{bk}"] = o
                        print("  t3", k, H, bk, o["net"], o["sharpe"], flush=True)
            ok = {k: v for k, v in g3.items() if v["net"] > 0}
            sel3 = max(ok, key=lambda k: ok[k]["sharpe"]) if ok else None
            res["test3"]["dev_grid"] = g3; res["test3"]["selected"] = sel3
            g4 = {}
            for d0 in (1, 3):
                for d1 in (14, 30, 60):
                    for hedge in ("btc", "majors"):
                        for stop in (None, 0.40):
                            Wt, nmean, share = listing_book(P, first_ts, d0, d1, hedge, stop, dv_min)
                            o, nf, st = run(P, Wt, 1, a0, a1, Fd); o["avg_names"] = round(nmean, 1); o["share_bars_active"] = round(share, 2)
                            o["corr_with_model_top5"] = corr_daily((nf, st), refd)
                            g4[f"d{d0}_{d1}_{hedge}_stop{'40' if stop else 'none'}"] = o
                            print("  t4", d0, d1, hedge, stop, o["net"], o["sharpe"], o["maxdd"], flush=True)
            ok = {k: v for k, v in g4.items() if v["net"] > 0}
            sel4 = max(ok, key=lambda k: ok[k]["sharpe"]) if ok else None
            res["test4"]["dev_grid"] = g4; res["test4"]["selected"] = sel4
            print("SELECTED", sel3, sel4, flush=True)
        else:
            if sel3:
                k, H, bk = int(sel3.split("_")[0][1:]), int(sel3.split("_")[1][1:]), sel3.split("_")[2]
                sg = reversal_signal(P, k); Wt = N.book_top5(P, sg) if bk == "top5" else N.book_bucketed(P, sg)
                o, nf, st = run(P, Wt, H, a0, a1, Fd); o["corr_with_model_top5"] = corr_daily((nf, st), refd)
                o["delay1"], _, _ = run(P, Wt, H, a0, a1, Fd, delay=1); res["test3"][name] = o; print("  t3", name, json.dumps(o), flush=True)
            if sel4:
                p = sel4.split("_"); d0, d1, hedge, stop = int(p[0][1:]), int(p[1]), p[2], (0.40 if p[3] == "stop40" else None)
                Wt, nmean, share = listing_book(P, first_ts, d0, d1, hedge, stop, dv_min)
                o, nf, st = run(P, Wt, 1, a0, a1, Fd); o["avg_names"] = round(nmean, 1); o["share_bars_active"] = round(share, 2)
                o["corr_with_model_top5"] = corr_daily((nf, st), refd); o["delay1"], _, _ = run(P, Wt, 1, a0, a1, Fd, delay=1)
                res["test4"][name] = o; print("  t4", name, json.dumps(o), flush=True)
        res.setdefault("model_top5_reference", {})[name] = refo
    for t in ("test3", "test4"):
        ws = [res[t].get(w) for w in ("binance_2024_2026", "hyperliquid_2025_2026")]
        res[t]["pass"] = bool(all(w and w["net"] > 0 and w["sharpe"] >= 1 for w in ws))
    json.dump(res, open("out/results_strat4_t34.json", "w"), indent=1); print("PASS", res["test3"]["pass"], res["test4"]["pass"], flush=True)


if __name__ == "__main__":
    {"t12": cmd_t12, "t34": cmd_t34}[sys.argv[1]]()
