"""Pick the formula books that made the most money over the last 30 days, and trade them (protocol12.json). Uses protocol 8's
features (OUT = mine8).
  profit.py books TF OUT [WORKERS]  every formula's top/bottom-5 book at each horizon of its bar size: daily gross+funding,
                                    turnover and bars with a book -> OUT/profit/{gf,tr,act}_TF.npy, and each bar's 5 top and
                                    5 bottom coins -> OUT/profit/idx_TF.npy (PROFIT_LIMIT=n: the first n formulas only)
  profit.py check TF OUT            those books against M.top_bottom on a few formulas
  profit.py trade OUT               the re-picks, the traded strategies and whether book profits persist -> OUT/profit.json"""
import itertools, json, os, sys, time
from collections import Counter
from statistics import NormalDist
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol12.json"))
import mine as M
P = M.P; log = M.log; DAY = 86400 * 10**9; TAKER, MAKER = 10.4, 1.5
K, WINDOW, MIN_ACTIVE, SIDE, MIN_NAMES = 5, 30, 20, 5, 15
D0, D1 = pd.Timestamp("2025-06-15").value, pd.Timestamp("2026-12-16").value      # book days 15 Jun 2025 .. 15 Dec 2026
T0, T1 = pd.Timestamp("2025-08-01").value, pd.Timestamp("2026-12-16").value      # trading days 1 Aug 2025 .. 15 Dec 2026
FREQS = ("daily", "weekly", "monthly"); BAR = NormalDist().inv_cdf(1 - 1 / (2 * 30 + 1)); G = {}


def panel(tf, out):
    d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); rows = np.flatnonzero((times > D0) & (times <= D1))
    tm, uni, X, _, info = M.load(tf, out, rows, min_cov=0.0); names = [b["name"] for b in info]
    close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float)
    with np.errstate(all="ignore"):
        r = close[1:] / close[:-1] - 1.0
    forms = [{"a": n, "op": "one"} for n in names] + [{"a": a, "b": b, "op": op} for a, b in itertools.combinations(names, 2) for op in M.OPS]
    return {"tf": tf, "tm": tm, "uni": np.asarray(uni), "X": X, "names": names, "forms": forms, "close": close, "r": np.where(np.isfinite(r), r, 0.0),
            "fund": np.nan_to_num(np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)),
            "vb": np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float), "day": ((tm - 1) // DAY - D0 // DAY).astype(int),
            "nd": int((D1 - D0) // DAY), "H": P["horizons"][tf]}


def picks(dm):
    """Each bar's 5 top and 5 bottom coins of dm, ties by column order as in M.top_bottom; -1 on bars with fewer than 15 names."""
    fin = np.isfinite(dm); cnt = fin.sum(1)
    o = np.argsort(np.where(fin, dm, np.inf), axis=1, kind="stable")
    top = np.take_along_axis(o, np.maximum(cnt[:, None] - SIDE + np.arange(SIDE)[None, :], 0), axis=1)
    idx = np.concatenate([top, o[:, :SIDE]], axis=1).astype(np.int16); idx[cnt < MIN_NAMES] = -1
    return idx


def targets(idx, N):
    """The sub-book started at each bar: +0.1 on its 5 top coins, -0.1 on its 5 bottom ones (gross 1)."""
    tgt = np.zeros((len(idx), N)); rr = np.flatnonzero(idx[:, 0] >= 0)
    tgt[rr[:, None], idx[rr, :SIDE]] = 0.5 / SIDE; tgt[rr[:, None], idx[rr, SIDE:]] = -0.5 / SIDE
    return tgt


def roll(cs, H):
    """The sum of the last H rows (fewer at the start) from their cumulative sum: pandas rolling(H, min_periods=1).sum()."""
    w = cs.copy(); w[H:] -= cs[:-H]
    return w


def bars(w, r, fund):
    T = len(w); g = np.zeros(T); f = np.zeros(T); tr = np.zeros(T)
    g[1:] = np.einsum("ij,ij->i", w[:-1], r); f[1:] = -np.einsum("ij,ij->i", w[:-1], fund[1:])
    tr[1:] = np.abs(np.diff(w, axis=0)).sum(1); tr[0] = np.abs(w[0]).sum()
    return g, f, tr


def signal(k):
    from bt.strategy.expr import demean_groups
    f = G["forms"][k]; v = M.combine(G["R"][f["a"]], G["R"][f.get("b") or f["a"]], f["op"])
    return demean_groups(M.rank_pct(v, G["uni"]), G["vb"])


def _chunk(ks):
    A = {nm: np.load(p, mmap_mode="r+") for nm, p in G["paths"].items()}; N = G["uni"].shape[1]
    for k in ks:
        idx = picks(signal(k)); A["idx"][k] = idx; cs = np.cumsum(targets(idx, N), axis=0)
        A["act"][k] = np.bincount(G["day"], weights=(idx[:, 0] >= 0).astype(float), minlength=G["nd"])
        for j, H in enumerate(G["H"]):
            g, f, tr = bars(roll(cs, H) / H, G["r"], G["fund"])
            A["gf"][k, j] = np.bincount(G["day"], weights=g + f, minlength=G["nd"]); A["tr"][k, j] = np.bincount(G["day"], weights=tr, minlength=G["nd"])
    for a in A.values():
        a.flush()
    return len(ks)


def books(tf, out, workers):
    import multiprocessing as mp
    t0 = time.time(); od = os.path.join(out, "profit"); os.makedirs(od, exist_ok=True); G.update(panel(tf, out))
    G["R"] = {n: M.rank_pct(np.asarray(G["X"][n], float), G["uni"]) for n in G["names"]}; del G["X"]
    F = len(G["forms"]); lim = int(os.environ.get("PROFIT_LIMIT") or F); (T, N), nH, nd = G["uni"].shape, len(G["H"]), G["nd"]; G["paths"] = {}
    for nm, dt, shp in (("gf", np.float32, (F, nH, nd)), ("tr", np.float32, (F, nH, nd)), ("act", np.int16, (F, nd)), ("idx", np.int16, (F, T, 2 * SIDE))):
        p = os.path.join(od, f"{nm}_{tf}.npy"); np.lib.format.open_memmap(p, "w+", dt, shp).flush(); G["paths"][nm] = p
    json.dump({"horizons": G["H"], "forms": G["forms"], "bars": int(T), "coins": int(N), "limit": lim}, open(os.path.join(od, f"forms_{tf}.json"), "w"))
    log(f"{tf}: {len(G['names'])} inputs, {F} formulas ({lim} run), {nH} horizons, {T} bars, {N} coins, {nd} days ({time.time() - t0:.0f}s)")
    chunks = [range(i, min(i + 50, lim)) for i in range(0, lim, 50)]; done, nxt = 0, 2000
    with mp.get_context("fork").Pool(workers) as pool:
        for n in pool.imap_unordered(_chunk, chunks):
            done += n
            if done >= nxt or done == lim:
                log(f"  {tf} {done}/{lim} ({time.time() - t0:.0f}s)"); nxt += 2000
    log(f"BOOKS DONE {tf} ({time.time() - t0:.0f}s)")


def check(tf, out):
    t0 = time.time(); od = os.path.join(out, "profit"); G.update(panel(tf, out)); lim = json.load(open(os.path.join(od, f"forms_{tf}.json")))["limit"]
    gfm = np.load(os.path.join(od, f"gf_{tf}.npy"), mmap_mode="r"); trm = np.load(os.path.join(od, f"tr_{tf}.npy"), mmap_mode="r"); T = len(G["tm"])
    ks = sorted({0, lim // 3, 2 * lim // 3, lim - 1, *np.random.default_rng(12).integers(0, lim, 2).tolist()}); worst = 0.0
    for k in ks:
        f = G["forms"][k]; G["R"] = {n: M.rank_pct(np.asarray(G["X"][n], float), G["uni"]) for n in {f["a"], f.get("b") or f["a"]}}; dm = signal(k); e = []
        for j, H in enumerate(G["H"]):
            g, fu, tr = M.top_bottom(dm, G["close"], G["fund"], np.ones(T, bool), H)
            for ref, got in ((np.bincount(G["day"], weights=g + fu, minlength=G["nd"]), gfm[k, j]), (np.bincount(G["day"], weights=tr, minlength=G["nd"]), trm[k, j])):
                e.append(float((np.abs(ref - got) / (1 + np.abs(ref))).max()))                  # relative: the books are stored as float32
        worst = max(worst, *e); log(f"check {tf} #{k} {M.text(f)[:60]}: worst daily difference {max(e):.2e} ({time.time() - t0:.0f}s)")
    if not worst < 1e-5:
        raise RuntimeError(f"CHECK FAILED {tf}: the fast books differ from M.top_bottom by {worst:.2e} a day")
    log(f"CHECK OK {tf}: worst daily difference {worst:.2e}")


def summary(s):
    n = len(s); mon = s.groupby(pd.to_datetime(s.index).to_period("M")).sum(); c = s.cumsum()
    return {"pct_yr": round(float(s.mean()) * 36500, 1), "t": round(float(s.mean() / s.std() * np.sqrt(n)), 2) if n > 2 and s.std() > 0 else None,
            "months_positive": f"{int((mon > 0).sum())}/{len(mon)}", "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1), "days": int(n)}


def nwt(x, lag):
    """Newey-West t of a short series (screen.nw_t needs 60 values)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 5:
        return None
    xm = x - x.mean(); v = xm @ xm / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xm[k:] @ xm[:-k]) / n
    return round(float(x.mean() / np.sqrt(v / n)), 2) if v > 0 else None


def spearman(x, y):
    if len(x) < 30:
        return np.nan
    return float(np.corrcoef(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())[0, 1])


def trade(out):
    t0 = time.time(); od = os.path.join(out, "profit"); d0 = D0 // DAY; tdays = np.arange(T0 // DAY, T1 // DAY); pools, grids = [], {}
    for tf in ("1h", "4h"):
        d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); rows = np.flatnonzero((times > D0) & (times <= D1)); tm = times[rows]
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float)
        with np.errstate(all="ignore"):
            r = close[1:] / close[:-1] - 1.0
        bday = (tm - 1) // DAY; pdy = np.append(bday[1:], bday[-1] + 1)                        # the day each bar's position is held in
        grids[tf] = {"tm": tm, "r": np.where(np.isfinite(r), r, 0.0), "bday": bday, "pd": pdy,
                     "fund": np.nan_to_num(np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)),
                     "insts": [str(x) for x in np.load(f"{d}/insts.npy", allow_pickle=True)], "IDX": np.load(os.path.join(od, f"idx_{tf}.npy"), mmap_mode="r"),
                     "rows": {int(x): (int(np.flatnonzero(pdy == x)[0]), int(np.flatnonzero(pdy == x)[-1])) for x in tdays}}
        meta = json.load(open(os.path.join(od, f"forms_{tf}.json"))); F = len(meta["forms"]); bpd = 1440 // M.BAR_MIN[tf]
        GF = np.load(os.path.join(od, f"gf_{tf}.npy"), mmap_mode="r"); TR = np.load(os.path.join(od, f"tr_{tf}.npy"), mmap_mode="r")
        cact = np.concatenate([np.zeros((F, 1)), np.cumsum(np.load(os.path.join(od, f"act_{tf}.npy")) >= bpd / 2, axis=1)], axis=1)
        for j, h in enumerate(meta["horizons"]):
            gf = np.asarray(GF[:, j], float); tr = np.asarray(TR[:, j], float)
            pools.append({"key": f"{tf} {M.hname(tf, h)}", "tf": tf, "h": h, "forms": meta["forms"], "gf": gf, "tr": tr, "cact": cact,
                          "cgf": np.concatenate([np.zeros((F, 1)), np.cumsum(gf, axis=1)], axis=1), "ctr": np.concatenate([np.zeros((F, 1)), np.cumsum(tr, axis=1)], axis=1)})
        log(f"loaded {tf}: {F} formulas x {len(meta['horizons'])} horizons ({time.time() - t0:.0f}s)")
    i1 = {c: i for i, c in enumerate(grids["1h"]["insts"])}; m41 = np.array([i1.get(c, -1) for c in grids["4h"]["insts"]]); keep = m41 >= 0

    def best(pi, dd):
        """Pool pi's books that made money over days dd-30..dd-1 and held positions on 20 of them: up to K (profit, pool, formula, sign)."""
        p = pools[pi]; s = p["cgf"][:, dd] - p["cgf"][:, dd - WINDOW]; c = TAKER * 1e-4 * (p["ctr"][:, dd] - p["ctr"][:, dd - WINDOW]); F = len(s)
        net = np.where(np.tile((p["cact"][:, dd] - p["cact"][:, dd - WINDOW]) >= MIN_ACTIVE, 2), np.concatenate([s - c, -s - c]), -np.inf)
        top = np.argpartition(-net, K)[:K]
        return [(float(net[x]), pi, int(x % F), 1 if x < F else -1) for x in top if net[x] > 0]
    day_best = {pi: {int(d): best(pi, int(d - d0)) for d in tdays} for pi in range(len(pools))}
    log(f"picked every pool's books on every day ({time.time() - t0:.0f}s)")

    def book_w(tf, k, H, a, b):
        g = grids[tf]; s = max(0, a - H + 1)
        return roll(np.cumsum(targets(np.asarray(g["IDX"][k, s:b + 1]), len(g["insts"])), axis=0), H)[a - s:] / H

    def run(plan, gtf):
        g = grids[gtf]; T, N = len(g["tm"]), len(g["insts"]); W = np.zeros((T, N)); lost = held = 0.0
        for d, lst in plan.items():
            a, b = g["rows"][d]
            for _, pi, k, s in lst:
                p = pools[pi]
                if p["tf"] == gtf:
                    W[a:b + 1] += s / K * book_w(gtf, k, p["h"], a, b)
                else:                                                                      # a 4h book on the hourly bars (GLOBAL)
                    j = np.searchsorted(grids[p["tf"]]["tm"], g["tm"][a:b + 1], side="right") - 1
                    w4 = book_w(p["tf"], k, p["h"], int(j[0]), int(j[-1]))[j - j[0]]
                    W[a:b + 1, m41[keep]] += s / K * w4[:, keep]; lost += np.abs(w4[:, ~keep]).sum(); held += np.abs(w4).sum()
        gg = np.zeros(T); ff = np.zeros(T); dW = np.zeros(T)
        gg[1:] = np.einsum("ij,ij->i", W[:-1], g["r"]); ff[1:] = -np.einsum("ij,ij->i", W[:-1], g["fund"][1:]); dW[1:] = np.abs(np.diff(W, axis=0)).sum(1)
        day = lambda x, by: pd.Series(x).groupby(by).sum().reindex(tdays, fill_value=0.0).to_numpy()
        D = pd.DataFrame({"g": day(gg, g["bday"]), "f": day(ff, g["bday"]), "tr": day(dW, g["pd"])}, index=pd.to_datetime(tdays * DAY))
        return D, (lost / held if held > 0 else None)

    res = {"protocol": "protocol12.json", "bar_t": round(BAR, 2), "strategies": {}, "persistence": {}}; series = {}
    for scope in [*range(len(pools)), "global"]:
        pids = list(range(len(pools))) if scope == "global" else [scope]; key = "GLOBAL" if scope == "global" else pools[scope]["key"]
        gtf = "1h" if scope == "global" else pools[scope]["tf"]
        for freq in FREQS:
            plan, cur, sets = {}, None, []
            for d in map(int, tdays):
                if freq == "daily" or (freq == "weekly" and (d - int(tdays[0])) % 7 == 0) or (freq == "monthly" and pd.Timestamp(d * DAY).day == 1):
                    new = sorted([x for pi in pids for x in day_best[pi][d]], key=lambda z: -z[0])[:K]; sets.append((cur, new)); cur = new
                plan[d] = cur
            D, lost = run(plan, gtf); net = D.g + D.f - TAKER * 1e-4 * D.tr; series[f"{key} {freq}"] = net
            alone = pd.Series([sum(s * pools[pi]["gf"][k, d - d0] - TAKER * 1e-4 * pools[pi]["tr"][k, d - d0] for _, pi, k, s in plan[d]) / K for d in map(int, tdays)], index=D.index)
            held = Counter((pools[pi]["key"], k, s) for d in plan for _, pi, k, s in plan[d])
            e = {**summary(net), "gross_pct_yr": round(float(D.g.mean()) * 36500, 1), "funding_pct_yr": round(float(D.f.mean()) * 36500, 1),
                 "cost_pct_yr": round(float(-(TAKER * 1e-4 * D.tr).mean()) * 36500, 1), "turnover_per_day": round(float(D.tr.mean()), 2),
                 "breakeven_bps": round(float((D.g.sum() + D.f.sum()) / D.tr.sum()) * 1e4, 2) if D.tr.sum() > 0 else None,
                 "maker_pct_yr": round(float((D.g + D.f - MAKER * 1e-4 * D.tr).mean()) * 36500, 1),
                 "invested_pct": round(float(np.mean([len(plan[d]) for d in plan])) / K * 100, 1),
                 "in_sample_pct_yr": round(float(np.mean([sum(x[0] for x in new) / K for _, new in sets])) * 365 / WINDOW * 100, 1),
                 "alone_pct_yr": round(float(alone.mean()) * 36500, 1), "repicks": len(sets),
                 "picks_changed_pct": round(float(np.mean([1 - len({x[1:] for x in old} & {x[1:] for x in new}) / K for old, new in sets[1:] if old is not None])) * 100, 1) if len(sets) > 1 else None,
                 "most_held": [{"book": f"{pk}: {'-' if s < 0 else ''}[{M.text(pools[[q['key'] for q in pools].index(pk)]['forms'][k])}]", "days": c}
                               for (pk, k, s), c in held.most_common(5)]}
            if lost is not None:
                e["4h_weight_dropped_pct"] = round(lost * 100, 2)
            mp_ = [int(x) for x in e["months_positive"].split("/")]
            e["works"] = bool(e["pct_yr"] > 0 and (e["t"] or 0) >= BAR and mp_[0] >= 0.6 * mp_[1]); res["strategies"][f"{key} {freq}"] = e
            log(f"{key} {freq}: net {e['pct_yr']}%/yr t {e['t']} months {e['months_positive']} dd {e['maxdd_pct']}% | gross {e['gross_pct_yr']} cost {e['cost_pct_yr']} "
                f"BE {e['breakeven_bps']} bps maker {e['maker_pct_yr']} | in sample {e['in_sample_pct_yr']} alone {e['alone_pct_yr']} invested {e['invested_pct']}% "
                f"changed {e['picks_changed_pct']}% works {e['works']} ({time.time() - t0:.0f}s)")
    for p in pools:
        out_ = {}
        for nm, n_, lag in (("next_1d", 1, 30), ("next_7d", 7, 4), ("next_30d", 30, 1)):
            ics = []
            for d in tdays[::n_]:
                dd = int(d - d0)
                if dd + n_ > p["gf"].shape[1]:
                    break
                ok = (p["cact"][:, dd] - p["cact"][:, dd - WINDOW]) >= MIN_ACTIVE
                ics.append(spearman((p["cgf"][:, dd] - p["cgf"][:, dd - WINDOW])[ok], (p["cgf"][:, dd + n_] - p["cgf"][:, dd])[ok]))
            x = np.array(ics); x = x[np.isfinite(x)]
            out_[nm] = {"mean_rank_corr": round(float(x.mean()), 4) if len(x) else None, "t": nwt(x, lag), "n": int(len(x))}
        res["persistence"][p["key"]] = out_; log(f"persistence {p['key']}: {out_}")
    pd.DataFrame(series).to_csv(os.path.join(od, "series.csv"))
    json.dump(res, open(os.path.join(out, "profit.json"), "w"), indent=1)
    works = [k for k, v in res["strategies"].items() if v["works"]]
    log(f"PROFIT DONE: {len(works)} of {len(res['strategies'])} strategies work {works} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "books":
        books(sys.argv[2], os.path.expanduser(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif m == "check":
        check(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif m == "trade":
        trade(os.path.expanduser(sys.argv[2]))
