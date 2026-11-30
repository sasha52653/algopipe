"""Parameter sweep of the current model, developed on Binance 2021-06..2024-08 only, chosen by a rule fixed in advance,
then confirmed once on Binance 2024-08..2026-11 and Hyperliquid 2025-03..2026-11.

  python3 sweep.py protocol         # write out/sweep_protocol.json (every config + the rules) before anything is fitted
  python3 sweep.py screen           # worker (run two): fast fits, 1 seed, refit every 120 days -> out/sweep/s_{name}.npz
  python3 sweep.py evalscreen       # metrics, scores, plateau smoothing, finalists -> out/sweep/screen.json
  python3 sweep.py final            # worker (run two): finalists at full settings -> out/sweep/f_{name}.npz
  python3 sweep.py evalfinal        # winner by the frozen rule -> out/sweep/final.json
  python3 sweep.py book             # book settings on the current model's development predictions -> out/sweep/book.json
  python3 sweep.py confirm WHERE    # winning model on binance | hl -> out/sweep/c_{WHERE}.npz
  python3 sweep.py evalconfirm      # current vs new on both windows -> out/results_sweep_confirm.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
import study as S, neutral as N, bpanel as B, blong as L, improve as I

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/sweep"
HOUR = I.HOUR
BASE = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
            subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0)
SETUP = dict(target="y18", transform=None, purge=19, row_step=3, window_days=None, drop=None, seeds=1, refit_days=120)
GRID = dict(n_estimators=[150, 300, 600], learning_rate=[0.01, 0.02, 0.03, 0.05, 0.1], num_leaves=[7, 15, 31, 63],
            max_depth=[3, 4, 6, -1], min_child_samples=[100, 300, 500, 1000, 3000], subsample=[0.5, 0.7, 1.0],
            colsample_bytree=[0.3, 0.5, 0.7, 1.0], reg_lambda=[0.0, 1.0, 10.0, 100.0])
GROUPS = {"mom": ("mom_",), "res": ("res_",), "volume": ("volr", "vsurge", "logadv", "cnt_z", "size_z"),
          "flow": ("tbi_",), "shape": ("cloc_", "pvcorr", "range", "beta", "logsig"),
          "market": ("mkt_", "alt_", "disp")}


# ------------------------------------------------------------------------------------------------ configs
def configs():
    out = [dict(name="S0_baseline", group="ref", lgb=dict(BASE), setup=dict(SETUP))]
    rng = np.random.default_rng(2026); seen = {tuple(BASE.values())}
    while sum(c["group"] == "A" for c in out) < 30:
        p = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        p = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in p.items()}
        if p["n_estimators"] * p["num_leaves"] > 20000 or tuple(p.values()) in seen:
            continue                                     # cap the cost of a single fit at ~4.5x the current model
        seen.add(tuple(p.values()))
        out.append(dict(name=f"A{sum(c['group'] == 'A' for c in out) + 1:02d}", group="A", lgb=p, setup=dict(SETUP)))
    B_ = [("win_365d", dict(window_days=365)), ("win_730d", dict(window_days=730)),
          ("refit_30d", dict(refit_days=30)), ("refit_60d", dict(refit_days=60)), ("refit_240d", dict(refit_days=240)),
          ("rows_every_bar", dict(row_step=1)), ("rows_every_6th", dict(row_step=6)),
          ("target_24h", dict(target="y6", purge=7)), ("target_7d", dict(target="y42", purge=43)),
          ("target_clip2", dict(transform="clip2")), ("target_rank", dict(transform="rank")), ("target_raw", dict(transform="raw")),
          ("seeds_5", dict(seeds=5))] + [(f"drop_{g}", dict(drop=g)) for g in GROUPS] + \
         [("ranks_only", dict(drop="raw_coin")), ("raw_only", dict(drop="ranks"))]
    for n, s in B_:
        out.append(dict(name=f"B_{n}", group="B", lgb=dict(BASE), setup=dict(SETUP, **s)))
    return out


def cost(c):
    s = c["setup"]; blocks = 1157 / s["refit_days"]
    return c["lgb"]["n_estimators"] * c["lgb"]["num_leaves"] * s["seeds"] * blocks * (3 / s["row_step"])


def columns(names, drop):
    names = list(names)[:64]
    if not drop:
        return list(range(64))
    if drop == "ranks":
        return [i for i, n in enumerate(names) if not n.startswith("xr_")]
    if drop == "raw_coin":
        mkt = GROUPS["market"]
        return [i for i, n in enumerate(names) if n.startswith("xr_") or n.startswith(mkt)]
    pre = GROUPS[drop]
    return [i for i, n in enumerate(names) if not n.replace("xr_", "", 1).startswith(pre)]


def target(r, s):
    y = r[s["target"]].astype(float)
    if s["transform"] == "clip2":
        y = np.clip(y, -2, 2)
    elif s["transform"] == "rank":
        y = pd.Series(y).groupby(r["t"]).rank(pct=True).values - 0.5
    elif s["transform"] == "raw":
        y = np.clip(r["resx18"].astype(float), -0.5, 0.5)
    return y


# ------------------------------------------------------------------------------------------------ fitting
def walk(params, setup, train, ytr_all, test, cols, blocks, seeds):
    pred = np.full(len(test["t"]), np.nan)
    sub = ((train["t"] // (4 * HOUR)) % setup["row_step"] == 0) & np.isfinite(ytr_all)
    purge = setup["purge"] * 4 * HOUR
    lp = dict(params, subsample_freq=1, verbose=-1, n_jobs=1)
    for s, e in blocks:
        tr = sub & (train["t"] <= s - purge)
        if setup["window_days"]:
            tr &= train["t"] > s - purge - setup["window_days"] * 24 * HOUR
        te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        Xtr, ytr, Xte = train["X"][tr][:, cols], ytr_all[tr], test["X"][te][:, cols]
        pred[te] = np.mean([lgb.LGBMRegressor(random_state=sd, **lp).fit(Xtr, ytr).predict(Xte) for sd in seeds], axis=0)
    return pred


def dev_fit(c, full):
    r = I.load(I.RV2)
    s = dict(c["setup"])
    if full:                                  # full settings: 3 seeds, refit every 60 days, unless the config changes them
        if s["seeds"] == 1:
            s["seeds"] = 3
        if s["refit_days"] == 120:
            s["refit_days"] = 60
    test = {k: v[(r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)] for k, v in r.items() if k != "names"}
    blocks = L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, s["refit_days"])
    return walk(c["lgb"], s, r, target(r, s), test, columns(r["names"], s["drop"]), blocks, list(range(s["seeds"]))), test


def worker(kind):
    os.makedirs(OUT, exist_ok=True)
    cs = configs() if kind == "s" else json.load(open(f"{OUT}/finalists.json"))
    for c in sorted(cs, key=lambda c: -cost(c)):
        path = f"{OUT}/{kind}_{c['name']}.npz"
        try:
            fd = os.open(path + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        if os.path.exists(path):
            continue
        t0 = time.time()
        pred, test = dev_fit(c, full=(kind == "f"))
        np.savez(path, t=test["t"], sym=test["sym"], pred=pred)
        print(kind, c["name"], "done", round(time.time() - t0), "s", flush=True)
    print("WORKER DONE", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation
def dev_panel():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    Fd = B.binance_funding(P); _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    return P, Fd, resx2, a0, a1


def ic_series(Sg, resx2, bars):
    from scipy.stats import rankdata
    o = []
    for t in bars:
        ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
        o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
    return np.array(o)


def metrics(P, Fd, resx2, a0, a1, pred_npz, ic_ref=None):
    z = np.load(pred_npz, allow_pickle=False)
    Sg = N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))
    x = ic_series(Sg, resx2, list(range(a0, a1 - 18, 18)))
    r = {"ic": float(np.nanmean(x)), "ic_t": float(np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()))}
    if ic_ref is not None:
        d = x - ic_ref; r["dIC"] = float(np.nanmean(d)); r["dIC_t"] = float(np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if np.nanstd(d) > 0 else 0.0
    for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
        st, nf = L.book_stats(P, Wt, a0, a1, Fd)
        r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"] = float(st["net"]), float(st["sharpe"]), float(st["maxdd"])
    return r, x


def score(res):
    names = list(res)
    for bn in ("top5", "neutral"):
        v = np.array([res[n][f"{bn}_net"] for n in names])
        rk = v.argsort().argsort() / (len(v) - 1)
        for n, q in zip(names, rk):
            res[n][f"{bn}_rank"] = float(q)
    for n in names:
        res[n]["score"] = (res[n]["top5_rank"] + res[n]["neutral_rank"]) / 2


def coords(p):
    d = {-1: 10}.get(p["max_depth"], p["max_depth"])
    raw = [np.log2(p["num_leaves"]), d, np.log10(p["learning_rate"]), np.log10(p["n_estimators"]), np.log10(p["min_child_samples"]),
           p["subsample"], p["colsample_bytree"], np.log10(p["reg_lambda"] + 1)]
    lo = [np.log2(7), 3, -2, np.log10(150), 2, 0.5, 0.3, 0]; hi = [np.log2(63), 10, -1, np.log10(600), np.log10(3000), 1.0, 1.0, np.log10(101)]
    return np.array([(a - b) / (c - b) for a, b, c in zip(raw, lo, hi)])


def cmd_evalscreen():
    cs = {c["name"]: c for c in configs()}
    P, Fd, resx2, a0, a1 = dev_panel()
    res = {}
    r0, ic0 = metrics(P, Fd, resx2, a0, a1, f"{OUT}/s_S0_baseline.npz")
    res["S0_baseline"] = r0
    for n in cs:
        if n != "S0_baseline" and os.path.exists(f"{OUT}/s_{n}.npz"):
            res[n] = metrics(P, Fd, resx2, a0, a1, f"{OUT}/s_{n}.npz", ic0)[0]
            print(n, {k: round(v, 4) for k, v in res[n].items()}, flush=True)
    score(res)
    # plateau: each A config's score averaged with its 3 nearest neighbours in normalised hyper-parameter space (S0 included)
    pts = {n: coords(cs[n]["lgb"]) for n in res if cs[n]["group"] in ("A", "ref")}
    for n in pts:
        dist = sorted((np.linalg.norm(pts[n] - pts[m]), m) for m in pts)
        res[n]["plateau_score"] = float(np.mean([res[m]["score"] for _, m in dist[:4]]))
    ok = lambda n: res[n].get("dIC_t", 0.0) > -1.0 and res[n]["score"] > res["S0_baseline"]["score"]
    A = sorted([n for n in res if cs[n]["group"] == "A" and ok(n)], key=lambda n: -res[n]["plateau_score"])[:2]
    Bs = sorted([n for n in res if cs[n]["group"] == "B" and ok(n)], key=lambda n: -res[n]["score"])[:2]
    fin = [dict(cs[n]) for n in A + Bs]
    if A and Bs:
        fin.append(dict(name=f"C_{A[0]}+{Bs[0]}", group="combo", lgb=dict(cs[A[0]]["lgb"]), setup=dict(cs[Bs[0]]["setup"])))
    json.dump(fin, open(f"{OUT}/finalists.json", "w"), indent=1)
    json.dump({"results": res, "finalists": [f["name"] for f in fin]}, open(f"{OUT}/screen.json", "w"), indent=1)
    print("FINALISTS", [f["name"] for f in fin], flush=True)


def cmd_evalfinal():
    fin = json.load(open(f"{OUT}/finalists.json"))
    P, Fd, resx2, a0, a1 = dev_panel()
    res = {}
    r0, ic0 = metrics(P, Fd, resx2, a0, a1, f"{HERE}/out/imp_E0_baseline.npz")
    res["E0_current"] = r0
    for c in fin:
        res[c["name"]] = metrics(P, Fd, resx2, a0, a1, f"{OUT}/f_{c['name']}.npz", ic0)[0]
        print(c["name"], {k: round(v, 4) for k, v in res[c["name"]].items()}, flush=True)
    score(res)
    e0 = res["E0_current"]
    elig = [c["name"] for c in fin if res[c["name"]]["top5_net"] > e0["top5_net"] and res[c["name"]]["neutral_net"] > e0["neutral_net"]
            and res[c["name"]].get("dIC_t", 0.0) > -1.0]
    win = max(elig, key=lambda n: res[n]["score"]) if elig else None
    json.dump({"results": res, "eligible": elig, "winner": win, "winner_config": next((c for c in fin if c["name"] == win), None)},
              open(f"{OUT}/final.json", "w"), indent=1)
    print("WINNER", win, flush=True)


# ------------------------------------------------------------------------------------------------ book settings
def book_topn(P, Sg, n=5, weight="equal", demean=True):
    S_ = N.bucket_demean(P, Sg) if demean else np.where(P.elig.values, Sg, np.nan)
    T, Na = S_.shape; Wt = np.zeros((T, Na)); sig = P.sigma.values
    for t in range(T):
        ids = np.nonzero(np.isfinite(S_[t]))[0]
        if len(ids) < max(15, 2 * n + 2):
            continue
        o = ids[np.argsort(S_[t, ids])]
        for side, sel in ((1, o[-n:][::-1]), (-1, o[:n])):
            if weight == "equal":
                w = np.ones(n)
            elif weight == "invvol":
                w = 1.0 / sig[t, sel]
            else:                                         # signal rank: strongest pick gets the most weight
                w = np.arange(n, 0, -1, dtype=float)
            Wt[t, sel] = side * 0.5 * w / w.sum()
    return Wt


def book_neutral(P, Sg, frac=0.2, weight="invvol", proj=("one", "bf", "ba")):
    T, Na = Sg.shape; Wt = np.zeros((T, Na)); bk, sig = P.bucket.values, P.sigma.values
    expo = {"one": np.ones((T, Na)), "bf": np.nan_to_num(P.bf.values), "ba": np.nan_to_num(P.ba.values)}
    for t in range(T):
        ok = np.isfinite(Sg[t]) & np.isfinite(bk[t])
        if ok.sum() < 15:
            continue
        w = np.zeros(Na)
        for k in range(N.NB):
            ids = np.nonzero(ok & (bk[t] == k))[0]
            if len(ids) < 4:
                continue
            o = ids[np.argsort(Sg[t, ids])]; m = max(1, int(round(len(ids) * frac)))
            v = (1.0 / sig[t]) if weight == "invvol" else np.ones(Na)
            w[o[-m:]] = v[o[-m:]]; w[o[:m]] = -v[o[:m]]
        held = np.nonzero(w)[0]
        if len(held) < 8:
            continue
        lw, sw = w[held] > 0, w[held] < 0
        w0 = w[held].copy(); w0[lw] *= 0.5 / w0[lw].sum(); w0[sw] *= -0.5 / w0[sw].sum()
        Bm = np.column_stack([expo[k][t, held] for k in proj])
        w1 = w0 - Bm @ np.linalg.lstsq(Bm, w0, rcond=None)[0]
        Wt[t, held] = w1 / np.abs(w1).sum()
    return Wt


TOPN = [(n, w, d) for n in (3, 5, 8, 10, 15) for w in ("equal", "invvol", "rank") for d in (True, False)]
NEUT = [(f, w, p) for f in (0.1, 0.2, 0.3, 0.4) for w in ("invvol", "equal") for p in ("full", "dollar")]
PROJ = {"full": ("one", "bf", "ba"), "dollar": ("one",)}


def book_grid(P, Fd, Sg_raw, a0, a1):
    """Sg_raw: wide predictions (not demeaned). Returns stats for every top-N and neutral setting."""
    out = {}
    Sd = N.bucket_demean(P, Sg_raw)
    for n, w, d in TOPN:
        st, _ = L.book_stats(P, book_topn(P, Sg_raw, n, w, d), a0, a1, Fd)
        out[f"topn|{n}|{w}|{'demean' if d else 'raw'}"] = {k: round(float(st[k]), 2) for k in ("net", "sharpe", "maxdd", "turn", "fund")}
    for f, w, p in NEUT:
        st, _ = L.book_stats(P, book_neutral(P, Sd, f, w, PROJ[p]), a0, a1, Fd)
        out[f"neutral|{f}|{w}|{p}"] = {k: round(float(st[k]), 2) for k in ("net", "sharpe", "maxdd", "turn", "fund")}
    return out


def choose(grid):
    """Plateau rule: a setting's net averaged with its neighbours along the size axis (same other choices); max DD must not
    exceed the current setting's.  Returns the chosen top-N and neutral settings."""
    pick = {}
    for fam, sizes, cur in (("topn", ["3", "5", "8", "10", "15"], "topn|5|equal|demean"),
                            ("neutral", ["0.1", "0.2", "0.3", "0.4"], "neutral|0.2|invvol|full")):
        best, bval = cur, -1e9
        for k, v in grid.items():
            if not k.startswith(fam + "|"):
                continue
            _, size, w, d = k.split("|"); i = sizes.index(size)
            nb = [grid[f"{fam}|{sizes[j]}|{w}|{d}"]["net"] for j in (i - 1, i, i + 1) if 0 <= j < len(sizes)]
            val = float(np.mean(nb))
            if v["maxdd"] <= grid[cur]["maxdd"] and val > bval:
                best, bval = k, val
        pick[fam] = {"setting": best, "plateau_net": round(bval, 2), "current": cur}
    return pick


def cmd_book():
    P, Fd, resx2, a0, a1 = dev_panel()
    z = np.load(f"{HERE}/out/imp_E0_baseline.npz", allow_pickle=False)
    grid = book_grid(P, Fd, L.to_wide(P, z["t"], z["sym"], z["pred"]), a0, a1)
    pick = choose(grid)
    json.dump({"grid": grid, "chosen": pick}, open(f"{OUT}/book.json", "w"), indent=1)
    print("BOOK", pick, flush=True)


# ------------------------------------------------------------------------------------------------ confirmation
def cmd_confirm(where):
    fin = json.load(open(f"{OUT}/final.json"))
    c = fin["winner_config"]
    if c is None:
        print("no model change won; the current model is kept for the confirmation", flush=True); return
    s = dict(c["setup"])
    seeds = list(range(3 if s["seeds"] == 1 else s["seeds"]))
    rb = I.load(I.RV2)
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: v[rb["t"] >= a] for k, v in rb.items() if k != "names"}
        train, ytr = rb, target(rb, s)
        days = 60 if s["refit_days"] == 120 else s["refit_days"]
    else:
        rh = I.load(I.RH2)
        a, z = L.hl_t0()
        test = {k: v[rh["t"] >= a] for k, v in rh.items() if k != "names"}
        keys = ["X", "t", "y6", "y18", "y42", "resx18"]
        train = {k: np.concatenate([rb[k], rh[k]]) for k in keys}
        ytr = np.concatenate([target(rb, s), target(rh, s)])      # per venue, so a rank target never mixes the two venues
        days = 30 if s["refit_days"] == 120 else s["refit_days"]
    t0 = time.time()
    pred = walk(c["lgb"], s, train, ytr, test, columns(rb["names"], s["drop"]), L.blocks_from(a, z, days), seeds)
    np.savez(f"{OUT}/c_{where}.npz", t=test["t"], sym=test["sym"], pred=pred)
    print("confirm", where, "done", round(time.time() - t0), "s", flush=True)


def cmd_evalconfirm():
    fin = json.load(open(f"{OUT}/final.json")); book = json.load(open(f"{OUT}/book.json"))["chosen"]
    _, n, w, d = book["topn"]["setting"].split("|"); _, f, nw, p = book["neutral"]["setting"].split("|")
    newbooks = dict(topn=(int(n), w, d == "demean"), neutral=(float(f), nw, PROJ[p]))
    res = {"winner_model": fin["winner"], "chosen_books": {k: v["setting"] for k, v in book.items()}}

    def run(P, Fd, a0, a1, cur_raw, new_raw):
        out = {}
        for mlab, Sraw in (("current_model", cur_raw), ("new_model", new_raw)):
            if Sraw is None:
                continue
            Sd = N.bucket_demean(P, Sraw)
            for blab, (W5, Wn) in (("current_books", (N.book_top5(P, Sd), N.book_bucketed(P, Sd))),
                                   ("new_books", (book_topn(P, Sraw, *newbooks["topn"]), book_neutral(P, Sd, *newbooks["neutral"])))):
                for bn, Wt in (("top5", W5), ("neutral", Wn)):
                    st, _ = L.book_stats(P, Wt, a0, a1, Fd)
                    out[f"{mlab}|{blab}|{bn}"] = {k: round(float(st[k]), 2) for k in ("net", "sharpe", "maxdd", "fund", "turn")}
        return out
    W = B.load_binance()
    zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    Fd = B.binance_funding(P); a0 = int(P.idx.get_indexer([L.F1_TO])[0])
    new = None
    if fin["winner"]:
        zn = np.load(f"{OUT}/c_binance.npz", allow_pickle=False); new = L.to_wide(P, zn["t"], zn["sym"], zn["pred"])
    res["binance_2024_2026"] = run(P, Fd, a0, len(P.idx), L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), new)
    print("BINANCE", json.dumps(res["binance_2024_2026"]), flush=True)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    new = None
    if fin["winner"]:
        zn = np.load(f"{OUT}/c_hl.npz", allow_pickle=False); new = L.to_wide(P, zn["t"], zn["sym"], zn["pred"])
    res["hyperliquid_2025_2026"] = run(P, Fd, t0, T, L.to_wide(P, z["t"], z["sym"], z["pred"]), new)
    print("HL", json.dumps(res["hyperliquid_2025_2026"]), flush=True)
    json.dump(res, open(f"{HERE}/out/results_sweep_confirm.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ protocol
def cmd_protocol():
    os.makedirs(OUT, exist_ok=True)
    cs = configs()
    proto = {
        "frozen_at": "2026-11-26, before any sweep fit",
        "development_window": "Binance 2021-06-01 to 2024-08-01 only (top-100 universe, 64 base features); expanding training from 2020",
        "screening": "every config fitted with 1 seed, refit every 120 days (S0 = current settings under the same screening regime)",
        "metrics": "bucket-neutral rank IC on non-overlapping 72h bars; top-5 and neutral book net (7.5 bps/side, actual funding, 72h staggered hold)",
        "score": "average of the config's percentile rank on top-5 net and on neutral net among all screened configs (user's choice: both books)",
        "eligibility": "IC must not drop: paired IC difference vs S0 with t > -1; and score above S0's",
        "plateau": "random-search (A) configs are ranked by their score averaged with their 3 nearest neighbours in normalised hyper-parameter space",
        "finalists": "top 2 A configs by plateau score + top 2 B (setup) configs by score + 1 combination (best A model with best B setup)",
        "final": "finalists re-fitted at full settings (3 seeds, refit every 60 days unless the config sets them); winner = best score among finalists that beat the current model (E0) on BOTH top-5 net and neutral net with IC not dropping (t > -1); if none, the current model stays",
        "book_settings": "on the current model's development predictions: top-N family (N 3/5/8/10/15 x equal/inverse-vol/rank weights x bucket-demeaned or not) judged on top-5-book net; neutral family (20 combos: fraction 0.1-0.4 x inverse-vol/equal x full or dollar-only neutralising) judged on neutral net; plateau = net averaged with neighbours along the size axis; max drawdown must not exceed the current setting's",
        "confirmation": "once: Binance 2024-08-01 to 2026-11-25 and Hyperliquid 2025-03-12 to 2026-11-25; adopt the new setup for a book only if that book's net beats the current setup on BOTH windows",
        "configs": cs,
    }
    json.dump(proto, open(f"{HERE}/out/sweep_protocol.json", "w"), indent=1)
    print(len(cs), "configs;", sum(c["group"] == "A" for c in cs), "random model settings,", sum(c["group"] == "B" for c in cs), "setup changes")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "protocol":
        cmd_protocol()
    elif c == "screen":
        worker("s")
    elif c == "final":
        worker("f")
    elif c == "evalscreen":
        cmd_evalscreen()
    elif c == "evalfinal":
        cmd_evalfinal()
    elif c == "book":
        cmd_book()
    elif c == "confirm":
        cmd_confirm(sys.argv[2])
    else:
        cmd_evalconfirm()
