"""Improvement program: development experiments on Binance 2021-06 .. 2024-08, then one confirmation.

  python3 improve.py prep            # extended Binance + HL rows (no positioning)
  python3 improve.py prep200         # top-200 universe rows (base features) for E5
  python3 improve.py preppos         # positioning columns for Binance + HL rows (after the metrics download)
  python3 improve.py fit NAME        # one development fit -> out/imp_{NAME}.npz
  python3 improve.py evaldev         # development read-out and decisions
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
import study as S, neutral as N, bpanel as B, bpanel2 as B2, blong as L

HERE = os.path.dirname(os.path.abspath(__file__))
HOUR = 3600 * 10 ** 9
DEV_FROM, DEV_TO = L.F1_FROM, L.F1_TO
CHUNKS = L.CHUNKS
RV2, RH2, R200 = f"{B.BH}/rows_v2.npz", f"{B.BH}/rows_hl_v2.npz", f"{B.BH}/rows_top200.npz"
RPOS, RHPOS = f"{B.BH}/rows_pos.npz", f"{B.BH}/rows_hl_pos.npz"
BASE_P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=1)
BIG_P = dict(BASE_P, n_estimators=500, num_leaves=63, max_depth=7, min_child_samples=1000)


def save(path, d):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:                                   # atomic: readers never see a half-written file
        np.savez(fh, **{k: (v.astype(str) if v.dtype == object else v) for k, v in d.items()})
    os.replace(tmp, path)


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep():
    W = B.load_binance()
    rb = B2.binance_rows(W, CHUNKS)
    del W; gc.collect()
    save(RV2, rb); print("binance v2", rb["X"].shape, flush=True)
    old = load(f"{B.BH}/rows_binance.npz")
    same = (len(old["t"]) == len(rb["t"])) and np.array_equal(old["t"], rb["t"]) and np.array_equal(old["sym"], rb["sym"])
    diff = float(np.nanmax(np.abs(old["X"] - rb["X"][:, :64]))) if same else None
    print("rows identical to the current model's:", same, "| max base-feature diff", diff, "| y18 equal", same and np.allclose(old["y"], rb["y18"], equal_nan=True), flush=True)
    del old, rb; gc.collect()
    rh, _ = B2.hl_rows()
    save(RH2, rh); print("hl v2", rh["X"].shape, flush=True)


def cmd_prep200():
    W = B.load_binance()
    r = B2.binance_rows(W, CHUNKS, topn=200, extended=False)
    save(R200, r); print("top-200 rows", r["X"].shape, flush=True)


def cmd_preppos():
    W = B.load_binance()
    rp = B2.binance_rows(W, CHUNKS, positioning=True)
    del W; gc.collect()
    rv = load(RV2)
    assert np.array_equal(rp["t"], rv["t"]) and np.array_equal(rp["sym"], rv["sym"]), "positioning rows do not line up"
    save(RPOS, {"X": rp["X"], "names": rp["names"]}); print("binance positioning", rp["X"].shape,
                                                             "coverage in dev", round(float(np.isfinite(rp["X"][(rv["t"] >= DEV_FROM.value) & (rv["t"] < DEV_TO.value), 0]).mean()), 3), flush=True)
    rh, _ = B2.hl_rows(positioning=True)
    rhv = load(RH2)
    assert np.array_equal(rh["t"], rhv["t"]) and np.array_equal(rh["sym"], rhv["sym"]), "HL positioning rows do not line up"
    save(RHPOS, {"X": rh["X"], "names": rh["names"]}); print("hl positioning", rh["X"].shape, flush=True)


# ------------------------------------------------------------------------------------------------ models
def fit_model(kind, Xtr, ytr, ttr, Xte, seeds=(0, 1, 2)):
    out = np.zeros(len(Xte))
    for s in seeds:
        if kind == "reg":
            out += lgb.LGBMRegressor(random_state=s, **BASE_P).fit(Xtr, ytr).predict(Xte)
        elif kind == "big":
            out += lgb.LGBMRegressor(random_state=s, **BIG_P).fit(Xtr, ytr).predict(Xte)
        elif kind == "clf":
            out += lgb.LGBMClassifier(random_state=s, **BASE_P).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        elif kind == "rank":                                       # two LambdaRank models: one for the top, one for the bottom
            order = np.argsort(ttr, kind="stable")
            X, y, t = Xtr[order], ytr[order], ttr[order]
            _, start, cnt = np.unique(t, return_index=True, return_counts=True)
            grade_up = np.empty(len(y), dtype=int); grade_dn = np.empty(len(y), dtype=int)
            for a, c in zip(start, cnt):
                r = y[a:a + c].argsort().argsort() / max(c - 1, 1)
                grade_up[a:a + c] = np.minimum((r * 5).astype(int), 4)
                grade_dn[a:a + c] = 4 - grade_up[a:a + c]
            rp = dict(BASE_P); rp.pop("subsample"); rp.pop("subsample_freq")
            up = lgb.LGBMRanker(random_state=s, objective="lambdarank", **rp).fit(X, grade_up, group=cnt)
            dn = lgb.LGBMRanker(random_state=s, objective="lambdarank", **rp).fit(X, grade_dn, group=cnt)
            out += up.predict(Xte) - dn.predict(Xte)
    return out / len(seeds)


def walk_forward(train, test, cols, ykey, kind, purge_bars, blocks, seeds=(0, 1, 2)):
    pred = np.full(len(test["t"]), np.nan)
    sub = L.subsample(train["t"]) & np.isfinite(train[ykey])
    purge = purge_bars * 4 * HOUR
    for k, (s, e) in enumerate(blocks):
        tr = sub & (train["t"] <= s - purge)
        te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        pred[te] = fit_model(kind, train["X"][tr][:, cols], train[ykey][tr], train["t"][tr], test["X"][te][:, cols], seeds)
        print(f"  block {k + 1}/{len(blocks)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())} test {int(te.sum())}", flush=True)
    return pred


def colsets(names):
    names = list(names)
    base = list(range(64))
    fund = [i for i, n in enumerate(names) if "fund_" in n]
    age = [i for i, n in enumerate(names) if n in ("age", "xr_age")]
    return {"base": base, "base+fund": base + fund, "base+fund+age": base + fund + age}


VARIANTS = {   # name: (rows, column set, target, model, purge bars)
    "E0_baseline": ("v2", "base", "y18", "reg", 19),
    "E1_squeeze": ("v2", "base+fund+age", "sq18", "clf", 19),
    "E2a_funding": ("v2", "base+fund", "y18", "reg", 19),
    "E2b_positioning": ("v2+pos", "base+pos", "y18", "reg", 19),
    "E2c_net_target": ("v2", "base+fund", "ynet18", "reg", 19),
    "E3_h24": ("v2", "base", "y6", "reg", 7),
    "E3_h7d": ("v2", "base", "y42", "reg", 43),
    "E4a_bigger": ("v2", "base", "y18", "big", 19),
    "E4b_ranking": ("v2", "base", "y18", "rank", 19),
    "E5_top200": ("top200", "base", "y18", "reg", 19),
}


def get_rows(kind):
    if kind == "top200":
        return load(R200)
    r = load(RV2)
    if kind == "v2+pos":
        p = load(RPOS)
        r["X"] = np.hstack([r["X"][:, :64], p["X"]]); r["names"] = np.concatenate([r["names"][:64], p["names"]])
    return r


def cmd_fit(name):
    rows_kind, cset, ykey, kind, purge = VARIANTS[name]
    r = get_rows(rows_kind)
    cols = list(range(r["X"].shape[1])) if cset == "base+pos" else colsets(r["names"])[cset]
    test = {k: v[(r["t"] >= DEV_FROM.value) & (r["t"] < DEV_TO.value)] for k, v in r.items() if k != "names"}
    t0 = time.time()
    pred = walk_forward(r, test, cols, ykey, kind, purge, L.blocks_from(DEV_FROM.value, DEV_TO.value, 60))
    np.savez(f"{HERE}/out/imp_{name}.npz", t=test["t"], sym=test["sym"], pred=pred)
    print(name, "done", int(np.isfinite(pred).sum()), "predictions,", len(cols), "features,", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation helpers
def veto_books(P, Sg, R, q=0.2):
    """Same books, but coins in the top q of predicted squeeze risk at that bar may not be shorted."""
    T, Na = Sg.shape
    veto = np.zeros((T, Na), dtype=bool)
    for t in range(T):
        ok = np.isfinite(R[t]) & np.isfinite(Sg[t])
        if ok.sum() >= 15:
            ids = np.nonzero(ok)[0]
            k = int(np.ceil(len(ids) * q))
            veto[t, ids[np.argsort(-R[t, ids])[:k]]] = True
    W5 = np.zeros((T, Na))
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sg[t]))[0]
        if len(ids) < 15:
            continue
        o = ids[np.argsort(Sg[t, ids])]
        W5[t, o[-5:]] = 0.1
        sh = [i for i in o if not veto[t, i]][:5]
        W5[t, sh] = -0.1
    # neutral book with the same veto on the short side
    Wn = np.zeros((T, Na)); bk, sig = P.bucket.values, P.sigma.values
    ex = {"one": np.ones((T, Na)), "bf": np.nan_to_num(P.bf.values), "ba": np.nan_to_num(P.ba.values)}
    for t in range(T):
        ok = np.isfinite(Sg[t]) & np.isfinite(bk[t])
        if ok.sum() < 15:
            continue
        w = np.zeros(Na)
        for k in range(N.NB):
            ids = np.nonzero(ok & (bk[t] == k))[0]
            if len(ids) < 4:
                continue
            o = ids[np.argsort(Sg[t, ids])]; n = max(1, int(round(len(ids) * 0.2)))
            w[o[-n:]] = 1.0 / sig[t, o[-n:]]
            sh = [i for i in o if not veto[t, i]][:n]
            w[sh] = -1.0 / sig[t, sh]
        held = np.nonzero(w)[0]
        if len(held) < 8:
            continue
        lw, sw = w[held] > 0, w[held] < 0
        if not lw.any() or not sw.any():
            continue
        w0 = w[held].copy(); w0[lw] *= 0.5 / w0[lw].sum(); w0[sw] *= -0.5 / w0[sw].sum()
        Bm = np.column_stack([ex[k][t, held] for k in ("one", "bf", "ba")])
        w1 = w0 - Bm @ np.linalg.lstsq(Bm, w0, rcond=None)[0]
        Wn[t, held] = w1 / np.abs(w1).sum()
    return W5, Wn


def rank_mix(P, mats):
    """Average of per-bar percentile ranks among eligible coins."""
    out = np.zeros(mats[0].shape); cnt = np.zeros(mats[0].shape)
    el = P.elig.values
    for M in mats:
        R = pd.DataFrame(np.where(el, M, np.nan)).rank(axis=1, pct=True).values
        out += np.nan_to_num(R); cnt += np.isfinite(R)
    return np.where(cnt == len(mats), out / np.maximum(cnt, 1), np.nan)


def segments(nf, idx, b=6):
    s = pd.Series(nf, index=idx)
    seg = {"2021 Jun-Dec": ("2021-06-01", "2022-01-01"), "2022": ("2022-01-01", "2023-01-01"),
           "2023": ("2023-01-01", "2024-01-01"), "2024 Jan-Jul": ("2024-01-01", "2024-08-01")}
    return {k: float(s.loc[a:z].sum() * 100) for k, (a, z) in seg.items()}


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, DEV_FROM - pd.Timedelta(days=45), DEV_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    Fd = B.binance_funding(P); _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.get_indexer([DEV_FROM])[0]); a1 = int(P.idx.get_indexer([DEV_TO])[0])
    bars = list(range(a0, a1 - 18, 18)); idx = P.idx[a0 + 18:a1]
    wide = {}
    for name in VARIANTS:
        p = f"{HERE}/out/imp_{name}.npz"
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False); wide[name] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    out = {"available": list(wide)}
    z = np.load(f"{HERE}/out/predL_bfresh.npz", allow_pickle=False)
    bf = L.to_wide(P, z["t"], z["sym"], z["pred"])
    out["determinism_E0_vs_earlier_run_max_abs_diff"] = float(np.nanmax(np.abs(wide["E0_baseline"] - bf)))
    from scipy.stats import rankdata

    def icb(Sg):
        o = []
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)

    def books(Sg, veto=None):
        if veto is None:
            return {"top5": N.book_top5(P, Sg), "neutral": N.book_bucketed(P, Sg)}
        W5, Wn = veto_books(P, Sg, veto)
        return {"top5": W5, "neutral": Wn}

    S0 = N.bucket_demean(P, wide["E0_baseline"]); ic0 = icb(S0)
    sig = {"E0_baseline": (S0, None)}
    for name in wide:
        if name in ("E0_baseline", "E1_squeeze", "E3_h24", "E3_h7d"):
            continue
        sig[name] = (N.bucket_demean(P, wide[name]), None)
    if "E1_squeeze" in wide:
        sig["E1_squeeze"] = (S0, wide["E1_squeeze"])
    if "E3_h24" in wide and "E3_h7d" in wide:
        sig["E3_blend"] = (N.bucket_demean(P, rank_mix(P, [wide["E0_baseline"], wide["E3_h24"], wide["E3_h7d"]])), None)
    ref = {}
    for name, (Sg, veto) in sig.items():
        x = icb(Sg); d = x - ic0
        r = {"ic": np.nanmean(x), "ic_t": np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()),
             "dIC": np.nanmean(d), "dIC_t": (np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if name != "E0_baseline" else 0.0}
        for bn, Wt in books(Sg, veto).items():
            st, nf = L.book_stats(P, Wt, a0, a1, Fd)
            r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"], r[f"{bn}_fund"] = st["net"], st["sharpe"], st["maxdd"], st["fund"]
            seg = segments(nf, idx); r[f"{bn}_segments"] = seg
            if name == "E0_baseline":
                ref[bn] = (nf, seg, st)
            else:
                dd = N.day(nf, b=6) - N.day(ref[bn][0], b=6)
                r[f"{bn}_d_net"] = dd.mean() * 365 * 100; r[f"{bn}_d_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
                r[f"{bn}_segments_better"] = int(sum(seg[k] > ref[bn][1][k] for k in seg))
        if veto is not None:
            sq = np.where(P.elig.values, wide["E1_squeeze"], np.nan)
            lab = B2.targets(P, Fd)["sq18"].values
            m = np.isfinite(sq) & np.isfinite(lab)
            from sklearn.metrics import roc_auc_score
            r["squeeze_auc"] = roc_auc_score(lab[m], sq[m]); r["squeeze_base_rate"] = float(lab[m].mean())
        out[name] = {k: (round(float(v), 4) if not isinstance(v, dict) else {kk: round(vv, 1) for kk, vv in v.items()}) for k, v in r.items()}
        print(name, json.dumps(out[name]), flush=True)
    # decisions, exactly as frozen in out/improve_protocol.json
    e0 = out["E0_baseline"]; dec = {}
    for name in ("E2a_funding", "E2b_positioning", "E3_blend", "E4a_bigger", "E4b_ranking", "E5_top200"):
        if name in out:
            o = out[name]; dec[name] = bool(o["dIC_t"] >= 2.0 and o["top5_net"] >= e0["top5_net"])
    for name in ("E1_squeeze", "E2c_net_target"):
        if name in out:
            o = out[name]; dec[name] = bool(o["top5_net"] > e0["top5_net"] and o["top5_maxdd"] <= e0["top5_maxdd"] and o["top5_segments_better"] >= 3)
    out["decisions"] = dec
    print("DECISIONS", dec, flush=True)
    json.dump(out, open(f"{HERE}/out/results_improve_dev.json", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fit":
        cmd_fit(sys.argv[2])
    else:
        {"prep": cmd_prep, "prep200": cmd_prep200, "preppos": cmd_preppos, "evaldev": cmd_evaldev}[c]()
