"""Long-history training.

  python3 blong.py prep        # Binance rows 2020..2026 (chunked) + HL rows, same portable features -> data/bhist/rows_*.npz
  python3 blong.py fit VARIANT # bfresh | A_hl | B_binance | C_pooled  -> out/predL_{VARIANT}.npz
  python3 blong.py eval1       # fresh test on Binance 2021-06 .. 2024-08
  python3 blong.py eval2       # HL comparison on the usual test bars
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B

HERE = os.path.dirname(os.path.abspath(__file__))
H = 18
HOUR = 3600 * 10 ** 9
PURGE = (H + 1) * 4 * HOUR
F1_FROM, F1_TO = pd.Timestamp("2021-06-01", tz="UTC"), pd.Timestamp("2024-08-01", tz="UTC")
CHUNKS = [("2020-01-01", "2021-06-01"), ("2021-06-01", "2024-08-01"), ("2024-08-01", "2025-08-01"), ("2025-08-01", "2026-12-01")]


def save(path, d):
    np.savez(path, **{k: (v.astype(str) if v.dtype == object else v) for k, v in d.items()})


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cmd_prep():
    t = time.time()
    W = B.load_binance()
    print("binance wide frames", W["close"].shape, W["close"].index[0], W["close"].index[-1], round(time.time() - t), "s", flush=True)
    rb, _ = B.binance_rows(W, CHUNKS)
    del W; gc.collect()
    save(f"{B.BH}/rows_binance.npz", rb)
    print("binance rows", rb["X"].shape, flush=True)
    rh, P, F = B.hl_rows()
    assert list(rh["names"]) == list(rb["names"]), "feature lists differ between venues"
    save(f"{B.BH}/rows_hl.npz", rh)
    print("hl rows", rh["X"].shape, "| features", len(rh["names"]), flush=True)


def subsample(t):
    return (t // (4 * HOUR)) % 3 == 0                       # every 3rd 4h bar (72h labels overlap heavily anyway)


def walk_forward(train, test, blocks, seeds=(0, 1, 2)):
    pred = np.full(len(test["t"]), np.nan)
    sub = subsample(train["t"]) & np.isfinite(train["y"])
    for k, (s, e) in enumerate(blocks):
        tr = sub & (train["t"] <= s - PURGE)
        te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        pred[te] = S.fit_predict("reg", train["X"][tr], train["y"][tr], test["X"][te], seeds=seeds)
        print(f"  block {k + 1}/{len(blocks)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())} test {int(te.sum())}", flush=True)
    return pred


def hl_t0():
    P = S.Panel("native", "4h")
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    return P.idx[t0].as_unit("ns").value, P.idx[-1].as_unit("ns").value + 4 * HOUR


def blocks_from(a, z, days):
    out, s = [], a
    while s < z:
        out.append((s, min(s + days * 24 * HOUR, z))); s += days * 24 * HOUR
    return out


def cmd_fit(variant):
    rb = load(f"{B.BH}/rows_binance.npz")
    t = time.time()
    if variant == "bfresh":
        test = {k: v[(rb["t"] >= F1_FROM.value) & (rb["t"] < F1_TO.value)] for k, v in rb.items() if k != "names"}
        pred = walk_forward(rb, test, blocks_from(F1_FROM.value, F1_TO.value, 60))
    elif variant == "bcont":                                  # same Binance walk-forward, continued over the HL period
        end = int(rb["t"].max()) + 4 * HOUR
        test = {k: v[rb["t"] >= F1_TO.value] for k, v in rb.items() if k != "names"}
        pred = walk_forward(rb, test, blocks_from(F1_TO.value, end, 60))
    else:
        rh = load(f"{B.BH}/rows_hl.npz")
        a, z = hl_t0()
        test = {k: v[rh["t"] >= a] for k, v in rh.items() if k != "names"}
        if variant == "A_hl":
            train = rh
        elif variant == "B_binance":
            train = rb
        else:
            train = {k: np.concatenate([rb[k], rh[k]]) for k in ("X", "y", "t")}
        pred = walk_forward(train, test, blocks_from(a, z, S.REFIT_DAYS))
    np.savez(f"{HERE}/out/predL_{variant}.npz", t=test["t"], sym=test["sym"], pred=pred, resx=test["resx"], bucket=test["bucket"])
    print(variant, "done", int(np.isfinite(pred).sum()), "predictions", round(time.time() - t), "s", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation helpers
def ic_rows(t, score, y, bucket, step_bars=H):
    """Per-bar Spearman IC of the bucket-demeaned score against y, on every step_bars-th bar."""
    df = pd.DataFrame({"t": t, "s": score, "y": y, "b": bucket}).dropna()
    bars = np.sort(df["t"].unique())
    df = df[df["t"].isin(set(bars[::step_bars]))].copy()                  # keep bars first: demeaning is per (bar, bucket)
    df["s"] = df["s"] - df.groupby(["t", "b"])["s"].transform("mean")
    g = df.groupby("t")
    ic = g.apply(lambda x: x["s"].rank().corr(x["y"].rank()) if len(x) >= 15 else np.nan, include_groups=False)
    return ic.dropna()


def to_wide(P, t, sym, v):
    Wd = np.full((len(P.idx), len(P.assets)), np.nan)
    ti = P.idx.get_indexer(pd.DatetimeIndex(pd.to_datetime(t, utc=True)).as_unit(P.idx.unit))
    col = {a: i for i, a in enumerate(P.assets)}
    ai = np.array([col.get(s, -1) for s in sym])
    ok = (ti >= 0) & (ai >= 0)
    Wd[ti[ok], ai[ok]] = v[ok]
    return Wd


def book_stats(P, Wt, a0, a1, Fd, b=6, delay=0):
    s = N.simulate(P, Wt, H, a0, a1, Fd=Fd, delay=delay)
    g, c, fu = s["gross"], s["cost"], s["fund"]; nf = g - c + fu; y = len(g) / (b * 365)
    st = N.stats(s, b)
    d = N.day(nf, b)
    return dict(gross=g.sum() / y * 100, cost=-c.sum() / y * 100, fund=fu.sum() / y * 100, net=nf.sum() / y * 100,
                sharpe=nf.mean() / nf.std() * np.sqrt(b * 365), t=d.mean() / d.std() * np.sqrt(len(d)), maxdd=st["maxdd"],
                beta_alt=st["beta_alt"], turn=st["turn_day"], fund_cov=st["fund_cov"]), nf


def cmd_eval1():
    z = np.load(f"{HERE}/out/predL_bfresh.npz", allow_pickle=False)
    t, sym, pred, resx, bucket = z["t"], z["sym"], z["pred"], z["resx"], z["bucket"]
    out = {"window": [str(F1_FROM.date()), str(F1_TO.date())]}
    ic = ic_rows(t, pred, resx, bucket)
    out["ic"] = dict(mean=round(float(ic.mean()), 4), t=round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2), n=len(ic))
    yrs = pd.to_datetime(ic.index, utc=True).year
    out["ic_by_year"] = {int(y): [round(float(ic[yrs == y].mean()), 4), int((yrs == y).sum())] for y in sorted(set(yrs))}
    print("IC", out["ic"], "by year", out["ic_by_year"], flush=True)
    # random weightings of the same rank features, same rows (calibration for this period)
    rb = load(f"{B.BH}/rows_binance.npz")
    m = (rb["t"] >= F1_FROM.value) & (rb["t"] < F1_TO.value)
    names = list(rb["names"]); xr = [i for i, n in enumerate(names) if n.startswith("xr_")]
    Xr = np.nan_to_num(rb["X"][m][:, xr]); rng = np.random.default_rng(31); null = []
    for i in range(100):
        sc = Xr @ rng.standard_normal(len(xr))
        x = ic_rows(rb["t"][m], sc, rb["resx"][m], rb["bucket"][m])
        null.append(abs(x.mean() / x.std() * np.sqrt(len(x))))
    null = np.array(null)
    out["random_weightings_abs_t"] = dict(p50=round(float(np.median(null)), 2), p95=round(float(np.percentile(null, 95)), 2),
                                          model_pctile=round(float((null < abs(out["ic"]["t"])).mean() * 100)))
    print("random weightings", out["random_weightings_abs_t"], flush=True)
    del rb, Xr; gc.collect()
    # books on the Binance panel
    W = B.load_binance()
    P = N.extend(B.BPanel(W, F1_FROM - pd.Timedelta(days=45), F1_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    Fd = B.binance_funding(P)
    Sg = N.bucket_demean(P, to_wide(P, t, sym, pred))
    a0 = int(P.idx.get_indexer([F1_FROM])[0]); a1 = int(P.idx.get_indexer([F1_TO])[0])
    yr_idx = P.idx[a0 + H:a1]
    for bn, fn in (("top5", N.book_top5), ("neutral", N.book_bucketed)):
        Wt = fn(P, Sg)
        r, nf = book_stats(P, Wt, a0, a1, Fd)
        r["net_delay_4h"] = book_stats(P, Wt, a0, a1, Fd, delay=1)[0]["net"]
        r["net_by_year"] = {int(y): round(float(nf[yr_idx.year == y].sum() * 100), 1) for y in sorted(set(yr_idx.year))}
        out[bn] = {k: (round(float(v), 2) if not isinstance(v, dict) else v) for k, v in r.items()}
        print(bn, json.dumps(out[bn]), flush=True)
        np.save(f"{HERE}/out/pnlL_bfresh_{bn}.npy", nf)
    out["weekly_idx"] = [d.strftime("%Y-%m-%d") for d in pd.Series(0.0, index=yr_idx).resample("W").sum().index]
    for bn in ("top5", "neutral"):
        nf = np.load(f"{HERE}/out/pnlL_bfresh_{bn}.npy")
        out[f"weekly_{bn}"] = [round(float(x), 1) for x in (pd.Series(nf, index=yr_idx).resample("W").sum().cumsum() * 100).values]
    out["btc_pct"] = round(float(np.expm1(np.log1p(P.fret.values[a0 + H:a1]).sum()) * 100), 1)
    out["alt_index_pct"] = round(float(np.expm1(np.log1p(P.altret.values[a0 + H:a1]).sum()) * 100), 1)
    out["universe_median"] = int(np.median(P.elig.values[a0:a1].sum(axis=1)))
    json.dump(out, open(f"{HERE}/out/results_bfresh.json", "w"), indent=1)


def cmd_eval2():
    P = N.extend(S.Panel("native", "4h")); b = P.bpd
    T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
    Fd, _ = N.load_funding(P); _, resx2 = N.targets2(P, H)
    preds = {"baseline (HL, original features)": N.bucket_demean(P, np.load(f"{HERE}/out/predhold_resn_H18.npy")),
             "HL + order flow (earlier)": N.bucket_demean(P, np.load(f"{HERE}/out/pred3_flow_H18.npy"))}
    for v, lab in (("A_hl", "A: HL only, portable"), ("B_binance", "B: Binance history"), ("C_pooled", "C: pooled")):
        p = f"{HERE}/out/predL_{v}.npz"
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            preds[lab] = N.bucket_demean(P, to_wide(P, z["t"], z["sym"], z["pred"]))
    bars = list(range(t0, T - H, H)); h = len(bars) // 2
    from scipy.stats import rankdata

    def icb(Sg):
        o = []
        for tt in bars:
            ok = np.isfinite(Sg[tt]) & np.isfinite(resx2[tt])
            o.append(np.corrcoef(rankdata(Sg[tt, ok]), rankdata(resx2[tt, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)
    refA = icb(preds["A: HL only, portable"]) if "A: HL only, portable" in preds else None
    out = {}; refnf = {}
    for lab, Sg in preds.items():
        x = icb(Sg); r = {"ic": np.nanmean(x), "ic_t": np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()),
                          "ic_h1": np.nanmean(x[:h]), "ic_h2": np.nanmean(x[h:])}
        if refA is not None:
            d = x - refA
            r["dIC_vs_A"] = np.nanmean(d); r["dIC_vs_A_t"] = np.nanmean(d) / (np.nanstd(d) + 1e-12) * np.sqrt(np.isfinite(d).sum())
        for bn, fn in (("top5", N.book_top5), ("neutral", N.book_bucketed)):
            st, nf = book_stats(P, fn(P, Sg), t0, T, Fd)
            r[f"{bn}_net"] = st["net"]; r[f"{bn}_sharpe"] = st["sharpe"]
            r[f"{bn}_net_delay"] = book_stats(P, fn(P, Sg), t0, T, Fd, delay=1)[0]["net"]
            if lab.startswith("A:"):
                refnf[bn] = nf
            if bn in refnf and not lab.startswith("A:"):
                dd = N.day(nf, b) - N.day(refnf[bn], b); r[f"{bn}_d_vs_A"] = dd.mean() * 365 * 100; r[f"{bn}_d_vs_A_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
        out[lab] = {k: round(float(v), 4) for k, v in r.items()}
        print(lab, json.dumps(out[lab]), flush=True)
    json.dump(out, open(f"{HERE}/out/results_long_hl.json", "w"), indent=1)




def cmd_evalc():
    """Binance, Aug 2024 to now (same walk-forward continued), plus IC by half-year over 2021-2026."""
    zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    zf = np.load(f"{HERE}/out/predL_bfresh.npz", allow_pickle=False)
    out = {}
    ic = ic_rows(zc["t"], zc["pred"], zc["resx"], zc["bucket"])
    out["ic"] = dict(mean=round(float(ic.mean()), 4), t=round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2), n=len(ic))
    both = pd.concat([ic_rows(zf["t"], zf["pred"], zf["resx"], zf["bucket"]), ic])
    ix = pd.to_datetime(both.index, utc=True)
    half = [f"{d.year}H{1 if d.month <= 6 else 2}" for d in ix]
    hs = pd.Series(both.values, index=half).groupby(level=0)
    out["ic_by_half"] = {k: [round(float(v.mean()), 4), round(float(v.mean() / v.std() * np.sqrt(len(v))), 2), len(v)] for k, v in hs}
    print("IC", out["ic"], flush=True)
    for k, v in out["ic_by_half"].items():
        print("  ", k, v, flush=True)
    W = B.load_binance()
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, F1_TO - pd.Timedelta(days=45), end))
    del W; gc.collect()
    Fd = B.binance_funding(P)
    Sg = N.bucket_demean(P, to_wide(P, zc["t"], zc["sym"], zc["pred"]))
    a0 = int(P.idx.get_indexer([F1_TO])[0]); a1 = len(P.idx)
    idx = P.idx[a0 + H:a1]
    for bn, fn in (("top5", N.book_top5), ("neutral", N.book_bucketed)):
        r, nf = book_stats(P, fn(P, Sg), a0, a1, Fd)
        r["net_by_half"] = {k: round(float(v * 100), 1) for k, v in pd.Series(nf, index=[f"{d.year}H{1 if d.month <= 6 else 2}" for d in idx]).groupby(level=0).sum().items()}
        out[bn] = {k: (round(float(v), 2) if not isinstance(v, dict) else v) for k, v in r.items()}
        print(bn, json.dumps(out[bn]), flush=True)
        np.save(f"{HERE}/out/pnlL_bcont_{bn}.npy", nf)
    out["weekly_idx"] = [d.strftime("%Y-%m-%d") for d in pd.Series(0.0, index=idx).resample("W").sum().index]
    for bn in ("top5", "neutral"):
        nf = np.load(f"{HERE}/out/pnlL_bcont_{bn}.npy")
        out[f"weekly_{bn}"] = [round(float(x), 1) for x in (pd.Series(nf, index=idx).resample("W").sum().cumsum() * 100).values]
    out["btc_pct"] = round(float(np.expm1(np.log1p(P.fret.values[a0 + H:a1]).sum()) * 100), 1)
    out["alt_index_pct"] = round(float(np.expm1(np.log1p(P.altret.values[a0 + H:a1]).sum()) * 100), 1)
    json.dump(out, open(f"{HERE}/out/results_bcont.json", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fit":
        cmd_fit(sys.argv[2])
    else:
        {"prep": cmd_prep, "eval1": cmd_eval1, "eval2": cmd_eval2, "evalc": cmd_evalc}[c]()
