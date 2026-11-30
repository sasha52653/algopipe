"""Items 4 and 5: tail-focused training and new information (5-minute intrabar features, listing age).
Developed on Binance 2021-06..2024-08 against E0 (current model); rules in out/tails_protocol.json, frozen before fitting.

  python3 tails.py protocol
  python3 tails.py prepz        # unclipped targets aligned to the existing rows -> rows_z.npz, rows_hl_z.npz
  python3 tails.py prepk5       # intrabar features from data/bhist/k5 -> rows_k5.npz, rows_hl_k5.npz
  python3 tails.py fit NAME     # development fit -> out/tl_{NAME}.npz
  python3 tails.py evaldev      # -> out/results_tails_dev.json
  python3 tails.py confirm WHERE / evalconfirm   # combined adopted model on binance | hl -> out/results_tails_confirm.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
import study as S, neutral as N, bpanel as B, bpanel2 as B2, blong as L, improve as I

HERE = os.path.dirname(os.path.abspath(__file__))
HOUR = I.HOUR
RZ, RHZ, RK, RHK = (f"{B.BH}/rows_{n}.npz" for n in ("z", "hl_z", "k5", "hl_k5"))
K5 = ["rv", "rmax", "rv_up", "r3", "vmax_share", "absimb", "vwap_dev", "eff"]
VARIANTS = {   # name: (extra columns, target, model)
    "T1_clip6": ("", "clip6", "reg"), "T2_noclip": ("", "clip20", "reg"), "T3_absweight": ("", "y18", "wreg"),
    "T4_tailclf": ("", "tails", "clf2"), "F1_intrabar": ("k5", "y18", "reg"), "F2_age": ("age", "y18", "reg"),
}


# ------------------------------------------------------------------------------------------------ prep
def zraw(P):
    lc = np.log(P.close); fwd = lc.shift(-18) - lc
    fwd_a = P.a.rolling(18, min_periods=18).sum().shift(-18)
    res2 = (fwd - P.bf.mul(fwd[P.factor], axis=0) - P.ba.mul(fwd_a, axis=0)).where(P.elig)
    return pd.DataFrame(N.bucket_demean(P, res2 / (P.sigma * np.sqrt(18))), index=P.idx, columns=P.assets)


def load_k5(P, src):
    d = {c: {} for c in K5}
    for a in P.assets:
        p = src.get(a)
        if p and os.path.exists(p) and os.path.getsize(p) > 100:
            df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True)
            df = df[~df.index.duplicated()].reindex(P.idx)
            for c in K5:
                d[c][a] = df[c]
    return {c: pd.DataFrame(v, index=P.idx).reindex(columns=P.assets) for c, v in d.items()}


def k5_feats(P, M):
    r1 = lambda x, n: x.rolling(n, min_periods=max(2, n // 2))
    rv1, rv3, rv7 = r1(M["rv"], 6).sum(), r1(M["rv"], 18).sum(), r1(M["rv"], 42).sum()
    F = {}
    F["k5_jump_1d"] = r1(M["rmax"], 6).max() ** 2 / rv1
    F["k5_jump_3d"] = r1(M["rmax"], 18).max() ** 2 / rv3
    F["k5_rvratio"] = np.log(np.sqrt(r1(M["rv"], 6).mean()) / P.sigma)           # 5-minute vs 4-hour volatility
    F["k5_upshare_1d"] = r1(M["rv_up"], 6).sum() / rv1
    F["k5_upshare_3d"] = r1(M["rv_up"], 18).sum() / rv3
    F["k5_skew_3d"] = r1(M["r3"], 18).sum() / rv3 ** 1.5
    F["k5_vburst_1d"] = r1(M["vmax_share"], 6).mean()
    F["k5_absimb_1d"] = r1(M["absimb"], 6).mean()
    F["k5_vwapdev"] = M["vwap_dev"] / P.sigma
    F["k5_vwapdev_1d"] = r1(M["vwap_dev"], 6).mean() / P.sigma
    F["k5_eff_1d"] = r1(M["eff"], 6).mean()
    F["k5_rvchg"] = np.log(rv1 * 7 / rv7)
    el = P.elig
    for k in list(F):
        F[k] = F[k].replace([np.inf, -np.inf], np.nan)
        F["xr_" + k] = F[k].where(el).rank(axis=1, pct=True) - 0.5
    return F


def _binance(fn_feats):
    W = B.load_binance(); parts = []
    for a, z in I.CHUNKS:
        a, z = pd.Timestamp(a, tz="UTC"), pd.Timestamp(z, tz="UTC")
        P = N.extend(B.BPanel(W, a - pd.Timedelta(days=45), z + pd.Timedelta(days=10)))
        F, T = fn_feats(P, "binance")
        parts.append(B2.stack(P, F, T, a, z)); print("chunk", a.date(), len(parts[-1]["t"]), flush=True)
        del P, F, T; gc.collect()
    del W; gc.collect()
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "names"}; out["names"] = parts[0]["names"]
    ref = I.load(I.RV2); assert np.array_equal(out["t"], ref["t"]) and np.array_equal(out["sym"], ref["sym"]), "rows do not line up"
    return out


def _hl(fn_feats):
    P = N.extend(S.Panel("native", "4h"))
    F, T = fn_feats(P, "hl")
    out = B2.stack(P, F, T, P.idx[0], P.idx[-1] + pd.Timedelta(hours=4))
    ref = I.load(I.RH2); assert np.array_equal(out["t"], ref["t"]) and np.array_equal(out["sym"], ref["sym"]), "HL rows do not line up"
    return out


def cmd_prepz():
    f = lambda P, where: ({"one": pd.DataFrame(1.0, index=P.idx, columns=P.assets)}, {"zraw": zraw(P)})
    rb = _binance(f); I.save(RZ, {"zraw": rb["zraw"]})
    y = I.load(I.RV2)["y18"]; m = np.isfinite(y) & np.isfinite(rb["zraw"])
    print("clip(zraw, 4) equals the current target:", bool(np.allclose(np.clip(rb["zraw"][m], -4, 4), y[m], atol=1e-4)),
          "| share beyond 4:", round(float((np.abs(rb["zraw"][m]) > 4).mean()), 4), "beyond 6:", round(float((np.abs(rb["zraw"][m]) > 6).mean()), 4), flush=True)
    rh = _hl(f); I.save(RHZ, {"zraw": rh["zraw"]}); print("prepz done", flush=True)


def cmd_prepk5():
    mp = {k: v["symbol"] for k, v in json.load(open(f"{HERE}/data/bnc/map.json")).items() if v}

    def f(P, where):
        src = {a: f"{B.BH}/k5/{a if where == 'binance' else mp.get(a, '-')}.csv" for a in P.assets}
        return k5_feats(P, load_k5(P, src)), {}
    rb = _binance(f); I.save(RK, {"X": rb["X"], "names": rb["names"]})
    t = I.load(I.RV2)["t"]; dev = (t >= I.DEV_FROM.value) & (t < I.DEV_TO.value)
    print("binance k5", rb["X"].shape, "coverage dev", round(float(np.isfinite(rb["X"][dev, 0]).mean()), 3),
          "recent", round(float(np.isfinite(rb["X"][t >= I.DEV_TO.value, 0]).mean()), 3), flush=True)
    rh = _hl(f); I.save(RHK, {"X": rh["X"], "names": rh["names"]})
    print("hl k5", rh["X"].shape, "coverage", round(float(np.isfinite(rh["X"][:, 0]).mean()), 3), flush=True)


# ------------------------------------------------------------------------------------------------ fitting
def assemble(where, extra):
    """Rows for 'binance' or 'hl' with the base 64 columns plus the requested extras ('k5', 'age', 'k5+age' or '')."""
    r = I.load(I.RV2 if where == "binance" else I.RH2)
    X = [r["X"][:, :64]]
    if "age" in extra:
        X.append(r["X"][:, [i for i, n in enumerate(r["names"]) if n in ("age", "xr_age")]])
    if "k5" in extra:
        X.append(I.load(RK if where == "binance" else RHK)["X"])
    r["X"] = np.hstack(X) if len(X) > 1 else X[0]
    r["zraw"] = I.load(RZ if where == "binance" else RHZ)["zraw"]
    return r


def make_target(r, tkey):
    if tkey == "y18":
        return r["y18"].astype(float)
    if tkey.startswith("clip"):
        return np.clip(r["zraw"].astype(float), -float(tkey[4:]), float(tkey[4:]))
    pct = pd.Series(r["zraw"]).groupby(r["t"]).rank(pct=True).values                # 'tails': per-bar percentile
    return pct


def fit_predict(kind, Xtr, ytr, Xte, seeds=(0, 1, 2)):
    out = np.zeros(len(Xte))
    for s in seeds:
        if kind == "reg":
            out += lgb.LGBMRegressor(random_state=s, **I.BASE_P).fit(Xtr, ytr).predict(Xte)
        elif kind == "wreg":
            out += lgb.LGBMRegressor(random_state=s, **I.BASE_P).fit(Xtr, ytr, sample_weight=0.5 + np.abs(ytr)).predict(Xte)
        else:                                            # clf2: P(top 10%) - P(bottom 10%)
            up = lgb.LGBMClassifier(random_state=s, **I.BASE_P).fit(Xtr, (ytr >= 0.9).astype(int)).predict_proba(Xte)[:, 1]
            dn = lgb.LGBMClassifier(random_state=s, **I.BASE_P).fit(Xtr, (ytr <= 0.1).astype(int)).predict_proba(Xte)[:, 1]
            out += up - dn
    return out / len(seeds)


def walk(train, y, test, kind, blocks):
    pred = np.full(len(test["t"]), np.nan)
    sub = L.subsample(train["t"]) & np.isfinite(y); purge = 19 * 4 * HOUR
    for s, e in blocks:
        tr = sub & (train["t"] <= s - purge); te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        pred[te] = fit_predict(kind, train["X"][tr], y[tr], test["X"][te])
    return pred


def cmd_fit(name):
    extra, tkey, kind = VARIANTS[name]
    r = assemble("binance", extra); y = make_target(r, tkey)
    m = (r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)
    test = {k: r[k][m] for k in ("X", "t", "sym")}
    t0 = time.time()
    pred = walk(r, y, test, kind, L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, 60))
    np.savez(f"{HERE}/out/tl_{name}.npz", t=test["t"], sym=test["sym"], pred=pred)
    print(name, "done", r["X"].shape[1], "features", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation
def compare(P, Fd, a0, a1, sigs, seg_fn=None):
    """sigs: ordered dict name -> wide raw predictions; the first is the reference."""
    from scipy.stats import rankdata
    _, resx2 = N.targets2(P, 18)
    bars = list(range(a0, a1 - 18, 18)); idx = P.idx[a0 + 18:a1]
    out, ref = {}, {}
    for k, (name, raw) in enumerate(sigs.items()):
        Sg = N.bucket_demean(P, raw)
        x = np.array([np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if (ok := np.isfinite(Sg[t]) & np.isfinite(resx2[t])).sum() >= 15 else np.nan for t in bars])
        r = {"ic": np.nanmean(x), "ic_t": np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum())}
        o = np.argsort(Sg, axis=1)
        if k:
            d = x - ref["ic"]; r["dIC"] = np.nanmean(d); r["dIC_t"] = np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())
        else:
            ref["ic"] = x
        for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
            st, nf = L.book_stats(P, Wt, a0, a1, Fd)
            r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"], r[f"{bn}_fund"] = st["net"], st["sharpe"], st["maxdd"], st["fund"]
            seg = seg_fn(nf, idx) if seg_fn else {}
            r[f"{bn}_segments"] = seg
            if k == 0:
                ref[bn] = (nf, seg)
            else:
                dd = N.day(nf, 6) - N.day(ref[bn][0], 6)
                r[f"{bn}_d_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
                r[f"{bn}_segments_better"] = int(sum(seg[s] > ref[bn][1][s] for s in seg))
        out[name] = {kk: (round(float(v), 4) if not isinstance(v, dict) else {a: round(b, 1) for a, b in v.items()}) for kk, v in r.items()}
        print(name, json.dumps(out[name]), flush=True)
    return out


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5))); del W; gc.collect()
    Fd = B.binance_funding(P)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    sigs = {}
    for name, path in [("E0_current", "imp_E0_baseline")] + [(n, f"tl_{n}") for n in VARIANTS]:
        if os.path.exists(f"{HERE}/out/{path}.npz"):
            z = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False); sigs[name] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    out = compare(P, Fd, a0, a1, sigs, I.segments)
    e0 = out["E0_current"]; dec = {}
    for n in VARIANTS:
        if n not in out:
            continue
        o = out[n]
        if n.startswith("T"):
            dec[n] = bool(o["top5_net"] > e0["top5_net"] and o["top5_maxdd"] <= e0["top5_maxdd"] and o["top5_segments_better"] >= 3)
        else:
            dec[n] = bool(o["dIC_t"] >= 2.0 and o["top5_net"] >= e0["top5_net"])
    out["decisions"] = dec
    json.dump(out, open(f"{HERE}/out/results_tails_dev.json", "w"), indent=1); print("DECISIONS", dec, flush=True)


# ------------------------------------------------------------------------------------------------ confirmation
def spec():
    d = json.load(open(f"{HERE}/out/results_tails_dev.json")); dec = d["decisions"]
    extra = "+".join(x for x, n in (("k5", "F1_intrabar"), ("age", "F2_age")) if dec.get(n))
    ts = [n for n in VARIANTS if n.startswith("T") and dec.get(n)]
    t = max(ts, key=lambda n: d[n]["top5_net"]) if ts else None
    return dict(extra=extra, target=VARIANTS[t][1] if t else "y18", kind=VARIANTS[t][2] if t else "reg", tail_variant=t)


def cmd_confirm(where):
    sp = spec()
    if not sp["extra"] and not sp["tail_variant"]:
        print("nothing adopted", flush=True); return
    rb = assemble("binance", sp["extra"]); yb = make_target(rb, sp["target"])
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: rb[k][rb["t"] >= a] for k in ("X", "t", "sym")}; train, y, days = rb, yb, 60
    else:
        rh = assemble("hl", sp["extra"]); a, z = L.hl_t0()
        test = {k: rh[k][rh["t"] >= a] for k in ("X", "t", "sym")}
        train = {"X": np.concatenate([rb["X"], rh["X"]]), "t": np.concatenate([rb["t"], rh["t"]])}
        y = np.concatenate([yb, make_target(rh, sp["target"])]); days = 30
    pred = walk(train, y, test, sp["kind"], L.blocks_from(a, z, days))
    np.savez(f"{HERE}/out/tlc_{where}.npz", t=test["t"], sym=test["sym"], pred=pred); print("confirm", where, "done", flush=True)


def cmd_evalconfirm():
    sp = spec(); res = {"spec": sp}
    W = B.load_binance(); zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    zn = np.load(f"{HERE}/out/tlc_binance.npz", allow_pickle=False)
    res["binance_2024_2026"] = compare(P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx),
                                       {"current": L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), "new": L.to_wide(P, zn["t"], zn["sym"], zn["pred"])})
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False); zn = np.load(f"{HERE}/out/tlc_hl.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = compare(P, Fd, t0, len(P.idx), {"current": L.to_wide(P, z["t"], z["sym"], z["pred"]), "new": L.to_wide(P, zn["t"], zn["sym"], zn["pred"])})
    json.dump(res, open(f"{HERE}/out/results_tails_confirm.json", "w"), indent=1)


def cmd_protocol():
    json.dump({
        "frozen_at": "2026-11-27, before any fit",
        "development": "Binance 2021-06-01..2024-08-01, same walk-forward as E0 (3 seeds, refit every 60 days), compared with E0",
        "tail_variants (item 5)": {"T1_clip6": "target clipped at +-6 instead of +-4", "T2_noclip": "target clipped at +-20 (effectively none)",
                                   "T3_absweight": "training rows weighted by 0.5 + |target|",
                                   "T4_tailclf": "two classifiers, P(top 10% of the bar) - P(bottom 10%): separate models for the long and the short tail"},
        "information_variants (item 4)": {"F1_intrabar": "24 features from 5-minute bars: jumps, 5m-vs-4h volatility, up-variance share, skew, volume bursts, flow imbalance, VWAP deviation, path efficiency (+ ranks)",
                                          "F2_age": "listing age and its rank"},
        "rule_T": "adopt if top-5 net > E0 AND top-5 max drawdown <= E0 AND top-5 better in >= 3 of 4 periods (IC is not required to rise: these aim at the extremes)",
        "rule_F": "adopt if paired IC gain t >= 2 AND top-5 net >= E0",
        "combination": "adopted F features are all added; if several T variants pass, the one with the highest top-5 net is used",
        "confirmation": "once, combined model vs current on Binance 2024-08..2026-11 and Hyperliquid 2025-03..2026-11; both windows have been used before in this project",
        "not_testable_here": "liquidation history, unlock calendars (no public archive), Binance->HL lead-lag (no long history)"},
        open(f"{HERE}/out/tails_protocol.json", "w"), indent=1)
    print("protocol written")


if __name__ == "__main__":
    c = sys.argv[1]
    {"protocol": cmd_protocol, "prepz": cmd_prepz, "prepk5": cmd_prepk5, "evaldev": cmd_evaldev, "evalconfirm": cmd_evalconfirm,
     "fit": lambda: cmd_fit(sys.argv[2]), "confirm": lambda: cmd_confirm(sys.argv[2])}[c]()
