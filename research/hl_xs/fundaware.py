"""Funding-aware variants (72h hold).
  V1: baseline price model, ranking adjusted by expected funding over the hold (trailing 3d rate), no retraining
  V2: model retrained with funding features on a target net of realised funding
Usage: python3 fundaware.py fit | eval
"""
import json, sys, numpy as np, pandas as pd
import study as S, neutral as N

H = 18


def setup():
    P = N.extend(S.Panel("native", "4h")); b = P.bpd
    Fd, have = N.load_funding(P)
    Fw = pd.DataFrame(Fd, index=P.idx, columns=P.assets)          # funding paid by longs during the bar ending at t
    f1d = Fw.rolling(b, min_periods=b // 2).mean()
    f3d = Fw.rolling(3 * b, min_periods=b).mean()
    f7d = Fw.rolling(7 * b, min_periods=3 * b).mean()
    drag = f3d * H / (P.sigma * np.sqrt(H))                       # expected funding over the hold, in vol units
    FF = {"fund_1b": Fw * 1e4, "fund_1d": f1d * 1e4, "fund_3d": f3d * 1e4, "fund_7d": f7d * 1e4, "fund_drag": drag,
          "fund_chg": (f1d - f7d) * 1e4}
    for n in ("fund_3d", "fund_drag", "fund_chg"):
        FF["xr_" + n] = FF[n].where(P.elig).rank(axis=1, pct=True) - 0.5
    return P, Fd, Fw, f3d, drag, FF


def target_net(P, Fw):
    """Forward return residual to BTC + alt index, minus funding paid over the hold; vol-scaled, bucket-demeaned."""
    lc = np.log(P.close)
    fwd = lc.shift(-H) - lc
    fwd_a = P.a.rolling(H, min_periods=H).sum().shift(-H)
    res2 = (fwd - P.bf.mul(fwd[P.factor], axis=0) - P.ba.mul(fwd_a, axis=0)).where(P.elig)
    ffwd = Fw.fillna(0.0).rolling(H, min_periods=H).sum().shift(-H)
    net = res2 - ffwd
    z = net / (P.sigma * np.sqrt(H))
    return pd.DataFrame(np.clip(N.bucket_demean(P, z), -4, 4), index=P.idx, columns=P.assets), N.bucket_demean(P, net), ffwd


if __name__ == "__main__":
    P, Fd, Fw, f3d, drag, FF = setup(); b = P.bpd
    T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
    if sys.argv[1] == "fit":
        F = P.features(); F.update(FF)
        tnet, _, _ = target_net(P, Fw)
        ti, ai, X, names, cols = S.stack(P, F, {"net": tnet})
        print("rows", X.shape, "funding feature NaN share", round(float(np.isnan(X[:, names.index('fund_3d')]).mean()), 4), flush=True)
        pred, _ = S.walk_forward(P, ti, X, cols["net"], "reg", H, T)
        np.save("out/predfa_net_H18.npy", S.to_wide(P, ti, ai, pred))
        import lightgbm as lgb
        tr = (ti <= t1 - 2 * H) & np.isfinite(cols["net"])
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500, subsample=0.7,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, random_state=0).fit(X[tr], cols["net"][tr])
        imp = m.booster_.feature_importance(importance_type="gain"); imp = imp / imp.sum()
        top = [(names[i], round(float(imp[i]) * 100, 1)) for i in np.argsort(-imp)[:10]]
        fshare = round(float(sum(imp[i] for i, n in enumerate(names) if "fund" in n) * 100), 1)
        json.dump({"top": top, "funding_feature_gain_share_pct": fshare}, open("out/fa_importance.json", "w"))
        print("fit done", top, "funding share", fshare, flush=True)
        sys.exit()

    ann = np.sqrt(b * 365); out = {}
    base = np.load("out/predhold_resn_H18.npy")
    v2 = np.load("out/predfa_net_H18.npy")
    sig = {"V0_baseline": N.bucket_demean(P, base),
           "V1_explicit_adj": N.bucket_demean(P, base - drag.values),
           "V2_retrained": N.bucket_demean(P, v2)}
    # funding persistence: does the trailing 3d rate predict funding over the next 72h?
    _, netx, ffwd = target_net(P, Fw)
    bars = list(range(t0, t1 - 2 * H, H))
    out["funding_persistence_rank_ic"] = round(float(np.mean(N.ic_series(np.where(P.elig.values, f3d.values, np.nan), ffwd.where(P.elig).values, bars))), 3)
    print("funding persistence IC", out["funding_persistence_rank_ic"])
    day = lambda x: N.day(x, b)
    for wname, (a0, a1) in {"dev": (t0, t1 - H), "last90": (t1 - H, T)}.items():
        ref = {}
        for sname, Sg in sig.items():
            if wname == "dev":
                x = N.ic_series(Sg, netx, list(range(a0, a1 - H, H)))
                out[f"ic_net_{sname}"] = [round(float(x.mean()), 4), round(float(x.mean() / x.std() * np.sqrt(len(x))), 1)]
            for bname, fn in (("top5", N.book_top5), ("neutral", N.book_bucketed)):
                sim = N.simulate(P, fn(P, Sg), H, a0, a1, Fd=Fd)
                g, c, fu = sim["gross"], sim["cost"], sim["fund"]; nf = g - c + fu
                yrs = len(g) / (b * 365); st = N.stats(sim, b)
                d = N.simulate(P, fn(P, Sg), H, a0, a1, Fd=Fd, delay=1); nd = d["gross"] - d["cost"] + d["fund"]
                r = dict(gross=g.sum() / yrs * 100, cost=c.sum() / yrs * 100, fund=fu.sum() / yrs * 100, net=nf.sum() / yrs * 100,
                         net_total=nf.sum() * 100, net_sr=nf.mean() / nf.std() * ann, net_t=st["net_fund_t"], turn=st["turn_day"],
                         beta_alt=st["beta_alt"], maxdd=st["maxdd"], worst_day=st["worst_day"],
                         h1=st["net_fund_sr_h1"], h2=st["net_fund_sr_h2"], net_sr_delay=nd.mean() / nd.std() * ann,
                         net_15bps=(g - sim["turn"] * 15e-4 + fu).sum() / yrs * 100)
                if sname == "V0_baseline":
                    ref[bname] = nf
                else:
                    dd = day(nf) - day(ref[bname]); r["vs_base_ann"] = dd.mean() * 365 * 100; r["vs_base_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
                out[f"{wname}|{sname}|{bname}"] = {k: round(float(v), 2) for k, v in r.items()}
                if wname == "dev":
                    np.save(f"out/pnlfa_{sname}_{bname}.npy", nf)
    json.dump(out, open("out/results_fundaware.json", "w"), indent=1)
    print("IC vs net-of-funding target (dev):", {k: v for k, v in out.items() if k.startswith("ic_net")})
    cols = ["gross", "cost", "fund", "net", "net_total", "net_sr", "net_t", "turn", "beta_alt", "maxdd", "worst_day", "h1", "h2", "net_sr_delay", "net_15bps", "vs_base_ann", "vs_base_t"]
    print(f"{'window|signal|book':>36} " + " ".join(f"{c:>9}" for c in cols))
    for k, v in out.items():
        if "|" in k:
            print(f"{k:>36} " + " ".join(f"{v.get(c, float('nan')):>9.2f}" for c in cols))
