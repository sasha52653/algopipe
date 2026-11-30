"""Round-2 evaluation from saved predictions: books, funding, factor exposure, random-tilt benchmark."""
import json, os, sys
import numpy as np
import study as S, neutral as N

P = N.extend(S.Panel("native", "4h")); b = P.bpd
t1 = len(P.idx) - S.HOLDOUT_DAYS * b
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Fd, have = N.load_funding(P)
F = P.features()
own = [k for k in F if k.startswith("xr_")]
Z = np.stack([F[k].values for k in own], axis=2)
el = P.elig.values
res = {"funding_names": len(have)}
print("funding files:", len(have), flush=True)

for H in (6, 18):
    te = t1 - H
    bars = list(range(t0, te - H, H))
    tg, resx, raw = P.targets(H)
    tn, resx2 = N.targets2(P, H)
    key = f"H{H}"; res[key] = {}
    # benchmark: random weightings of the same rank features, scored the same way (bucket-neutral)
    rng = np.random.default_rng(7); null_ic, null_t = [], []
    for i in range(300):
        Sg = np.nansum(Z * rng.standard_normal(Z.shape[2]), axis=2); Sg[~el] = np.nan
        x = N.ic_series(N.bucket_demean(P, Sg), resx2, bars)
        null_ic.append(x.mean()); null_t.append(x.mean() / x.std() * np.sqrt(len(x)))
    null_ic, null_t = np.abs(null_ic), np.abs(null_t)
    res[key]["null"] = dict(ic_abs_p95=round(float(np.percentile(null_ic, 95)), 4), t_abs_p95=round(float(np.percentile(null_t, 95)), 2),
                            share_t_gt2=round(float((null_t > 2).mean()), 2))
    print(key, "null", res[key]["null"], flush=True)
    for name in ("res", "resn", "resn_ridge"):
        p = f"{N.HERE}/out/pred2_{name}_H{H}.npy"
        if not os.path.exists(p):
            continue
        Sraw = np.load(p)
        Sn = N.bucket_demean(P, Sraw)                    # ranking inside volatility buckets
        r = {}
        x = N.ic_series(Sn, resx2, bars)
        r["ic_neutral"] = round(float(x.mean()), 4); r["ic_neutral_t"] = round(float(x.mean() / x.std() * np.sqrt(len(x))), 2)
        r["ic_pctile_vs_random"] = round(float((null_t < abs(r["ic_neutral_t"])).mean() * 100), 0)
        h = len(x) // 2
        r["ic_h1"], r["ic_h2"] = round(float(x[:h].mean()), 4), round(float(x[h:].mean()), 4)
        r["quint_bps"], r["spread_bps"], r["spread_t"] = N.quint(Sn, resx2, bars)
        books = {"A_top5_plain": (N.book_top5(P, Sraw), False),
                 "A_top5_bucket_rank": (N.book_top5(P, Sn), False),
                 "C_quintile_btc_hedged": (S.weights(P, Sraw, "quint"), True),
                 "D_bucketed_neutral": (N.book_bucketed(P, Sn), False)}
        for bn, (Wt, hedge) in books.items():
            sim = N.simulate(P, Wt, H, t0, te, hedge_btc=hedge, Fd=Fd)
            st = N.stats(sim, b)
            d = N.simulate(P, Wt, H, t0, te, hedge_btc=hedge, Fd=Fd, delay=1)
            st["gross_sr_delay"] = N.stats(d, b)["gross_sr"]; st["net_fund_sr_delay"] = N.stats(d, b)["net_fund_sr"]
            for bps in (1.5, 4.5):
                n = sim["gross"] - sim["turn"] * bps * 1e-4 + sim["fund"]
                st[f"net_fund_sr_{bps}bps"] = round(float(n.mean() / n.std() * np.sqrt(b * 365)), 2)
            r[bn] = st
            np.save(f"{N.HERE}/out/pnl2_{name}_H{H}_{bn}.npy", np.vstack([sim["gross"], sim["cost"], sim["fund"]]))
        res[key][name] = r
        print(key, name, json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}), flush=True)
json.dump(res, open(f"{N.HERE}/out/results_round2.json", "w"), indent=1)

LAB = {6: "24h", 18: "72h"}
print("\nSIGNAL (bucket-neutral rank IC vs forward return residual to BTC+alt, inside vol buckets)")
for H in (6, 18):
    k = f"H{H}"; print(f"  {LAB[H]} random-weighting benchmark:", res[k]["null"])
    for name, r in res[k].items():
        if name == "null": continue
        print(f"  {LAB[H]:>4} {name:>11}: IC {r['ic_neutral']:+.4f} t {r['ic_neutral_t']:+.1f} pctile {r['ic_pctile_vs_random']:.0f} | halves {r['ic_h1']:+.3f}/{r['ic_h2']:+.3f} | Q1..Q5 {r['quint_bps']} spread {r['spread_bps']} (t {r['spread_t']})")
print("\nBOOKS")
print(f"{'hor':>4} {'target':>11} {'book':>22} {'gSR':>5} {'nSR':>5} {'n+fSR':>6} {'SE':>4} {'gross%':>7} {'cost%':>6} {'fund%':>6} {'net%':>6} {'vol%':>5} {'t/d':>5} {'BE':>5} {'bBTC':>5} {'bALT':>5} {'t':>6} {'alpha%':>6} {'t':>5} {'R2':>4} {'h1':>5} {'h2':>5} {'dly':>5} {'wday':>5} {'DD':>5} {'cov':>4}")
for H in (6, 18):
    for name, r in res[f"H{H}"].items():
        if name == "null": continue
        for bn in ("A_top5_plain", "A_top5_bucket_rank", "C_quintile_btc_hedged", "D_bucketed_neutral"):
            s = r[bn]
            print(f"{LAB[H]:>4} {name:>11} {bn:>22} {s['gross_sr']:>5.2f} {s['net_sr']:>5.2f} {s['net_fund_sr']:>6.2f} {s['sr_se']:>4.2f} {s['gross_ann']:>7.1f} {s['cost_ann']:>6.1f} {s['fund_ann']:>6.1f} {s['net_fund_ann']:>6.1f} {s['vol_ann']:>5.1f} {s['turn_day']:>5.2f} {s['breakeven_bps']:>5.1f} {s['beta_btc']:>5.2f} {s['beta_alt']:>5.2f} {s['beta_alt_t']:>6.1f} {s['alpha_ann']:>6.1f} {s['alpha_t']:>5.2f} {s['r2_factors']:>4.2f} {s['gross_sr_h1']:>5.2f} {s['gross_sr_h2']:>5.2f} {s['gross_sr_delay']:>5.2f} {s['worst_day']:>5.1f} {s['maxdd']:>5.1f} {s['fund_cov']:>4.2f}")
