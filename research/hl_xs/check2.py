"""Stress tests for the round-2 candidates."""
import json, time, numpy as np
import study as S, neutral as N
P = N.extend(S.Panel("native", "4h")); b = P.bpd
t1 = len(P.idx) - S.HOLDOUT_DAYS * b
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Fd, have = N.load_funding(P)
F = P.features(); own = [k for k in F if k.startswith("xr_")]
Z = np.stack([F[k].values for k in own], axis=2); el = P.elig.values
ann = np.sqrt(b * 365)
sr = lambda x: float(x.mean() / x.std() * ann)
adv = P.adv.values
out = {}
books = {"A_bucket": lambda Sn: N.book_top5(P, Sn), "D": lambda Sn: N.book_bucketed(P, Sn)}
for H in (6, 18):
    te = t1 - H; key = f"H{H}"; out[key] = {}
    # 1) what gross Sharpe does an arbitrary within-bucket feature weighting earn?
    rng = np.random.default_rng(11); null = {k: [] for k in books}
    tic = time.time()
    for i in range(120):
        Sg = np.nansum(Z * rng.standard_normal(Z.shape[2]), axis=2); Sg[~el] = np.nan
        Sn = N.bucket_demean(P, Sg)
        for k, fn in books.items():
            null[k].append(sr(N.simulate(P, fn(Sn), H, t0, te)["gross"]))
    for k in books:
        a = np.abs(null[k]); out[key][f"null_{k}"] = dict(p50=round(float(np.median(a)), 2), p95=round(float(np.percentile(a, 95)), 2), max=round(float(a.max()), 2))
    print(key, "null", {k: out[key][f"null_{k}"] for k in books}, round(time.time() - tic), "s", flush=True)
    for name in ("resn", "res", "resn_ridge"):
        Sn = N.bucket_demean(P, np.load(f"out/pred2_{name}_H{H}.npy"))
        for k, fn in books.items():
            r = {}
            Wt = fn(Sn)
            base = N.simulate(P, Wt, H, t0, te, Fd=Fd)
            g = base["gross"]; r["gross_sr"] = round(sr(g), 2)
            r["pctile_vs_random"] = round(float((np.abs(null[k]) < abs(sr(g))).mean() * 100))
            for bps in (7.5, 15.0):
                r[f"net_fund_sr_{bps}bps"] = round(sr(g - base["turn"] * bps * 1e-4 + base["fund"]), 2)
            # 2) stale signal: act on a 7-day-old ranking
            r["gross_sr_signal_7d_old"] = round(sr(N.simulate(P, Wt, H, t0, te, delay=7 * b)["gross"]), 2)
            # 3) liquid names only ($5M/day)
            Sl = np.where(adv >= 5e6, Sn, np.nan)
            Sl = N.bucket_demean(P, Sl)
            sl = N.simulate(P, fn(Sl), H, t0, te, Fd=Fd)
            r["n_liquid_median"] = int(np.median(np.isfinite(Sl[t0:te]).sum(axis=1)))
            r["liquid_gross_sr"] = round(sr(sl["gross"]), 2)
            r["liquid_net_fund_sr"] = round(sr(sl["gross"] - sl["cost"] + sl["fund"]), 2)
            # 4) long and short legs against the alt index
            W = base["W"]; ret = np.nan_to_num(P.ret.values); alt = P.altret.values
            lg = (np.clip(W[:-1], 0, None) * (ret[1:] - alt[1:, None])).sum(axis=1)[t0 + H - 1:te - 1]
            sh = (np.clip(W[:-1], None, 0) * (ret[1:] - alt[1:, None])).sum(axis=1)[t0 + H - 1:te - 1]
            r["long_leg_ann"], r["short_leg_ann"] = round(float(lg.mean() * b * 365 * 100), 1), round(float(sh.mean() * b * 365 * 100), 1)
            held = W[t0:te]; tot = np.abs(held).sum(axis=0)
            r["top_names"] = [(P.assets[i], round(float(tot[i] / tot.sum() * 100), 1)) for i in np.argsort(-tot)[:6]]
            out[key][f"{name}|{k}"] = r
            print(key, name, k, json.dumps(r), flush=True)
    # 5) which single characteristics carry bucket-neutral IC at this horizon
    _, resx2 = N.targets2(P, H); bars = list(range(t0, te - H, H)); sing = []
    for kf in own:
        Sg = F[kf].values.copy(); Sg[~el] = np.nan
        x = N.ic_series(N.bucket_demean(P, Sg), resx2, bars); sing.append((kf[3:], round(float(x.mean()), 3), round(float(x.mean() / x.std() * np.sqrt(len(x))), 1)))
    sing.sort(key=lambda z: -abs(z[1])); out[key]["single_feature_ic"] = sing[:8]
    print(key, "single", sing[:8], flush=True)
json.dump(out, open("out/checks_round2.json", "w"), indent=1)
