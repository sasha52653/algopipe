"""One-shot evaluation of the frozen candidates on the locked 90 days."""
import json, numpy as np, pandas as pd
import study as S, neutral as N
P = N.extend(S.Panel("native", "4h")); b = P.bpd; H = 18
T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b; t0 = t1 - H
Fd, have = N.load_funding(P)
ann = np.sqrt(b * 365); sr = lambda x: float(x.mean() / x.std() * ann)
out = {"window": [str(P.idx[t1]), str(P.idx[-1])], "bars": T - t1}
f, a = P.fret.values[t1:], P.altret.values[t1:]
out["market"] = dict(btc_pct=round(float(np.expm1(np.log1p(f).sum()) * 100), 1), alt_index_pct=round(float(np.expm1(np.log1p(a).sum()) * 100), 1),
                     n_eligible_median=int(np.median(P.elig.values[t1:].sum(axis=1))))
preds = {n: np.load(f"out/predhold_{n}_H18.npy") for n in ("resn", "res")}
Sn = {n: N.bucket_demean(P, p) for n, p in preds.items()}
books = {"cand1_resn_top5_bucket": N.book_top5(P, Sn["resn"]), "cand2_res_bucketed_neutral": N.book_bucketed(P, Sn["res"]),
         "ctx_resn_bucketed_neutral": N.book_bucketed(P, Sn["resn"]), "ctx_res_top5_bucket": N.book_top5(P, Sn["res"]),
         "ctx_resn_top5_plain": N.book_top5(P, preds["resn"]), "ctx_res_top5_plain": N.book_top5(P, preds["res"])}
idx = P.idx[t1:]
for k, Wt in books.items():
    sim = N.simulate(P, Wt, H, t0, T, Fd=Fd)
    st = N.stats(sim, b)
    g, c, fu = sim["gross"], sim["cost"], sim["fund"]; nf = g - c + fu
    d = N.simulate(P, Wt, H, t0, T, Fd=Fd, delay=1); nd = d["gross"] - d["cost"] + d["fund"]
    r = dict(gross_pct=g.sum() * 100, cost_pct=c.sum() * 100, fund_pct=fu.sum() * 100, net_pct=nf.sum() * 100,
             gross_sr=st["gross_sr"], net_sr=st["net_fund_sr"], net_t=st["net_fund_t"], gross_t=st["gross_t"],
             vol_ann=st["vol_ann"], turn_day=st["turn_day"], beta_btc=st["beta_btc"], beta_alt=st["beta_alt"], beta_alt_t=st["beta_alt_t"],
             alpha_ann=st["alpha_ann"], alpha_t=st["alpha_t"], worst_day=st["worst_day"], maxdd=st["maxdd"], fund_cov=st["fund_cov"],
             net_sr_delay=sr(nd), net_pct_delay=nd.sum() * 100,
             net_pct_15bps=(g - sim["turn"] * 15e-4 + fu).sum() * 100,
             months_net_pct=[round(float(x) * 100, 1) for x in np.array_split(nf, 3)and [s.sum() for s in np.array_split(nf, 3)]])
    out[k] = {kk: (round(float(v), 2) if not isinstance(v, list) else v) for kk, v in r.items()}
    out[k]["weekly_cum"] = [round(float(x), 1) for x in (pd.Series(nf, index=idx).resample("W").sum().cumsum() * 100).values]
    print(k, json.dumps({kk: vv for kk, vv in out[k].items() if kk != "weekly_cum"}), flush=True)
out["weeks"] = [d.strftime("%Y-%m-%d") for d in pd.Series(0.0, index=idx).resample("W").sum().index]
# signal quality in the holdout
_, resx2 = N.targets2(P, H); bars = list(range(t1, T - H, H))
for n in ("resn", "res"):
    x = N.ic_series(Sn[n], resx2, bars)
    out[f"ic_{n}"] = dict(ic=round(float(x.mean()), 4), t=round(float(x.mean() / x.std() * np.sqrt(len(x))), 2), n=len(x))
    print("IC", n, out[f"ic_{n}"])
# random weightings of the same features, same books, same 90 days
F = P.features(); own = [k for k in F if k.startswith("xr_")]
Z = np.stack([F[k].values for k in own], axis=2); el = P.elig.values
rng = np.random.default_rng(23); null = {"top5": [], "D": []}
Zs, els = Z[t0 - 1:], el[t0 - 1:]
for i in range(200):
    Sg = np.full(el.shape, np.nan); v = np.nansum(Zs * rng.standard_normal(Z.shape[2]), axis=2); v[~els] = np.nan; Sg[t0 - 1:] = v
    Sr = N.bucket_demean(P, Sg)
    for kk, fn in (("top5", N.book_top5), ("D", N.book_bucketed)):
        s = N.simulate(P, fn(P, Sr), H, t0, T, Fd=Fd); null[kk].append(float((s["gross"] - s["cost"] + s["fund"]).sum() * 100))
for kk, cand in (("top5", "cand1_resn_top5_bucket"), ("D", "cand2_res_bucketed_neutral")):
    v = np.array(null[kk])
    out[f"null_{kk}"] = dict(net_pct_median=round(float(np.median(v)), 1), p5=round(float(np.percentile(v, 5)), 1), p95=round(float(np.percentile(v, 95)), 1),
                             cand_pctile=round(float((v < out[cand]["net_pct"]).mean() * 100)))
    print("null", kk, out[f"null_{kk}"])
json.dump(out, open("out/holdout_results.json", "w"), indent=1)
print(json.dumps(out["market"]), out["window"], out["weeks"])
print({k: out[k]["weekly_cum"] for k in ("cand1_resn_top5_bucket", "cand2_res_bucketed_neutral")})
