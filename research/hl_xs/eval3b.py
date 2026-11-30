"""Broader read-outs per feature family: quintile spread (bps per 72h), neutral book, and per-period IC paired vs baseline."""
import json, os, numpy as np
import study as S, neutral as N

P = N.extend(S.Panel("native", "4h")); b = P.bpd; H = 18; yr = b * 365; ann = np.sqrt(yr)
T = len(P.idx); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Fd, _ = N.load_funding(P); _, resx2 = N.targets2(P, H)
fams = ["baseline", "reseed", "flowshuf", "flow", "oi", "both"]
Sn = {}
for f in fams:
    p = "out/predhold_resn_H18.npy" if f == "baseline" else f"out/pred3_{f}_H18.npy"
    if os.path.exists(p): Sn[f] = N.bucket_demean(P, np.load(p))
bars = list(range(t0, T - H, H))


def spreads(Sg):
    out = []
    for t in bars:
        ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
        if ok.sum() < 15: out.append(np.nan); continue
        q = np.minimum((Sg[t, ok].argsort().argsort() / ok.sum() * 5).astype(int), 4)
        out.append(resx2[t, ok][q == 4].mean() - resx2[t, ok][q == 0].mean())
    return np.array(out)


out = {}; base_sp = spreads(Sn["baseline"]); ref = None
print(f"{'features':>10} {'Q5-Q1 bps':>10} {'d bps':>7} {'d t':>6} {'neutral net%':>13} {'SR':>5} {'d net':>7} {'d t':>6} {'halves d bps':>16}")
for f, Sg in Sn.items():
    sp = spreads(Sg); d = sp - base_sp; h = len(d) // 2
    s = N.simulate(P, N.book_bucketed(P, Sg), H, t0, T, Fd=Fd); nf = s["gross"] - s["cost"] + s["fund"]; y = len(nf) / yr
    if ref is None: ref = nf; dn = dt = 0.0
    else:
        dd = N.day(nf, b) - N.day(ref, b); dn = dd.mean() * 365 * 100; dt = dd.mean() / dd.std() * np.sqrt(len(dd))
    r = dict(spread_bps=np.nanmean(sp) * 1e4, d_bps=np.nanmean(d) * 1e4, d_t=(np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if f != "baseline" else 0.0,
             neutral_net=nf.sum() / y * 100, neutral_sr=nf.mean() / nf.std() * ann, neutral_d=dn, neutral_d_t=dt,
             d_bps_h1=np.nanmean(d[:h]) * 1e4, d_bps_h2=np.nanmean(d[h:]) * 1e4)
    out[f] = {k: round(float(v), 2) for k, v in r.items()}
    o = out[f]
    print(f"{f:>10} {o['spread_bps']:>10.1f} {o['d_bps']:>7.1f} {o['d_t']:>6.2f} {o['neutral_net']:>13.1f} {o['neutral_sr']:>5.2f} {o['neutral_d']:>7.1f} {o['neutral_d_t']:>6.2f} {o['d_bps_h1']:>8.1f}/{o['d_bps_h2']:<7.1f}")
json.dump(out, open("out/results_eval3b.json", "w"), indent=1)
