"""Compare feature families against the baseline on identical bars: per-bar IC differences and paired daily P&L."""
import json, os, numpy as np
import study as S, neutral as N

P = N.extend(S.Panel("native", "4h")); b = P.bpd; H = 18; yr = b * 365; ann = np.sqrt(yr)
T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Fd, _ = N.load_funding(P)
_, resx2 = N.targets2(P, H)
preds = {"baseline": np.load("out/predhold_resn_H18.npy")}
for f in ("reseed", "flowshuf", "flow", "oi", "both"):
    p = f"out/pred3_{f}_H18.npy"
    if os.path.exists(p):
        preds[f] = np.load(p)
Sn = {k: N.bucket_demean(P, v) for k, v in preds.items()}
from scipy.stats import rankdata


def ic_per_bar(Sg, bars):
    out = []
    for t in bars:
        ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
        out.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
    return np.array(out)


out = {}
wins = {"all": (t0, T), "dev": (t0, t1 - H), "last90": (t1 - H, T)}
cols = ["ic", "ic_t", "dIC", "dIC_t", "price", "fund", "net", "sharpe", "d_net", "d_t", "maxdd"]
print(f"{'window | features':>28} " + " ".join(f"{c:>8}" for c in cols))
for w, (a0, a1) in wins.items():
    bars = list(range(a0, a1 - H, H))
    base_ic = ic_per_bar(Sn["baseline"], bars); ref = None
    for k, Sg in Sn.items():
        x = ic_per_bar(Sg, bars); d = x - base_ic
        s = N.simulate(P, N.book_top5(P, Sg), H, a0, a1, Fd=Fd); g, c, fu = s["gross"], s["cost"], s["fund"]; nf = g - c + fu; y = len(g) / yr
        r = dict(ic=np.nanmean(x), ic_t=np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()),
                 dIC=np.nanmean(d), dIC_t=(np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if k != "baseline" else 0.0,
                 price=g.sum() / y * 100, fund=fu.sum() / y * 100, net=nf.sum() / y * 100, sharpe=nf.mean() / nf.std() * ann,
                 maxdd=N.stats(s, b)["maxdd"])
        if ref is None:
            ref = nf; r["d_net"] = r["d_t"] = 0.0
        else:
            dd = N.day(nf, b) - N.day(ref, b); r["d_net"] = dd.mean() * 365 * 100; r["d_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
        out[f"{w}|{k}"] = {kk: round(float(v), 3) for kk, v in r.items()}
        print(f"{w + ' | ' + k:>28} " + " ".join(f"{out[f'{w}|{k}'][c]:>8.3f}" for c in cols), flush=True)
# IC by half of the full period, to see whether a gain is stable
bars = list(range(t0, T - H, H)); h = len(bars) // 2
base_ic = ic_per_bar(Sn["baseline"], bars)
for k, Sg in Sn.items():
    if k == "baseline": continue
    d = ic_per_bar(Sg, bars) - base_ic
    out[f"halves|{k}"] = [round(float(np.nanmean(d[:h])), 4), round(float(np.nanmean(d[h:])), 4)]
    print("dIC by half", k, out[f"halves|{k}"])
json.dump(out, open("out/results_eval3.json", "w"), indent=1)
