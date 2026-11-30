"""Strict intersection: long only if funding < 0 AND model says long; short only if funding > 0 AND model says short.
Up to 5 per side, ranked by model score; fewer if fewer qualify. Equal weight 0.1 per name (empty slots stay in cash)."""
import json, numpy as np
import fundaware as FA, study as S, neutral as N

P, Fd, Fw, f3d, drag, FF = FA.setup(); b = P.bpd; H = 18; yr = b * 365
T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Sn = N.bucket_demean(P, np.load("out/predhold_resn_H18.npy")); fa = f3d.values


def book(q):
    """q: model must be in its top/bottom q fraction (q=0.5 means simply positive/negative score)."""
    Wt = np.zeros(Sn.shape); nl = np.zeros(T); ns = np.zeros(T)
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sn[t]) & np.isfinite(fa[t]))[0]
        if len(ids) < 15: continue
        o = ids[np.argsort(Sn[t, ids])]; k = max(1, int(round(len(ids) * q)))
        longs = [i for i in o[-k:][::-1] if fa[t, i] < 0][:5]
        shorts = [i for i in o[:k] if fa[t, i] > 0][:5]
        Wt[t, longs] = 0.1; Wt[t, shorts] = -0.1; nl[t], ns[t] = len(longs), len(shorts)
    return Wt, nl, ns


ann = np.sqrt(yr); out = {}
cases = {"baseline": (N.book_top5(P, Sn), None, None)}
for q in (0.5, 0.2):
    Wt, nl, ns = book(q); cases[f"intersect, model top/bottom {int(q*100)}%"] = (Wt, nl, ns)
cols = ["price", "cost", "fund", "net", "sharpe", "t", "maxdd", "longs", "shorts", "vs_base", "vs_base_t"]
print(f"{'window | book':>42} " + " ".join(f"{c:>8}" for c in cols))
for w, (a0, a1) in {"dev": (t0, t1 - H), "last90": (t1 - H, T), "all": (t0, T)}.items():
    ref = None
    for name, (Wt, nl, ns) in cases.items():
        s = N.simulate(P, Wt, H, a0, a1, Fd=Fd); g, c, fu = s["gross"], s["cost"], s["fund"]; nf = g - c + fu; y = len(g) / yr
        r = dict(price=g.sum() / y * 100, cost=-c.sum() / y * 100, fund=fu.sum() / y * 100, net=nf.sum() / y * 100,
                 sharpe=nf.mean() / nf.std() * ann, t=N.stats(s, b)["net_fund_t"], maxdd=N.stats(s, b)["maxdd"],
                 longs=5 if nl is None else nl[a0:a1].mean(), shorts=5 if ns is None else ns[a0:a1].mean())
        if ref is None: ref = nf; r["vs_base"] = r["vs_base_t"] = 0.0
        else:
            d = N.day(nf, b) - N.day(ref, b); r["vs_base"] = d.mean() * 365 * 100; r["vs_base_t"] = d.mean() / d.std() * np.sqrt(len(d))
        out[f"{w}|{name}"] = {k: round(float(v), 2) for k, v in r.items()}
        print(f"{w + ' | ' + name:>42} " + " ".join(f"{out[f'{w}|{name}'][c]:>8.2f}" for c in cols), flush=True)
# how often does the model want to long a negative-funding name / short a positive one?
m = np.isfinite(Sn) & np.isfinite(fa)
top = np.zeros_like(m); bot = np.zeros_like(m)
for t in range(t0, T):
    ids = np.nonzero(m[t])[0]
    if len(ids) < 15: continue
    o = ids[np.argsort(Sn[t, ids])]; top[t, o[-5:]] = True; bot[t, o[:5]] = True
sl = slice(t0, T)
out["model_top5_share_negative_funding"] = round(float((fa[sl][top[sl]] < 0).mean()), 3)
out["model_bottom5_share_positive_funding"] = round(float((fa[sl][bot[sl]] > 0).mean()), 3)
out["universe_share_negative_funding"] = round(float((fa[sl][m[sl]] < 0).mean()), 3)
print({k: v for k, v in out.items() if "share" in k})
json.dump(out, open("out/results_intersect.json", "w"), indent=1)
