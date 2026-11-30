"""Directional model + funding as a filter (72h hold, top 5 vs bottom 5).
  veto      : walk down the model ranking, skip longs whose funding is above +thr and shorts below -thr
  agreement : from the model's top (bottom) 20%, hold the 5 with the lowest (highest) funding"""
import json, numpy as np
import fundaware as FA, study as S, neutral as N

P, Fd, Fw, f3d, drag, FF = FA.setup(); b = P.bpd; H = 18; yr = b * 365
T = len(P.idx); t1 = T - S.HOLDOUT_DAYS * b
t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
Sn = N.bucket_demean(P, np.load("out/predhold_resn_H18.npy"))
fa = f3d.values * yr                                    # trailing 3d funding, annualised


def veto(thr):
    Wt = np.zeros(Sn.shape)
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sn[t]) & np.isfinite(fa[t]))[0]
        if len(ids) < 15: continue
        o = ids[np.argsort(Sn[t, ids])]
        longs = [i for i in o[::-1] if fa[t, i] <= thr][:5]
        shorts = [i for i in o if fa[t, i] >= -thr][:5]
        Wt[t, longs] = 0.1; Wt[t, shorts] = -0.1
    return Wt


def agreement(frac=0.2):
    Wt = np.zeros(Sn.shape)
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sn[t]) & np.isfinite(fa[t]))[0]
        if len(ids) < 15: continue
        o = ids[np.argsort(Sn[t, ids])]; k = max(5, int(round(len(ids) * frac)))
        top, bot = o[-k:], o[:k]
        Wt[t, top[np.argsort(fa[t, top])[:5]]] = 0.1
        Wt[t, bot[np.argsort(-fa[t, bot])[:5]]] = -0.1
    return Wt


books = {"baseline": N.book_top5(P, Sn), "score minus funding": N.book_top5(P, N.bucket_demean(P, np.load("out/predhold_resn_H18.npy") - drag.values)),
         "veto 50%/yr": veto(0.5), "veto 20%/yr": veto(0.2), "veto 0%": veto(0.0), "agreement": agreement()}
ann = np.sqrt(yr); out = {}
cols = ["price", "cost", "fund", "net", "sharpe", "t", "maxdd", "worst_day", "beta_alt", "vs_base", "vs_base_t", "overlap"]
print(f"{'window | book':>34} " + " ".join(f"{c:>9}" for c in cols))
for w, (a0, a1) in {"dev": (t0, t1 - H), "last90": (t1 - H, T), "all": (t0, T)}.items():
    ref = None
    for name, Wt in books.items():
        s = N.simulate(P, Wt, H, a0, a1, Fd=Fd); g, c, fu = s["gross"], s["cost"], s["fund"]; nf = g - c + fu; y = len(g) / yr
        st = N.stats(s, b)
        r = dict(price=g.sum() / y * 100, cost=-c.sum() / y * 100, fund=fu.sum() / y * 100, net=nf.sum() / y * 100, sharpe=nf.mean() / nf.std() * ann,
                 t=st["net_fund_t"], maxdd=st["maxdd"], worst_day=st["worst_day"], beta_alt=st["beta_alt"])
        if ref is None:
            ref = nf; r["vs_base"] = 0.0; r["vs_base_t"] = 0.0
        else:
            d = N.day(nf, b) - N.day(ref, b); r["vs_base"] = d.mean() * 365 * 100; r["vs_base_t"] = d.mean() / d.std() * np.sqrt(len(d))
        A, B = Wt[a0:a1] != 0, books["baseline"][a0:a1] != 0
        r["overlap"] = (A & B).sum() / max(B.sum(), 1)
        out[f"{w}|{name}"] = {k: round(float(v), 2) for k, v in r.items()}
        print(f"{w + ' | ' + name:>34} " + " ".join(f"{out[f'{w}|{name}'][c]:>9.2f}" for c in cols), flush=True)
# where the baseline's funding bill comes from
W = N.overlap(books["baseline"], H); F0 = np.nan_to_num(Fd)
for w, (a0, a1) in {"dev": (t0, t1 - H), "last90": (t1 - H, T)}.items():
    y = (a1 - a0 - H) / yr; sl = slice(a0 + H, a1)
    lf = -(np.clip(W[:-1], 0, None) * F0[1:]).sum(axis=1)[a0 + H - 1:a1 - 1].sum() / y * 100
    sf = -(np.clip(W[:-1], None, 0) * F0[1:]).sum(axis=1)[a0 + H - 1:a1 - 1].sum() / y * 100
    out[f"baseline_funding_{w}"] = dict(long_leg=round(float(lf), 1), short_leg=round(float(sf), 1)); print("baseline funding by leg, %/yr", w, out[f"baseline_funding_{w}"])
json.dump(out, open("out/results_combo.json", "w"), indent=1)
