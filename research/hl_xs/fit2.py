"""Fit walk-forward models for one horizon and save the predictions (wide arrays).
Usage: python3 fit2.py H   -> out/pred2_{res,resn,resn_ridge}_H{H}.npy"""
import sys, os, numpy as np
import study as S, neutral as N

H = int(sys.argv[1])
P = N.extend(S.Panel("native", "4h")); b = P.bpd
t1 = len(P.idx) - S.HOLDOUT_DAYS * b; te = t1 - H
F = P.features()
tg, _, _ = P.targets(H)
tn, _ = N.targets2(P, H)
ti, ai, X, names, cols = S.stack(P, F, {"res": tg["res"], "resn": tn})
for name, tcol, kind in (("resn", "resn", "reg"), ("res", "res", "reg"), ("resn_ridge", "resn", "ridge")):
    pred, t0 = S.walk_forward(P, ti, X, cols[tcol], kind, H, te)
    np.save(f"{N.HERE}/out/pred2_{name}_H{H}.npy", S.to_wide(P, ti, ai, pred))
    print(H, name, "done", int(np.isfinite(pred).sum()), "t0", t0, flush=True)
