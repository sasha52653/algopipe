"""Continue the same walk-forward through the locked holdout. Usage: python3 fit_hold.py {resn|res}"""
import sys, numpy as np
import study as S, neutral as N
name = sys.argv[1]; H = 18
P = N.extend(S.Panel("native", "4h"))
F = P.features()
tg, _, _ = P.targets(H); tn, _ = N.targets2(P, H)
ti, ai, X, names, cols = S.stack(P, F, {"res": tg["res"], "resn": tn})
pred, t0 = S.walk_forward(P, ti, X, cols[name], "reg", H, len(P.idx))
W = S.to_wide(P, ti, ai, pred)
np.save(f"{N.HERE}/out/predhold_{name}_H{H}.npy", W)
old = np.load(f"{N.HERE}/out/pred2_{name}_H{H}.npy")
m = np.isfinite(old)
print(name, "done; pre-holdout predictions reproduce:", bool(np.isfinite(W[m]).all()), "max diff", float(np.nanmax(np.abs(W[m] - old[m]))), flush=True)
