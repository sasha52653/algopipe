"""exit_model_protocol.json amendment 1: resize open trades to the fresh prediction every 4 hours. Usage: exit_model3.py EMBED_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; s = open(f"{here}/exit_model.py").read()
new = '''
        L = 3 if nm == "news_market" else 2; zt, zk = zz[m], zc[mc]
        def sizes(z0, d_, Sx_, H_=6, at=None, half=False):
            """Size during each 4-hour slot after the entry; a prediction against the trade counts as (almost) nothing, a missing one changes nothing."""
            Z = np.zeros((len(z0), H_)); Z[:, 0] = z0
            for k in range(1, H_):
                f = Sx_[:, k]; new_ = d_ * np.clip(d_ * f, 1e-9, L); new_ = (new_ + Z[:, k - 1]) / 2 if half else new_; Z[:, k] = np.where(np.isfinite(f) & (at is None or k == at), new_, Z[:, k - 1])
            return Z
        bs = lambda Z: book([(ca_[m], Z[:, k], Tm[m] + 240 * k + 1, Tm[m] + 240 * (k + 1) + 1, nn[m]) for k in range(Z.shape[1])])
        def cs_(Z):
            A, M = np.zeros((len(rr) + 30, rr.shape[1])), np.zeros((len(rr) + 30, rr.shape[1]))
            for k in range(Z.shape[1]): np.add.at(A, (i0b[mc] + k, ci[mc]), Z[:, k]); np.add.at(A, (i0b[mc] + k + 1, ci[mc]), -Z[:, k])
            np.add.at(M, (i0b[mc], ci[mc]), 1); np.add.at(M, (i0b[mc] + Z.shape[1], ci[mc]), -1); A, M = np.cumsum(A, 0)[:len(rr)], np.cumsum(M, 0)[:len(rr)]; p = np.where(M > .5, A / np.maximum(M, 1), 0) * svb; g_ = (p[:-1] * rr[1:]).sum(1); dl = np.abs(np.diff(p, axis=0, prepend=0))[:-1].sum(1); nt = p.sum(1); v = g_ - (10 * dl + 5 * np.abs(np.diff(nt, prepend=0))[:-1]) / 1e4; w = (dg >= d0) & (dg < d1); return np.bincount(dg[w] - d0, v[w], d1 - d0)
        flat = np.repeat(zt[:, None], 6, 1); flc = np.repeat(zk[:, None], 6, 1); b, tb = bs(flat); bc = cs_(flc); b1 = bk(np.full(len(m), 6)); b2 = chk(zc, ch(np.full(len(mc), 6))); print(f"\\n== {nm}: fixed size in slots equals the usual 24h book:", bool(np.allclose(b, b1, atol=1e-10)), bool(np.allclose(bc, b2, atol=1e-10)))
        fresh = sizes(zt, d, Sx); print("  average size by slot, trade's direction:", (d[:, None] * fresh).mean(0).round(2), "| share cut to nothing:", (d[:, None] * fresh < 1e-6).mean(0).round(2)); o = {}
        P = {"24h, fixed size (now)": (flat, flc), "RESIZE every 4h": (fresh, sizes(zk, dc[mc], Sc[mc])), "resize once, at 4h": (sizes(zt, d, Sx, at=1), sizes(zk, dc[mc], Sc[mc], at=1)), "resize once, at 12h": (sizes(zt, d, Sx, at=3), sizes(zk, dc[mc], Sc[mc], at=3)), "half-way every 4h": (sizes(zt, d, Sx, half=True), sizes(zk, dc[mc], Sc[mc], half=True)), "resize every 4h, to 48h": (sizes(zt, d, Sx, 12), sizes(zk, dc[mc], Sc[mc], 12))}
        for k, (Z1, Z2) in P.items():
            v, extra = bs(Z1); w = cs_(Z2); o[k] = {"sharpe": sh(v), "years": [sh(v[yr == Y]) for Y in (2024, 2025, 2026)], "vs fixed t": None if k.endswith("(now)") else tt(v, b), "2021-23": sh(w), "its years": [sh(w[yb == Y]) for Y in (2021, 2022, 2023)], "its t": None if k.endswith("(now)") else tt(w, bc), "size changes per trade": round(float((np.abs(np.diff(np.c_[np.zeros(len(Z1)), Z1, np.zeros(len(Z1))], axis=1)).sum(1) / np.abs(Z1).max(1)).mean()), 2)}; print(f"  {k:26s}", o[k], flush=True)
        rg = np.random.default_rng(2); sm = [sh(bs(sizes(zt, d, (d[p] * d)[:, None] * Sx[p]))[0]) for p in (rg.permutation(len(m)) for _ in range(100))]; j = o["RESIZE every 4h"]; base_ = o["24h, fixed size (now)"]; good = j["vs fixed t"] >= 1.96 and j["2021-23"] > base_["2021-23"]; out[nm] = {"table": o, "swapped": [float(np.mean(sm)), float(np.quantile(sm, .95))], "verdict": "ADOPT" if good else "KEEP fixed size"}; print("  resize", j["sharpe"], "| predictions swapped between trades: mean", round(float(np.mean(sm)), 2), "95th percentile", round(float(np.quantile(sm, .95)), 2), "| verdict:", out[nm]["verdict"], flush=True)
        continue
'''
k = "        for k, (h1, h2) in H.items():"; assert s.count(k) == 1; s = s.replace(k, new + k).replace("exit_model.json", "exit_resize.json").replace("EXITM EVAL DONE", "RESIZE DONE"); sys.argv = ["exit_model.py", "eval", E_]; exec(compile(s, "exit_model.py", "exec"), {"__name__": "__main__", "__file__": f"{here}/exit_model.py"})
