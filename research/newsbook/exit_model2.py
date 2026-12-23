"""Diagnosis after exit_model.py (no new rule is judged here): what is left to earn at each age of a trade, and can the exit model tell which trades will earn it? Usage: exit_model2.py EMBED_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; s = open(f"{here}/exit_model.py").read()
diag = '''
        def cl(v, coin, day):
            """Mean over coin-days and its t with days as clusters."""
            f = np.isfinite(v); q = pd.DataFrame({"v": v[f], "c": coin[f], "d": day[f]}).groupby(["d", "c"]).v.mean().reset_index(); mu = q.v.mean(); e = (q.v - mu).groupby(q.d).sum(); return round(float(mu), 3), round(float(mu / (np.sqrt((e ** 2).sum()) / len(q))), 1), len(q)
        for lab, s_, y_, dd, coin, day, p_ in (("2024-26", Sx, Ym[ix[m]], d, ca_[m], t0[m] // 6, pr), ("2021-23", S[mc], Ym[mc], dc[mc], ci[mc], i0b[mc] // 6, prc[mc])):
            sd_, yd_ = dd[:, None] * s_, dd[:, None] * y_; print(f"  {lab}: profit of the NEXT 24h in the trade's direction, by hours already held (mean per coin-day in units, t, n):", {4 * k: cl(yd_[:, k], coin, day) for k in (1, 3, 6, 9, 12, 17)}); u = p_[:, 6]
            print("     after 24h, trades by profit so far:", {n_: cl(np.where(w_, yd_[:, 6], np.nan), coin, day) for n_, w_ in (("loss over 0.5", u < -.5), ("loss under 0.5", (u >= -.5) & (u < 0)), ("gain under 0.5", (u >= 0) & (u < .5)), ("gain over 0.5", u >= .5))})
            r = {}
            for a_, b_ in ((1, 6), (6, 12), (12, 18)):
                q = pd.DataFrame({"s": sd_[:, a_:b_].ravel(), "y": yd_[:, a_:b_].ravel(), "c": np.repeat(coin, b_ - a_), "d": np.repeat(day, b_ - a_)}).dropna(); q = q.groupby(["d", "c"]).mean().reset_index(); x1, x2 = q.s.rank(), q.y.rank(); x1, x2 = (x1 - x1.mean()) / x1.std(), (x2 - x2.mean()) / x2.std(); ic = float((x1 * x2).mean()); e = (x1 * x2 - ic).groupby(q.d).sum(); r[f"{4 * a_}-{4 * b_}h"] = (round(ic, 3), round(ic / (float(np.sqrt((e ** 2).sum())) / len(q)), 1))
            print("     exit model, IC WITHIN trades (in the trade's direction, per coin-day) and t:", r, flush=True)
        rg = np.random.default_rng(1); L = sh(bk(model_hold(Sx, d, 0))); sm = [sh(bk(model_hold((d[p] * d)[:, None] * Sx[p], d, 0))) for p in (rg.permutation(len(m)) for _ in range(100))]; print("  learned exit", L, "| share of swapped runs at or below it", float(np.mean(np.array(sm) <= L)), flush=True)
        continue
'''
k = "        for k, (h1, h2) in H.items():"; assert s.count(k) == 1; s = s.replace(k, diag + k).replace('json.dump(out, open(f"{OUT}/exit_model.json", "w"), indent=1, default=str); print("EXITM EVAL DONE")', 'print("DIAG DONE")'); sys.argv = ["exit_model.py", "eval", E_]; exec(compile(s, "exit_model.py", "exec"), {"__name__": "__main__", "__file__": f"{here}/exit_model.py"})
