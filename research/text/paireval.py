"""Judges pair_protocol.json. Usage: paireval.py PAIR_DIR EMBED_DIR"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
B = [pd.Timestamp(x).value for x in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-11-25")]; MID = pd.Timestamp("2025-07-01").value; H = 3600 * 10**9


def main(O, E):
    D = pd.read_parquet(f"{O}/pairs.parquet"); pub = D["pub"].to_numpy(); z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); S = {}
    for n in ("bge_react", "deb_react", "bge_past"):
        if os.path.exists(f"{O}/{n}.npy"): S[n] = np.nanmean(np.load(f"{O}/{n}.npy"), 1)
    if "deb_react" in S: S["trained (judged)"] = (z(S["bge_react"]) + z(S["deb_react"])) / 2
    P = [(a, b) for g in D.groupby("post").indices.values() if len(g) > 1 for k, a in enumerate(g) for b in g[k + 1:]]; P = np.array(P); i, j = P.T; post = D.post.to_numpy()[i]; t = pub[i]; day = t // (24 * H); R = {k: D[k].to_numpy(float)[i] - D[k].to_numpy(float)[j] for k in ("react", "past24", "after", "r_3_24h", "adv")}
    e = np.load(f"{E}/bge_target/e.npy").astype(float); X = e[i] - e[j]; te = (t >= B[0]) & (t < B[-1])
    def frozen(lab):
        s = np.full(len(i), np.nan); y = R[lab]; ok = np.isfinite(y) & (y != 0)
        for a, b in zip(B[:-1], B[1:]):
            tr = np.flatnonzero(ok & (t + 2 * H < a)); q = np.flatnonzero((t >= a) & (t < b)); sd = X[tr].std() + 1e-12; cut = np.quantile(t[tr], .85); A, V = tr[t[tr] < cut], tr[t[tr] >= cut]; f = lambda ix, C: LogisticRegression(C=C, fit_intercept=False, max_iter=500).fit(np.r_[X[ix], -X[ix]] / sd, np.r_[y[ix] > 0, y[ix] < 0])
            C = min((1e-5, 1e-4, 1e-3, 1e-2, 1e-1), key=lambda C: np.mean(np.log1p(np.exp(-np.sign(y[V]) * f(A, C).decision_function(X[V] / sd))))); s[q] = f(tr, C).decision_function(X[q] / sd)
        return s
    G = {n: s[i] - s[j] for n, s in S.items()}; G["frozen encoder"] = frozen("react"); G["frozen encoder, past"] = frozen("past24"); G["larger coin"] = R["adv"]
    def acc(n, lab, m=None):
        y = R[lab]; g = G[n]; w = te & np.isfinite(y) & (y != 0) & np.isfinite(g) & (True if m is None else m); h = np.where(g == 0, .5, (np.sign(g) == np.sign(y)) * 1.0)[w]; return pd.DataFrame({"p": post[w], "d": day[w], "h": h}).groupby("p").agg(d=("d", "first"), h=("h", "mean"))
    def tst(x, d): s = pd.Series(x).groupby(np.asarray(d)).sum(); return round(float(np.sum(x) / np.sqrt((s ** 2).sum())), 2)
    def show(n, lab, m=None): a = acc(n, lab, m); return {"posts": len(a), "accuracy": round(float(a.h.mean() * 100), 1), "t": tst(a.h.to_numpy() - .5, a.d)}
    main_ = "trained (judged)" if "trained (judged)" in G else "bge_react"; res = {n: show(n, "react") for n in G if "past" not in n}; a = acc(main_, "react"); hv = [round(float(a.h[(a.d < MID // (24 * H)) == q].mean() * 100), 1) for q in (True, False)]; res["halves"] = hv
    for o in ("frozen encoder", "larger coin"): b = acc(o, "react"); k = a.index.intersection(b.index); x = a.h[k] - b.h[k]; res["against " + o] = {"diff_points": round(float(x.mean() * 100), 1), "t": tst(x.to_numpy(), a.d[k])}
    gap = np.abs(R["react"]); big = gap >= np.nanquantile(gap[te], 2 / 3); src = D.source.to_numpy()[i]; res["largest third of gaps"] = show(main_, "react", big); ex = np.array([not s.startswith("tg:") or "announcements" in s or "upbit" in s for s in src]); res["exchange notices"] = show(main_, "react", ex); res["news channels"] = show(main_, "react", ~ex)
    res["return from 3 to 60 minutes after"] = show(main_, "after"); res["return from 3 minutes to 24 hours after"] = show(main_, "r_3_24h")
    if "bge_past" in G: res["CONTROL which coin had moved more in the 24h before"] = {"trained": show("bge_past", "past24"), "frozen encoder": show("frozen encoder, past", "past24"), "trained, news channels": show("bge_past", "past24", ~ex)}; res["does the past-move reader predict the reaction?"] = show("bge_past", "react")
    c = [res[main_]["accuracy"] >= 53 and res[main_]["t"] >= 2, min(hv) > 50, res["against frozen encoder"]["t"] >= 2, res["against larger coin"]["t"] >= 2]; res["checks"] = [bool(v) for v in c]; res["verdict"] = "PASS" if all(c) else "FAIL"
    json.dump(res, open(f"{O}/pair_results.json", "w"), indent=1); [print(k, v) for k, v in res.items()]


if __name__ == "__main__":
    main(*map(os.path.expanduser, sys.argv[1:3]))
