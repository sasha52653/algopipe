"""month_test_protocol.json. Usage: month_test.py fit|eval EMBED_DIR base|large [SEEDS]"""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, f"{here}/../newsbook"]; MODE, E, KIND = sys.argv[1], os.path.expanduser(sys.argv[2]), sys.argv[3]; NS = int(sys.argv[4]) if len(sys.argv) > 4 else 30; O_ = os.path.expanduser("~/algopipe-research/text_more/test"); OB = f"{O_}_b"; MD = os.path.expanduser("~/algopipe-news4/month"); OUT = f"{OB}/month_{KIND}.npy"; import numpy as np, pandas as pd
MR = pd.read_parquet(f"{MD}/month_rows.parquet"); DAYM = 1440


def fits():
    src = open(f"{TX}/combo_prep.py").read().replace("for sd in range(seeds):", "for sd in range(BASE, BASE + seeds):"); assert "range(BASE, BASE" in src; sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; g = globals(); exec(src.split("S = {k: np.full(")[0], g); torch.set_num_threads(5)
    R1 = pd.concat([pd.read_parquet(f"{q}/rows.parquet", columns=["T", "y4"]) for q in (O_, OB)], ignore_index=True); bad = np.load(f"{OB}/strong_b.npz")["bad"]; T_ = np.r_[-(-(pub + 180 * 10**9) // H4) * H4, R1["T"].to_numpy()]; yy = np.r_[np.where(use & np.isfinite(y4), y4, np.nan), R1.y4.to_numpy()]; ok = np.isfinite(yy) & ~bad & (T_ + DAY <= F.END); FF = pd.read_parquet(f"{E}/entry/compact.parquet"); XT = np.vstack([FF.to_numpy(float), *(pd.read_parquet(f"{q}/feat.parquet")[list(FF.columns)].to_numpy(float) for q in (O_, OB)), np.load(f"{MD}/month_x.npy").astype(float)]); n0 = len(yy); nm = len(MR)
    XX = np.load(f"{OB}/large_e.npy").astype(np.float32) if KIND == "large" else np.vstack([X, *(np.load(f"{q}/e.npy") for q in (O_, OB)), np.load(f"{MD}/month_e.npy")]).astype(np.float32); assert len(XX) == n0 + nm == len(XT), (len(XX), n0, nm); yy = np.r_[np.nan_to_num(yy), np.zeros(nm)]; T_ = np.r_[T_, MR["T"].to_numpy() * 60 * 10**9]; tr = np.flatnonzero(ok); te = np.arange(n0, n0 + nm); q = np.quantile(T_[tr], .8); A, V_ = tr[T_[tr] + DAY <= q], tr[T_[tr] > q]; Xs = ((XX - XX[tr].mean(0)) / XX[tr].std()).astype(np.float32); Zs = scale(XT, tr).astype(np.float32); S = np.load(OUT) if os.path.exists(OUT) else np.zeros((0, nm), np.float32); t0 = time.time(); print(KIND, "training rows", len(tr), "inputs", Xs.shape[1], "seeds done", len(S), flush=True)
    for b in range(len(S), NS):
        while (lambda t: (t.tm_hour % 4 == 3 and t.tm_min >= 46) or (t.tm_hour % 4 == 0 and t.tm_min < 20))(time.gmtime()): time.sleep(20)
        g["BASE"] = 200 + b; p, _ = fit(Joint, Xs, Zs, yy - yy[tr].mean(), np.ones(len(yy)), A, V_, tr, te, seeds=1); S = np.vstack([S, np.asarray(p, np.float32)[None]]); np.save(OUT, S); print("seed", b, f"{time.time() - t0:.0f} s", flush=True)
    print("FIT DONE")


def rk(v): r = v.rank(); return (r - (len(v) + 1) / 2) / r.std()


def table(s):
    """Per coin and close on Hyperliquid coins: mean score, outcome in bps."""
    hl = set(json.load(open(os.path.expanduser("~/algopipe-news/snap/coins.json")))); d = MR.assign(s=s, r=MR.y * MR.vol * 6 ** .5 * 1e4); d = d[d.coin.isin(hl) & d.y.notna()]; return d.groupby(["coin", "T"]).agg(s=("s", "mean"), r=("r", "first"), y=("y", "first"))


def perf(s):
    g = table(s); p = rk(g.s) * rk(g.y); day = g.index.get_level_values("T") // DAYM; e = (p - p.mean()).groupby(day).sum(); k = g.s.abs() >= g.s.abs().quantile(.9); w = np.sign(g.s[k]) * g.r[k]; dd = w.groupby(day[k]).mean(); return {"rank corr": round(float(p.mean()), 3), "t": round(float(p.mean() / (np.sqrt((e ** 2).sum()) / len(p))), 1), "top 10%: trades": int(k.sum()), "bps": round(float(w.mean())), "day t": round(float(dd.mean() / dd.std() * len(dd) ** .5), 1), "wins": round(float((w > 0).mean()), 2), "shorts": round(float((g.s[k] < 0).mean()), 2)}, p


def agree(a, b): ga, gb = table(a).s, table(b).s; ka, kb = ga.abs() >= ga.abs().quantile(.9), gb.abs() >= gb.abs().quantile(.9); return round(float(np.corrcoef(ga, gb)[0, 1]), 3), round(float((ka & kb).sum() / ka.sum()), 2)


def evaluate():
    S = np.load(f"{OB}/month_base.npy"); n = len(S); m = lambda i: S[list(i)].mean(0); out = {"seeds": n}; f5 = [perf(m(range(i, i + 5)))[0] for i in range(0, n - 4, 5)]; print("the net that ran until today (5 seeds, as it was):", perf(MR.score.to_numpy())[0])
    out["one run, average of all"] = {k: round(float(np.mean([perf(S[i])[0][k] for i in range(n)])), 3) for k in ("rank corr", "bps")}; out["ensembles of 5"] = {k: [round(float(np.mean([x[k] for x in f5])), 3), round(float(np.min([x[k] for x in f5])), 3), round(float(np.max([x[k] for x in f5])), 3)] for k in ("rank corr", "bps")}; out["ensembles of 15"] = [perf(m(range(0, 15)))[0], perf(m(range(15, 30)))[0]]; out["all 30"] = perf(m(range(n)))[0]
    out["agreement, correlation and share of the same strongest 10%"] = {"1 v 1": agree(S[0], S[1]), "5 v 5": [agree(m(range(i, i + 5)), m(range(i + 5, i + 10))) for i in (0, 10, 20)], "15 v 15": agree(m(range(0, 15)), m(range(15, 30)))}; a5 = float(np.mean([x[0] for x in out["agreement, correlation and share of the same strongest 10%"]["5 v 5"]])); a15 = out["agreement, correlation and share of the same strongest 10%"]["15 v 15"][0]; out["1 verdict"] = ("STABLER" if a15 - a5 >= .05 else "NOT STABLER") + (", USE 30" if a15 - a5 >= .05 and out["all 30"]["bps"] >= out["ensembles of 5"]["bps"][0] else "")
    if os.path.exists(f"{OB}/month_large.npy"):
        L = np.load(f"{OB}/month_large.npy"); pl, ql = perf(L.mean(0)); pb, qb = perf(S[:len(L)].mean(0)); d = ql - qb; e = (d - d.mean()).groupby(d.index.get_level_values("T") // DAYM).sum(); t = float(d.mean() / (np.sqrt((e ** 2).sum()) / len(d))); out["larger text model"] = {"seeds": len(L), "large": pl, "base, same number of seeds": pb, "rank corr difference": round(float(d.mean()), 3), "t": round(t, 1), "agreement large v base": agree(L.mean(0), S[:len(L)].mean(0)), "both averaged": perf(L.mean(0) + S[:len(L)].mean(0))[0]}; out["2 verdict"] = "BETTER" if t >= 1.65 and pl["bps"] > pb["bps"] else "NOT BETTER"
    print(json.dumps(out, indent=1)); json.dump(out, open(f"{OB}/month_test.json", "w"), indent=1); print("EVAL DONE")


{"fit": fits, "eval": evaluate}[MODE]()
