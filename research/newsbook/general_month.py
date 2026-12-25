"""Rows of the weeks after the training data, built by the live code from Binance's public API: inputs, embeddings, the frozen model's scores (out of sample) and the outcome.
Usage: general_month.py BOOK_DIR OUT_DIR FROM(UTC)"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, f"{here}/../text"]
import general_book as G
from core import *
from core import Scorer
K = G.K; B, O = map(os.path.expanduser, sys.argv[1:3]); os.makedirs(O, exist_ok=True); mn = lambda x: pd.Timestamp(x).value // (60 * 10**9); t0 = time.time(); G.STOCKS |= set(json.load(open(f"{B}/model/stocks.json"))); net = K.Joint(f"{B}/model/joint.npz"); say = lambda *a: print(*a, f"| {time.time() - t0:.0f} s", flush=True)
quiet = lambda: (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 47) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime())
TL = int(time.time()) // 60 // H4 * H4; Ts = list(range(mn(sys.argv[3]), TL - DAY + 1, H4)); mk = K.Market(O); syms = mk.symbols(); mk.sym = {K.asset(x): x for x in syms}; cf = f"{O}/bars.pkl"; mk.B = pd.read_pickle(cf) if os.path.exists(cf) and pd.read_pickle(cf).time.max() >= TL else mk.fetch(TL, 499, syms); mk.B.to_pickle(cf); CF = mk.B.pivot(index="time", columns="asset", values="close"); say("closes", len(Ts), "bars to", pd.Timestamp(int(mk.B.time.max()) * 60 * 10**9), "coins", mk.B.asset.nunique())
raw = {}
for d in G.RAW + tuple(glob.glob(os.path.expanduser("~/algopipe-research/text_more/mf_*/raw"))):
    for f in glob.glob(f"{d}/*.jsonl"):
        for x in map(json.loads, open(f)):
            if (min(Ts) - 1700) * 60_000 <= x["published_ms"] <= max(Ts) * 60_000 and not x.get("edited"): raw.setdefault((x["source"], x["id"]), x)
raw = list(raw.values()); uni = set(json.load(open(f"{K.TEXT}/universe.json")))


class Keep(Scorer):
    def __init__(s): s.d = os.path.expanduser("~/algopipe-news/model"); s.tk = None; s.e = {}
    def embed(s, t):
        if t not in s.e: s.e[t] = np.asarray(Scorer.embed(s, t)).reshape(-1)
        return s.e[t]


sc = Keep(); rows = []; f_ = f"{O}/part.jsonl"; done = {}
for x in lines(f_) if os.path.exists(f_) else []: done.setdefault(x["entry"], []).append(x)
for T in Ts:
    while quiet(): time.sleep(20)
    if T in done: rows += [x for x in done[T] if "score" in x]; continue
    mk.prepare(T); r, _ = G.entering(G.recent_posts(T, 0, raw), T, uni); out = [x for x in K.score_posts(O, T, r, mk, sc, net, None) if "score" in x and "drop" not in x]; el = mk.el.iloc[-1].to_numpy(bool); c0 = mk.C.iloc[-1].to_numpy(float); c6 = CF.reindex([T + DAY]).reindex(columns=mk.C.columns).to_numpy(float)[0]; fw = np.clip(c6 / c0 - 1, -.9, 3); m_ = float(np.nanmean(fw[el]))
    for x in out: ci = mk.cols[x["coin"]]; i0 = (x["published_ms"] // 60_000 // H4 * H4 - mk.g[0]) // H4; v = float(mk.sig.iloc[i0, ci]); x["vol"] = v; x["y"] = float(np.clip((fw[ci] - m_) / (v * 6 ** .5), -4, 4)) if np.isfinite(fw[ci]) and v > 0 else None; x["e"] = [round(float(q), 6) for q in sc.embed(x["text"])]; add_line(f_, x)
    if not out: add_line(f_, {"entry": T})
    rows += out
    if (T // H4) % 12 == 0: say(pd.Timestamp(T * 60 * 10**9), "rows", len(rows))
R = pd.DataFrame([{k: x[k] for k in ("source", "id", "published_ms", "coin", "entry", "score", "y", "vol", "text")} for x in rows]).rename(columns={"entry": "T"}); R["y"] = R.y.astype(float); R.to_parquet(f"{O}/month_rows.parquet"); np.save(f"{O}/month_x.npy", np.array([[np.nan if v is None else v for v in x["x"]] for x in rows], np.float32)); np.save(f"{O}/month_e.npy", np.array([x["e"] for x in rows], np.float32))
q = R.dropna(subset=["y"]); g = q.groupby(["coin", "T"]).agg(s=("score", "mean"), y=("y", "first")); rk = lambda v: (v.rank() - (len(v) + 1) / 2) / v.rank().std(); p = rk(g.s) * rk(g.y); e = (p - p.mean()).groupby(g.index.get_level_values("T") // DAY).sum(); h = q[q.score.abs() >= net.cut]; pr = np.sign(h.score) * h.y * h.vol * 6 ** .5 * 1e4; d = pr.groupby(h["T"] // DAY).mean()
print(json.dumps({"rows": len(R), "with an outcome": len(q), "from": str(pd.Timestamp(int(R["T"].min()) * 60 * 10**9)), "to": str(pd.Timestamp(int(R["T"].max()) * 60 * 10**9)), "by source": R.source.value_counts().head(6).to_dict(), "old model on these weeks: rank correlation": round(float(p.mean()), 3), "t": round(float(p.mean() / (np.sqrt((e ** 2).sum()) / len(p))), 1), "above the cut": len(h), "share": round(len(h) / len(q), 3), "bps a trade before costs": round(float(pr.mean()), 0) if len(h) else None, "t by day": round(float(d.mean() / d.std() * len(d) ** .5), 1) if len(d) > 2 else None, "wins": round(float((pr > 0).mean()), 2) if len(h) else None, "shorts": round(float((h.score < 0).mean()), 2) if len(h) else None})); print("MONTH DONE")
