"""Second half of the audit (exploratory). Usage: audit_fusion2.py prep|run EMBED_DIR"""
import os, re, sys
MODE, ARG = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], ARG]
import numpy as np, pandas as pd
import newsmodel as N, fusion as F
E = os.path.expanduser(ARG); PD = f"{E}/panel"; H4, DAY = N.H4, N.DAY


def base():
    b = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(C.index); g = np.arange(C.index[0], C.index[-1] + H4, H4); C, V = C.reindex(g), V.reindex(g); return C, V, V.rolling(42, min_periods=42).mean() * 6


if MODE == "prep":
    os.makedirs(PD, exist_ok=True); C, V, adv = base(); el = (adv >= 1e6) & C.notna(); el["BTC"] = False; sig = np.log(C).diff().rolling(180, min_periods=36).std(); r6 = C.shift(-6) / C - 1; rel = r6.sub(r6.where(el).clip(-.9, 3).mean(axis=1), axis=0); top = adv.where(el).rank(axis=1, ascending=False) <= 60; k = np.zeros(len(C), bool); k[::2] = True
    i, j = np.nonzero(top.to_numpy() & (sig.to_numpy() > 0) & (k & (C.index.to_numpy() >= pd.Timestamp("2021-02-01").value) & (C.index.to_numpy() < F.END))[:, None]); t = C.index.to_numpy()[i]; pd.DataFrame({"pub": t, "entry": t, "asset": C.columns.to_numpy()[j], "vol": sig.to_numpy()[i, j], "p_adv": np.log(adv.to_numpy()[i, j]), "rel24": rel.to_numpy()[i, j]}).to_parquet(f"{PD}/rows.parquet"); print("panel rows", len(i), flush=True)
    import richmarket as RM; RM.F.Y23 = pd.Timestamp("2100-01-01").value; RM.rows(PD); print("PREP DONE", flush=True); sys.exit()

import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_fusion.py")).read().split('print("\\n== B.')[0])
src_txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_fusion.py")).read(); exec(src_txt[src_txt.index("def wf("):src_txt.index("Xn = et.astype")]); A = np.load(f"{E}/audit_scores.npz"); nb, pb = A["nb"], A["pb"]
print("== D. the price side, trained at all times instead of only when a post appears")
G = pd.read_parquet(f"{PD}/rows.parquet"); GX = pd.read_parquet(f"{PD}/rich.parquet"); cols = [c for c in GX if c[:2] in ("c_", "x_") and c not in ("x_vol60", "x_imb60", "x_vol8", "x_imb8")]; gt = G["pub"].to_numpy(); gy = np.clip(G.rel24.to_numpy(float) / (G.vol.to_numpy() * 6 ** .5), -4, 4); gy = gy - np.nanmean(gy[gt < W0]); GM = GX[cols].to_numpy(np.float32); RM_ = Z[cols].to_numpy(np.float32); ps = np.full(len(y), np.nan); gs = np.full(len(gy), np.nan)
LP2 = dict(LP, min_child_samples=1000, num_leaves=31, num_threads=5)
for b in range(W0, END, Q):
    tr = np.flatnonzero((gt + DAY <= b) & np.isfinite(gy)); m = N.lgb.train(LP2, N.lgb.Dataset(GM[tr], gy[tr]), 300); q = np.flatnonzero((t >= b) & (t < min(b + Q, END))); ps[q] = m.predict(RM_[q]); u = np.flatnonzero((gt >= b) & (gt < min(b + Q, END))); gs[u] = m.predict(GM[u]); k = gs[u].std() + 1e-9; ps[q] /= k; gs[u] /= k
print("training rows: news times", len(y), "| all times", len(gy)); print("price model trained at news times, on posts:", stat(pb)); print("price model trained at all times, on posts: ", stat(ps)); mix = (pb + ps) / 2 ** .5; print("average of the two:                         ", stat(mix))
ok = np.isfinite(gs) & np.isfinite(gy); xs = pd.DataFrame({"t": gt[ok], "s": gs[ok], "y": gy[ok]}).groupby("t")[["s", "y"]].apply(lambda d: d.s.corr(d.y, method="spearman")); print("the all-times model over 60 coins every 8h: IC across coins", round(xs.mean(), 4), "t", round(N.I4.nwt(xs.to_numpy(), 6), 1), "| pooled", round(pd.Series(gs[ok]).corr(pd.Series(gy[ok]), method="spearman"), 4))
fin = np.isfinite(y); resid = y.copy(); r2 = np.full(len(y), np.nan)
print("\n== E. when the price has already reacted")
rq = R.p_react.to_numpy(float); up = np.sign(rq)
for lo_, hi_ in ((0, .5), (.5, 1), (1, 2), (2, 4), (4, 99)): w = (np.abs(rq) >= lo_) & (np.abs(rq) < hi_) & (pub >= F.Y23); print(f"reaction {lo_}-{hi_}x: news {stat(ns, w=w)} | price {stat(rs, w=w)} | follow the reaction {stat(up, w=w)}")
big = (np.abs(rq) >= 2); two = big & te & np.isfinite(ns) & np.isfinite(y); print("reaction over 2x, by news score third, average next 24h move in units:", {nm: (int(q.sum()), round(float(np.nanmean(y[q])), 3)) for nm, q in ((("low", two & (ns < np.quantile(ns[two], 1 / 3))), ("mid", two & (ns >= np.quantile(ns[two], 1 / 3)) & (ns < np.quantile(ns[two], 2 / 3))), ("high", two & (ns >= np.quantile(ns[two], 2 / 3)))))}); print("   coins:", pd.Series(a[two]).value_counts().head(6).to_dict(), "| coin-days", cd[two].nunique()); print("   halves:", stat(ns, w=big & (t < F.MID)), "|", stat(ns, w=big & (t >= F.MID))); dd = pd.Series(np.where(two, np.clip(ns, -4, 4) * y, np.nan)).groupby(day).mean().dropna().sort_values(); print("   daily average without its 5 best days:", round(dd.iloc[:-5].mean(), 3), "of", len(dd), "days"); print("   kinds:", pd.Series(kind[two]).value_counts().head(6).to_dict())
print("news without stock rows:", stat(ns, w=~stock))
print("\n== F. costs: slower trading"); exec("H = None\n" + src_txt[src_txt.index("h = pd.concat([pq.read_table(f, columns"):src_txt.index("hlr = R.on_hl")]); S72 = np.load(f"{D}/rich_scores_72h.npz"); hlr = R.on_hl.to_numpy()
for nm, s, hd in (("rich + news, 24h score, 24h hold", cs, 24), ("rich + news, 72h score, 72h hold", S72["rich+news"][:, 0], 72), ("news, 72h score, 72h hold", S72["news"][:, 0], 72), ("rich, 72h score, 72h hold", S72["rich"][:, 0], 72), ("news only after a >2x reaction, 24h", np.where(big, ns, np.nan), 24), ("average of both price models + news", (mix / np.nanstd(mix) + ns) / 2 ** .5, 24)): print(f"{nm:38s} {book(s, 'state', hd)}\n{'   Hyperliquid coins':38s} {book(s, 'state', hd, hlr)}", flush=True)
print("\n== G. posts we never use")
it = pd.read_parquet(f"{E}/../items.parquet", columns=["source", "published", "title", "text", "coins", "edited", "time_ok"]); it = it[it.time_ok]; txt = (it.title.fillna("") + "\n" + it.text.fillna("")); nc = it.coins.str.len(); only = it.coins.map(lambda c: list(c) == ["BTC"]); print("usable posts", len(it), "| no coin tag", round((nc == 0).mean(), 2), "| BTC only", round(only.mean(), 2), "| edited (dropped)", round(it.edited.fillna(False).astype(bool).mean(), 2))
uni = set(C.columns); nm = {}
for s in txt[~it.source.str.startswith("tg:") | it.source.str.contains("nnounce")]:
    for w, k in re.findall(r"((?:[A-Z][A-Za-z0-9.'-]+\s){1,3})\(([A-Z0-9]{2,12})\)", s): 
        w = re.sub(r"^(?:Will|List|Lists|Introducing|Binance|Bybit|OKX|Launch|Add|Adds|New|Listing|Support|The|Delist|And|On|For|With|Trade)\s", "", w.strip()); w = re.sub(r"^(?:List|Launch|Add|Support|Delist|The)\s", "", w); nm.setdefault(w, {}).setdefault(k, 0); nm[w][k] += 1
nm = {w: max(k, key=k.get) for w, k in nm.items() if len(w) >= 5 and sum(k.values()) >= 3 and max(k, key=k.get) in uni}; stop = {"Bitcoin", "Token", "Trading", "Binance", "Network", "Protocol", "Finance", "Digital", "World", "Smart", "Chain", "Tether", "Contract", "Futures", "Margin", "Perpetual", "Prediction", "Open", "Story", "Movement", "Space", "Orders", "Portal", "Threshold", "Audio", "Theta", "Origin", "Harvest", "Magic", "Sign", "Echo", "Resolv", "Plasma", "Cyber", "Maker", "Compound", "Balancer", "Flow", "Fusion", "Convert", "Launchpool", "Alpha", "Vanar", "Badger"}; nm = {w: k for w, k in nm.items() if w not in stop}; print("project names learned from exchange notices:", len(nm), dict(list(nm.items())[:12])); rx = re.compile(r"\b(" + "|".join(sorted(map(re.escape, nm), key=len, reverse=True)) + r")\b"); tg = it.source.str.startswith("tg:"); hit = [sorted({nm[m] for m in rx.findall(s)} - set(c)) for s, c in zip(txt[tg], it.coins[tg])]; hs = pd.Series(hit, index=it.index[tg]); print("news-channel posts naming a coin we did not tag:", int((hs.str.len() > 0).sum()), "of", int(tg.sum()), "| of these with no tag at all:", int(((hs.str.len() > 0) & (nc[tg] == 0)).sum()), "| top:", hs.explode().value_counts().head(12).to_dict()); print("AUDIT2 DONE")
