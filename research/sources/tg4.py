"""tg4_protocol.json. Usage: tg4.py posts|prep|fit|book EMBED_DIR (and `embed` in the encoder's venv)"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; O2 = os.path.expanduser("~/algopipe-research/" + os.environ.get("DIR2", "text_more2")); EMB = os.environ.get("EMB", ""); OUT2 = f"{O2}/test"; KEEP = [k for k in os.environ.get("KEEP", "").split(",") if k]; NAME = os.environ.get("NAME", "tg4")                                 # KEEP: only these of the four channels (tg4_combo_protocol.json)
if MODE_ in ("posts", "prep", "embed"):
    s = open(f"{here}/news_more.py").read(); a = 'O = os.path.expanduser("~/algopipe-research/text_more")'; assert s.count(a) == 1; exec(s.replace(a, 'O = os.path.expanduser("~/algopipe-research/text_more2")').replace("os.path.abspath(__file__)", repr(f"{here}/news_more.py"))); sys.exit()
src = open(f"{here}/why.py").read(); gsrc = open(f"{here}/general.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); data0 = data


def data():
    D, n0 = data0(); R2 = pd.read_parquet(f"{OUT2}/rows.parquet"); return pd.concat([D, pd.DataFrame({"pub": R2["pub"].to_numpy(), "T": R2["T"].to_numpy(), "asset": R2.asset.to_numpy().astype(str), "src": R2.source.to_numpy().astype(str), "y": R2.y4.to_numpy(), "vol": R2.vol.to_numpy(), "new": True})], ignore_index=True), n0


def fits():
    s0 = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); return ((p - m) / s, [np.mean").replace("for sd in range(seeds):", "for sd in range(100, 100 + seeds):"); assert "range(100, 100" in s0; sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s0.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); D_, n0 = data(); n1 = len(data0()[0]); bad = D_.asset.isin(list(hip - main - {"ANT", "BOT"})).to_numpy() & (D_["pub"] >= pd.Timestamp("2025-06-01").value).to_numpy(); assert (bad[:n1] == np.load(f"{OUT}/strong.npz")["bad"]).all(); bad |= (np.arange(len(D_)) >= n1) & ~D_.src.isin([f"tg:{k}" for k in KEEP]).to_numpy() if KEEP else False; print("rows", len(D_), "of the four channels", len(D_) - n1, D_.src[n1:].value_counts().to_dict(), "| stocks among them", int(bad[n1:].sum()), flush=True)
    X_ = (np.vstack([np.load(f"{E}/ml/present.npy"), np.load(f"{OUT}/e_ml.npy"), np.load(f"{OUT2}/e_ml.npy")]) if EMB == "ml" else np.vstack([X, np.load(f"{OUT}/e.npy").astype(float), np.load(f"{OUT2}/e.npy").astype(float)])).astype(np.float32); assert len(X_) == len(D_); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float), pd.read_parquet(f"{OUT2}/feat.parquet").to_numpy(float)]); y = np.nan_to_num(D_.y.to_numpy()); ok = np.isfinite(D_.y.to_numpy()) & ~bad; TA = D_["T"].to_numpy(); sc = np.full(len(y), np.nan); quiet = lambda: (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 48) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime())
    for a0 in range(F.W0, F.END, N.Q):
        while quiet(): time.sleep(20)
        tr = np.flatnonzero(ok & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; sc[te], _ = fit(Joint, ((X_ - X_[tr].mean(0)) / X_[tr].std()).astype(np.float32), scale(FA, tr).astype(np.float32), y - y[tr].mean(), np.ones(len(y)), A, V_, tr, te, seeds=5); print(pd.Timestamp(a0).date(), "training rows", len(tr), f"{time.time() - T00:.0f} s", flush=True)
    sc[bad] = np.nan; np.savez(f"{OUT2}/{NAME}.npz", more=sc, bad=bad); late = (TA >= W0) & (TA < END) & ~bad; b = np.r_[np.load(f"{OUT}/strong.npz")["both"], np.full(len(y) - n1, np.nan)]; i_ = np.arange(len(y)); print("rank correlation 24 h (t, coin-closes)"); print("  base, its posts            ", stat(rankprod(b, D_, late & (i_ < n1)))); print("  more, the same posts       ", stat(rankprod(sc, D_, late & (i_ < n1)))); print("  more, present sources      ", stat(rankprod(sc, D_, late & (i_ < n0))), "base", stat(rankprod(b, D_, late & (i_ < n0)))); print("  more, the five channels    ", stat(rankprod(sc, D_, late & (i_ >= n0) & (i_ < n1))), "base", stat(rankprod(b, D_, late & (i_ >= n0) & (i_ < n1))))
    for k in sorted(set(D_.src[n1:])): print(f"  more, {k:24s}", stat(rankprod(sc, D_, late & (D_.src == k).to_numpy())), "rows", int((late & (D_.src == k).to_numpy()).sum()))
    print("FIT DONE")


raw = ast_ = __import__("ast").literal_eval("'''" + gsrc[gsrc.index("extra = '''") + 11:gsrc.index("'''\nif MODE_")] + "'''"); c0 = raw.index("    def cuts(s, q):"); c1_ = raw.index("    print(\"the rule running in paper"); cutsrc = raw[c0:c1_]; body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_); z_ = body.index('    z = top(S, "old"); A = bk('); body = body[:z_]
extra = '''
    n1 = len(data0()[0]); T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); days = pd.to_datetime(np.asarray(g["ds"]) * DAY); c1 = (days >= "2024-04-01") & (days < "2025-07-01"); c2 = days >= "2025-07-01"; V = {}; more = np.load(f"{OUT2}/{NAME}.npz")["more"]; base = np.r_[np.load(f"{OUT}/strong.npz")["both"], np.full(len(more) - n1, np.nan)]; old = np.arange(len(more)) < n1; print("posts in the book's universe:", len(I), "of the four channels", int((I >= n1).sum()))
''' + cutsrc + '''
    RULES = (("base", base, 0), ("more data, same posts", np.where(old, more, np.nan), 0), ("more data and posts", more, 0), ("new posts only", np.where(old, np.nan, more), 0)) + ((("base, half 1h+", base, 1), ("more data and posts, half 1h+", more, 1)) if AGE is not None else ())
    for q in (.9, .8, .95):
        print(f"\\nstrongest {100 - q * 100:.0f}%: Sharpe choosing | checking | whole, by year | trades | t against base, checking")
        for nm, s, ag in RULES:
            c = cuts(s, q); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0) * (np.where(AGE[I] >= 60, .5, 1.) if ag else 1.); V[q, nm] = v = bk(z); print(f"  {nm:22s} {sh(v[c1]):5.2f} | {sh(v[c2]):5.2f} | {sh(v):5.2f} {[sh(v[yr == y]) for y in Y3]} | {(z != 0).sum()} trades, of the four channels {int(((z != 0) & (I >= n1)).sum())} | {tt(v[c2], V[q, 'base'][c2]) if nm != 'base' else '-'}", flush=True)
    if AGE is not None: k_ = "more data and posts, half 1h+"; t = tt(V[.9, k_][c2], V[.9, "base"][c2]); print("\\nthe one candidate:", k_, "| choosing", sh(V[.9, k_][c1]), "against base", sh(V[.9, "base"][c1]), "| checking", sh(V[.9, k_][c2]), "against base", sh(V[.9, "base"][c2]), "t", t, "->", "BETTER" if t >= 1.65 and sh(V[.9, k_][c2]) > sh(V[.9, "base"][c2]) else "NOT BETTER: base stays"); print("BOOK DONE"); return
    best = max(("more data, same posts", "more data and posts"), key=lambda k: sh(V[.9, k][c1])); t = tt(V[.9, best][c2], V[.9, "base"][c2]); print("\\nchosen on the first period:", best, "| in the second", sh(V[.9, best][c2]), "against base", sh(V[.9, "base"][c2]), "t", t); print("BETTER" if t >= 1.65 and sh(V[.9, best][c2]) > sh(V[.9, "base"][c2]) else "NOT BETTER: base stays"); print("BOOK DONE")
'''
AGE = None
if MODE_ == "book" and os.environ.get("AGEW"):
    D3, _ = data(); n = len(D3); bad = np.load(f"{OUT2}/{NAME}.npz")["bad"]; X_ = np.vstack([np.load(f"{E}/bge_target/e.npy"), np.load(f"{OUT}/e.npy"), np.load(f"{OUT2}/e.npy")]).astype(np.float32); assert len(X_) == n; X_ /= np.linalg.norm(X_, axis=1, keepdims=True); pub = D3["pub"].to_numpy(); a = D3.asset.to_numpy(); asrc = open(f"{here}/age.py").read(); exec(asrc[asrc.index("def stories"):asrc.index("off = [")]); first, _, _ = stories(.85); AGE = (pub - pub[first]) / (60 * 10**9); print("posts", n, "with a story an hour old or more", int((AGE >= 60).sum()), flush=True)
if MODE_ == "book": exec(body + extra); books()
else: fits()
