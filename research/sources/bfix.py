"""Coins whose name ends in B (BNB, ARB, SHIB, TRB ...) were missing from every news data set: the filter against BUSD pairs also matched 'BNBUSDT'. This builds their rows with the right filter.
Usage: bfix.py posts|prep|embed EMBED_DIR   (embed in the encoder's venv)"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; s = open(f"{here}/news_more.py").read(); a = s.count('"BUSD|USDC$|_"'); s = s.replace('"BUSD|USDC$|_"', '"BUSD$|USDC$|_"').replace('if not any(w in i for w in ("BUSD", "_")) and not i.endswith("USDC")', 'if "_" not in i and not i.endswith(("BUSD", "USDC"))').replace('OUT = f"{O}/test"', 'OUT = f"{O}/test_b"').replace("os.path.abspath(__file__)", repr(f"{here}/news_more.py")); s = s.replace("    v8 = np.log((V8[:, 0]", "    fill_btc(pm, B0, B3)\n    v8 = np.log((V8[:, 0]"); assert a == 1 and s.count("fill_btc(pm") == 1 and 'endswith(("BUSD", "USDC"))' in s and "test_b" in s; sys.argv = ["x", MODE_, E_]; exec(s[:s.index('{"posts": posts,')])


def fill_btc(pm, B0, B3):
    """Bitcoin's minutes before 2023 come from the cached daily klines (stamped at their start: the open is the price at that minute)."""
    M = 60 * 10**9; DY = 1440 * M; K = os.path.expanduser("~/algopipe-research/events/klines"); i = np.flatnonzero(~np.isfinite(B0 + B3)); C = {}
    def px(t):
        d = t // DY
        if d not in C: f = f"{K}/BTCUSDT-{pd.Timestamp(int(d) * DY):%Y-%m-%d}.parquet"; C[d] = (lambda x: dict(zip(x.time.astype("datetime64[ns]").astype("int64"), x.open)))(pd.read_parquet(f)) if os.path.exists(f) else {}
        return C[d].get(t, np.nan)
    for k in i: B0[k], B3[k] = px(pm[k] - 5 * M), px(pm[k] + 3 * M)
    print("bitcoin filled from the older files:", int(np.isfinite(B0 + B3)[i].sum()), "of", len(i), flush=True)


def b_posts():
    from embed import mask_for
    new = pd.read_parquet(f"{O}/test/posts.parquet"); new = new[new.asset.str.endswith("B")]; p = pd.read_parquet(f"{E}/bge/posts.parquet"); it = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/items.parquet"), columns=["source", "published", "title", "text", "coins"]); raw = {(s_, t, tuple(c)): ((a_ or "") + "\n" + (b_ or "")).strip() for s_, t, c, a_, b_ in zip(it.source, it.published, it.coins, it.title.fillna(""), it.text.fillna(""))}; o, gone = [], 0
    for s_, t, c in zip(p.source, p.published, p.coins):
        for k in c:
            if not k.endswith("B"): continue
            x = raw.get((s_, t, tuple(c)))
            if x is None: gone += 1; continue
            o.append((s_, pd.Timestamp(t).value, k, mask_for(x[:1200], list(c), k), len(c) > 1, x[:160]))
    old = pd.DataFrame(o, columns=new.columns); D = pd.concat([old, new], ignore_index=True); D.to_parquet(f"{OUT}/posts.parquet"); print("present posts x coins", len(old), "without raw text", gone, "| new", len(new), "|", D.asset.value_counts().head(10).to_dict()); print("POSTS DONE")


{"posts": b_posts, "prep": prep, "embed": embed}[MODE_]()
