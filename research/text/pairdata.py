"""Rows, texts and reactions for pair_protocol.json. Usage: pairdata.py TEXT_DIR EMBED_DIR OUT_DIR"""
import glob, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyarrow.parquet as pq
import fusion as F, newsmodel as N, embed as M
from bt.data.panel import asset_of
from study import fetch_day


def main(T, E, O):
    os.makedirs(O, exist_ok=True); R0 = pd.read_parquet(f"{E}/bge/rows.parquet"); p = pd.read_parquet(f"{E}/bge/posts.parquet"); MIN = F.MIN
    d = pd.read_parquet(f"{T}/items.parquet"); d = d[d.time_ok & d.coins.str.len().between(1, 5) & (d.published < "2026-11-26")]; f = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip(); raw = {(s, t, tuple(c)): x for s, t, c, x in zip(d.source, d.published, d.coins, f)}
    txt = [raw.get((s, t, tuple(c))) for s, t, c in zip(p.source, p.published, p.coins)]; print("raw text missing", sum(x is None for x in txt)); q = R0.post.to_numpy(); a = R0.asset.to_numpy(); pub = R0["pub"].to_numpy(); pm = -(-pub // MIN) * MIN
    D = pd.DataFrame({"row": np.arange(len(R0)), "post": q, "asset": a, "pub": pub, "vol": R0.vol, "adv": R0.p_adv, "past24": R0.p_rel6 * R0.vol * 6 ** .5, "r_3_24h": R0.r_3_24h, "source": p.source.to_numpy()[q], "text": [M.mask_for(txt[i][:1200], p.coins[i], c) if txt[i] else p.masked[i] for i, c in zip(q, a)]})
    need = {"m5": pm - 5 * MIN, "e3": pm + 3 * MIN, "x60": pm + 60 * MIN}; P = {k: np.full(len(D), np.nan) for k in need}; B = {k: np.full(len(D), np.nan) for k in need}
    b = pd.concat([pq.read_table(x, columns=["time", "instrument"]).to_pandas() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); b = b[~b.instrument.str.contains("BUSD|USDC$|_")].drop_duplicates("instrument", keep="last"); sym = {asset_of(i, {}): i.split(":")[2] for i in b.instrument}
    allm = np.unique(np.concatenate(list(need.values()))); W = []
    for day in np.unique(allm // N.DAY):
        x = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(day * N.DAY):%Y-%m-%d}.parquet"
        if not os.path.exists(x): continue
        t = pq.read_table(x, columns=["time", "instrument", "close"]).to_pandas(); t = t[t.time.isin(allm[allm // N.DAY == day])]; t["asset"] = t.instrument.map({i: asset_of(i, {}) for i in t.instrument.unique()}); W.append(t.pivot_table(index="time", columns="asset", values="close", aggfunc="last"))      # stamped at the bar's end
    X = pd.concat(W).sort_index(); V = X.to_numpy()
    for k, t in need.items():
        i, j = X.index.get_indexer(t), X.columns.get_indexer(a); P[k] = np.where((i >= 0) & (j >= 0), V[i, j], np.nan); B[k] = np.where(i >= 0, V[i, X.columns.get_loc("BTC")], np.nan)
    cache = os.path.expanduser("~/algopipe-research/events/klines"); miss = np.flatnonzero(~np.isfinite(P["m5"] + P["x60"] + P["e3"])); mb = np.flatnonzero(~np.isfinite(B["m5"] + B["x60"])); ds = lambda t: f"{pd.Timestamp(t):%Y-%m-%d}"
    jobs = {(sym[a[i]], ds(t[i]), cache) for i in miss for t in need.values()} | {("BTCUSDT", ds(t[i]), cache) for i in mb for t in need.values()}; print("panel misses", len(miss), "symbol-days to read or fetch", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as ex: list(ex.map(fetch_day, sorted(jobs)))
    def fill(ix, s, dst):
        k = pd.concat([pd.read_parquet(f"{cache}/{s}-{z}.parquet") for z in sorted({ds(t[i]) for i in ix for t in need.values()})]).drop_duplicates("time"); se = pd.Series(k.open.to_numpy(float), index=k.time.astype("datetime64[ns]").astype("int64"))
        for n, t in need.items(): dst[n][ix] = se.reindex(t[ix]).to_numpy()
    for s, ix in pd.Series(miss).groupby([sym[a[i]] for i in miss]): fill(ix.to_numpy(), s, P)
    fill(mb, "BTCUSDT", B); D["react"] = P["x60"] / P["m5"] - 1; D["react_rel"] = np.clip((D.react - (B["x60"] / B["m5"] - 1)) / (D.vol * (65 / 240) ** .5), -6, 6); D["after"] = P["x60"] / P["e3"] - 1
    D.to_parquet(f"{O}/pairs.parquet"); m = D.groupby("post").asset.transform("size") > 1; t = pd.to_datetime(D["pub"]); print("rows", len(D), "with a reaction", int(D.react.notna().sum()), "| rows in multi-coin posts", int(m.sum())); g = D[m & D.react.notna()]; g = g[g.groupby("post").asset.transform("size") > 1]
    print("multi-coin posts by year:", g.groupby(pd.to_datetime(g["pub"]).dt.year).post.nunique().to_dict(), "| rows by year:", D.groupby(t.dt.year).size().to_dict()); print("gap between coins of a post, median", round(float(g.groupby("post").react.agg(np.ptp).median()) * 100, 3), "%"); print("PAIRDATA DONE", flush=True)


if __name__ == "__main__":
    main(*map(os.path.expanduser, sys.argv[1:4]))
