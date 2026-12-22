"""A separate model for large coins (protocol.json, frozen before any run). Usage: large.py prep|run OUT_DIR"""
import glob, json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "text"))
import newsmodel as N
import improve4 as I4
from bt.data.panel import asset_of
RAW, H4, DAY, Q = N.RAW, N.H4, N.DAY, N.Q; ts = lambda x: pd.Timestamp(x).value
W0, MID, END, HL0, FROM = map(ts, ("2023-01-01", "2025-01-01", "2026-11-25", "2024-10-01 04:00", "2021-03-01")); TOP, BASK, K = 10, 50, 6
OUT = {"BTC", "USDC", "FDUSD", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD", "XAU", "XAG", "PAXG", "XAUT", "XPT", "XPD", "BZ", "QQQ", "SPY", "SAMSUNG", "SKHYNIX", "DOTECO"}


def market():
    b = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b.pivot(index="time", columns="asset", values="close").sort_index(); g = np.arange(C.index[0], C.index[-1] + H4, H4); C = C.reindex(g); V = b.pivot(index="time", columns="asset", values="quote_volume").reindex(g)
    names = [set(pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()) for f in glob.glob(f"{RAW}/hyperliquid_api/bars/4h/*.parquet")]; names = set().union(*names); main = {asset_of(i, {}) for i in names if i.startswith("hl:perp:")}; hip = {i.split(":")[-1] for i in names if i.startswith("hl:hip3:")}
    bad = [c for c in C.columns if c in OUT or (c in hip and c not in main)]; print("excluded non-crypto:", len(bad), bad[:40]); liq = (V.rolling(540, min_periods=180).median() * 6).where(C.notna()); liq[bad] = np.nan
    rk = liq.rank(axis=1, ascending=False); return C, rk <= TOP, rk <= BASK, liq


def prep(out):
    os.makedirs(out, exist_ok=True); C, top, bk, liq = market(); sig = np.log(C).diff().rolling(180, min_periods=36).std(); r6 = C.shift(-K) / C - 1; rel = r6.sub(r6.where(bk).clip(-.9, 3).mean(axis=1), axis=0)
    i, j = np.nonzero(top.to_numpy() & (sig.to_numpy() > 0) & (C.index.to_numpy() >= FROM)[:, None] & (C.index.to_numpy() < END)[:, None]); t = C.index.to_numpy()[i]; R = pd.DataFrame({"pub": t, "entry": t, "asset": C.columns.to_numpy()[j], "vol": sig.to_numpy()[i, j], "p_adv": np.log(liq.to_numpy()[i, j]), "rel24": rel.to_numpy()[i, j]})
    R.to_parquet(f"{out}/rows.parquet"); print("rows", len(R), "coins ever in the top 10:", R.asset.nunique()); 
    for y, g in R.groupby(pd.to_datetime(R["pub"]).dt.year): print(y, (g.asset.value_counts() / g["pub"].nunique()).round(2).head(16).to_dict())
    import richmarket as RM; RM.F.Y23 = ts("2100-01-01"); RM.rows(out); print("PREP DONE", flush=True)


def book(Z, rows, C, bk, ret, fund, cost, sig, lag=0):
    """Z: scores per row; the staggered, hedged book's net return per bar (index = bar end)."""
    T = C.index; ok = np.isfinite(Z); i, j = T.get_indexer(rows["pub"].to_numpy()[ok]), C.columns.get_indexer(rows.asset.to_numpy()[ok]); A = np.zeros(C.shape); live = np.isfinite(C.to_numpy()[i, j]); A[i[live], j[live]] = (Z[ok] * .01 / rows.vol.to_numpy()[ok] / TOP)[live]
    A = pd.DataFrame(A).rolling(K, min_periods=1).mean().shift(lag).fillna(0).to_numpy(); m = (bk & C.notna()).to_numpy(float); h = m / np.maximum(m.sum(1, keepdims=True), 1); W = A - A.sum(1, keepdims=True) * h; W = np.where(np.isfinite(C.to_numpy()), W, 0)
    pr = (W[:-1] * np.nan_to_num(ret[1:])).sum(1); fu = -(W[:-1] * np.nan_to_num(fund[1:])).sum(1); d = np.abs(np.diff(np.vstack([np.zeros(W.shape[1]), W]), axis=0)).sum(1)[:-1]
    return pd.DataFrame({"gross": pr, "funding": fu, "cost": -d * cost / 1e4, "net": pr + fu - d * cost / 1e4, "to": d, "lev": np.abs(W[:-1]).sum(1)}, index=T[1:])


def daily(b, lo, hi): b = b[(b.index > lo) & (b.index <= hi)]; return b.groupby((b.index.to_numpy() - 1) // DAY).sum()


def st(d):
    x = d.net if isinstance(d, pd.DataFrame) else d; sd = x.std(); c = np.r_[0, x.cumsum()]; k = .2 / (sd * 365 ** .5); o = {"sharpe": round(float(x.mean() / sd * 365 ** .5), 2), "t": round(I4.nwt(x.to_numpy(), 5), 2), "net_pct_yr_at_20vol": round(float(x.mean() * 36500 * k), 1), "maxdd_at_20vol": round(float((np.maximum.accumulate(c) - c).max() * 100 * k), 1)}
    if isinstance(d, pd.DataFrame): o |= {f"{c}_at_20vol": round(float(d[c].mean() * 36500 * k), 1) for c in ("gross", "funding", "cost")}
    return o


def run(out):
    import lightgbm as lgb
    R = pd.read_parquet(f"{out}/rows.parquet"); X = pd.read_parquet(f"{out}/rich.parquet"); C, top, bk, _ = market(); t = R["pub"].to_numpy(); y = np.clip(R.rel24.to_numpy(float) / (R.vol.to_numpy() * K ** .5), -4, 4); fin = np.isfinite(y); tend = t + K * H4; res = {}
    c = [k for k in X if k.startswith("c_")]; x = [k for k in X if k.startswith("x_") and k not in ("x_vol60", "x_imb60", "x_vol8", "x_imb8")]; print("inputs", len(c), len(x), flush=True); S = {}
    if os.path.exists(f"{out}/scores.parquet"): q = pd.read_parquet(f"{out}/scores.parquet"); S = {k: q[k].to_numpy() for k in ("L1", "L2")}
    for nm, cols in (("L1", c), ("L2", c + x)):
        if nm in S: continue
        M = X[cols].to_numpy(float); s = np.full(len(y), np.nan); imp = 0
        for a in range(W0, END, Q):
            tr = np.flatnonzero((tend <= a) & fin); te = np.flatnonzero((t >= a) & (t < min(a + Q, END))); p = 0; q = 0
            for k in range(8):
                m = lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": .5, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 6, "seed": k}, lgb.Dataset(M[tr], y[tr]), 200); p = p + m.predict(M[te]) / 8; q = q + m.predict(M[tr]) / 8; imp = imp + m.feature_importance("gain") / m.feature_importance("gain").sum()
            s[te] = np.clip(p / q.std(), -2, 2)
        S[nm] = s; print(nm, "trained; top inputs", pd.Series(imp / imp.sum(), index=cols).sort_values(ascending=False).head(12).round(3).to_dict(), flush=True)
    R.assign(**S).to_parquet(f"{out}/scores.parquet"); S["tilt"] = np.where(t >= W0, 1.0, np.nan)
    def fund(files, cols, idx):
        f = pd.concat([pq.read_table(q, columns=["time", "instrument", "rate"]).to_pandas() for q in sorted(glob.glob(files))]); f = f[~f.instrument.str.contains("BUSD|USDC$|_|hip3")]; f["time"] = f.time if f.time.dtype == np.int64 else pd.to_datetime(f.time, utc=True).astype("datetime64[ns, UTC]").astype("int64"); f["asset"] = f.instrument.map({i: asset_of(i, {}) for i in f.instrument.unique()}); f["time"] = -(-(f.time // 10**9) // 14400) * H4      # whole seconds first: settlement stamps run a few ms late
        return f.pivot_table(index="time", columns="asset", values="rate", aggfunc="sum").reindex(index=idx, columns=cols).fillna(0).to_numpy()
    h = N.panel("hyperliquid_s3/bars/4h/*.parquet", "volume"); HC = h.pivot(index="time", columns="asset", values="close").reindex(index=C.index, columns=C.columns); V = {"bn": (C, fund(f"{RAW}/binance_archive/funding/-/*.parquet", C.columns, C.index)), "hl": (HC, fund(f"{RAW}/hyperliquid_api/funding/-/*.parquet", C.columns, C.index))}; ret = {k: (v[0] / v[0].shift(1) - 1).to_numpy() for k, v in V.items()}; print("funding, % a year, ETH 2025:", {k: round(float(V[k][1][(C.index >= ts("2025-01-01")) & (C.index < ts("2026-01-01")), C.columns.get_loc("ETH")].sum() * 100), 1) for k in V}, flush=True)
    B = lambda s, v, cost=6.5, lag=0: book(s, R, V[v][0], bk, ret[v], V[v][1], cost, None, lag); D = {}
    mc = json.load(open(os.path.expanduser("~/algopipe-research/modelc/improve5/base.json"))); mcd = pd.Series(mc["daily_100000"], index=[ts(str(z)[:10]) // DAY for z in mc["days_100000"]])
    for nm in ("L1", "L2", "tilt"):
        b, hb = B(S[nm], "bn"), B(S[nm], "hl"); d, hd = daily(b, W0, END), daily(hb, HL0, END); D[nm] = d; D[nm + "_hl"] = hd; o = {"binance": st(d), "binance_2023_24": st(daily(b, W0, MID)), "binance_2025_26": st(daily(b, MID, END)), "hyperliquid": st(hd), "by_year": {yr: st(daily(b, ts(f"{yr}-01-01"), min(ts(f"{yr + 1}-01-01"), END)))["sharpe"] for yr in (2023, 2024, 2025, 2026)}, "turnover_day_over_leverage": round(float(d.to.mean() / b[(b.index > W0)].lev.mean()), 2)}
        if nm != "tilt":
            z = S[nm]; ok = np.isfinite(z) & fin; ic = lambda w: round(float(pd.Series(z[ok & w]).corr(pd.Series(y[ok & w]), method="spearman")), 4); e = (R.asset == "ETH").to_numpy(); o["ic"] = {"all": ic(ok), "ETH": ic(e), "others": ic(~e), "across_coins": round(float(pd.DataFrame({"t": t[ok], "z": z[ok], "y": y[ok]}).groupby("t")[["z", "y"]].apply(lambda q: q.z.corr(q.y, method="spearman")).mean()), 4)}; m2 = X.mc.to_numpy(float); w = ok & np.isfinite(m2); o["ic"]["model_c_on_these_rows"] = round(float(pd.Series(m2[w]).corr(pd.Series(y[w]), method="spearman")), 4)
            o["without_ETH"] = st(daily(B(np.where(e, np.nan, z), "bn"), W0, END)); o["one_bar_later"] = st(daily(B(z, "bn", lag=1), W0, END)); o["cost_10.4"] = st(daily(B(z, "bn", 10.4), W0, END)); o["hl_without_ETH"] = st(daily(B(np.where(e, np.nan, z), "hl"), HL0, END))
        res[nm] = o
    tl = D["tilt"].net
    for nm in ("L1", "L2"):
        d = D[nm].net; a = pd.concat([d, tl], axis=1).dropna().to_numpy(); beta = np.cov(a.T)[0, 1] / a[:, 1].var(ddof=1); e = a[:, 0] - beta * a[:, 1]; o = res[nm]; o["after_size_tilt"] = {"beta": round(float(beta), 2), "corr": round(float(np.corrcoef(a.T)[0, 1]), 2), "t": round(I4.nwt(e, 5), 2)}
        j = pd.concat([mcd, D[nm + "_hl"].net], axis=1).dropna(); u = j / j.std(); mix = .7 * u.iloc[:, 0] + .3 * u.iloc[:, 1]; sh = lambda v: round(float(v.mean() / v.std() * 365 ** .5), 2); o["with_model_c"] = {"days": len(j), "corr": round(float(j.corr().iloc[0, 1]), 2), "model_c_sharpe": sh(u.iloc[:, 0]), "book_sharpe": sh(u.iloc[:, 1]), "mix_70_30_sharpe": sh(mix)}
        ch = [o["binance"]["t"] >= 2 and o["binance_2023_24"]["sharpe"] > 0 and o["binance_2025_26"]["sharpe"] > 0, o["hyperliquid"]["sharpe"] > 0, o["after_size_tilt"]["t"] >= 2, o["with_model_c"]["mix_70_30_sharpe"] > o["with_model_c"]["model_c_sharpe"]]; o["checks"] = [bool(v) for v in ch]; o["result"] = "PASS" if all(ch) else "FAIL"
    j = (D["L2"].net / D["L2"].net.std() - D["L1"].net / D["L1"].net.std()).dropna(); res["L2_vs_L1_equal_vol_t"] = round(I4.nwt(j.to_numpy(), 5), 2); pd.DataFrame({k: v.net for k, v in D.items()}).to_parquet(f"{out}/daily.parquet")
    json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float), "\nLARGE DONE", flush=True)


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]](os.path.expanduser(sys.argv[2]))
