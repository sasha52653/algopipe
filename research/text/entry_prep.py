"""entry_protocol.json: moves since the post, and leave-one-year-out price and joint scores with stale and with refreshed inputs. Usage: entry_prep.py EMBED_DIR"""
import glob, itertools, json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
here = os.path.dirname(os.path.abspath(__file__)); E = os.path.expanduser(sys.argv[1]); T00 = time.time()
src = open(f"{here}/combo_prep.py").read(); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(src.split("S = {k: np.full(")[0]); exec("def lgb" + src.split("\ndef lgb")[1].split("\ndef news")[0])   # rows, jump, y0, y4, year, use, XP, split, out_of, scale, Joint, fit, lgb
T_ = -(-(pub + 180 * 10**9) // H4) * H4; Q = pd.read_parquet(f"{E}/entry/rich.parquet"); assert len(Q) == len(R); y4c = np.load(f"{E}/combo_scores.npz")["y4"]; assert np.allclose(np.nan_to_num(y4), np.nan_to_num(y4c)); y = y4; use = use & np.isfinite(y4)
# prices at 5 minutes before and 3 minutes after the post, for the coin and BTC (bars in the store are stamped at their end; cached klines at their start, open = price at that time)
want = {"m5": pm - 5 * MIN, "e3": pm + 3 * MIN}; PX = {k: np.full(len(R), np.nan) for k in want}; BX = {k: np.full(len(R), np.nan) for k in want}; allt = np.unique(np.concatenate(list(want.values())))
for d in np.unique(allt // DAY):
    f = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(d * DAY):%Y-%m-%d}.parquet"
    if not os.path.exists(f): continue
    q = pq.read_table(f, columns=["time", "instrument", "close"]).to_pandas(); q = q[q.time.isin(allt[allt // DAY == d])]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); M = q.pivot_table(index="time", columns="asset", values="close", aggfunc="last"); v = M.to_numpy()
    for k, tt_ in want.items():
        w = np.flatnonzero(tt_ // DAY == d); i, j = M.index.get_indexer(tt_[w]), M.columns.get_indexer(a[w]); PX[k][w] = np.where((i >= 0) & (j >= 0), v[i, j], np.nan); BX[k][w] = np.where(i >= 0, v[i, M.columns.get_loc("BTC")], np.nan)
b0 = pd.concat([pq.read_table(x, columns=["instrument"]).to_pandas().drop_duplicates() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); b0 = b0[~b0.instrument.str.contains("BUSD|USDC$|_")].drop_duplicates("instrument", keep="last"); sym = {asset_of(i, {}): i.split(":")[2] for i in b0.instrument}; ds = lambda t_: f"{pd.Timestamp(t_):%Y-%m-%d}"
def fill(ix, s_, dst):
    fs = [f"{K}/{s_}-{z}.parquet" for z in sorted({ds(tt_[i]) for i in ix for tt_ in want.values()})]; fs = [f for f in fs if os.path.exists(f)]
    if not fs: return
    k = pd.concat([pd.read_parquet(f, columns=["time", "open"]) for f in fs]).drop_duplicates("time"); se = pd.Series(k.open.to_numpy(float), index=k.time.astype("datetime64[ns]").astype("int64"))
    for n, tt_ in want.items(): dst[n][ix] = se.reindex(tt_[ix]).to_numpy()
ms = np.flatnonzero(~np.isfinite(PX["m5"] + PX["e3"])); [fill(ix.to_numpy(), s_, PX) for s_, ix in pd.Series(ms).groupby([sym[a[i]] for i in ms])]; mb = np.flatnonzero(~np.isfinite(BX["m5"] + BX["e3"])); fill(mb, "BTCUSDT", BX); print("price at the post known for", {int(Y): round(float(np.isfinite(PX["e3"] + BX["e3"])[year == Y].mean()), 3) for Y in YRS}, round(time.time() - T00), "s", flush=True)
CT = C.to_numpy()[np.minimum(i0, len(g) - 1), ci]; BT = C["BTC"].to_numpy()[np.minimum(i0, len(g) - 1)]; wait = (T_ - (pm + 3 * MIN)) / (240 * MIN); rel = lambda k: (CT / PX[k] - 1) - (BT / BX[k] - 1); chk = (PX["e3"] / PX["m5"] - 1 - (BX["e3"] / BX["m5"] - 1)) / (vol * (8 / 240) ** .5); m_ = np.isfinite(chk) & np.isfinite(rq); print("jump rebuilt from these prices: corr with the earlier one", round(float(np.corrcoef(np.clip(chk[m_], -12, 12), np.clip(rq[m_], -12, 12))[0, 1]), 5))
since = np.where(wait * 240 >= 1, rel("e3") / (vol * np.maximum(wait, 1 / 240) ** .5), 0); W_ = pd.DataFrame({"since": np.clip(since, -8, 8), "whole": np.clip(rel("m5") / (vol * np.maximum(wait + 8 / 240, 1 / 30) ** .5), -8, 8), "wait": wait}); W_["cont"] = W_.since * np.sign(jump); W_["abs_since"] = W_.since.abs(); W_["dfund"] = Q.x_fund_1d - Z.x_fund_1d; W_["dprem"] = Q.x_prem - Z.x_prem; W_["jump"] = jump; W_["abs_jump"] = np.abs(jump); W_["vol8"] = np.load(f"{E}/combo_vol8.npy"); W_["imb8"] = Z.x_imb8; print(W_[use].describe().loc[["count", "mean", "std"]].round(3).to_string())
XT = np.hstack([Q.drop(columns=["mc", "x_vol8", "x_imb8"]).to_numpy(float), W_.to_numpy(float), R[["p_vol", "p_adv"]].to_numpy(float)]); tn = [c for c in Q if c not in ("mc", "x_vol8", "x_imb8")] + list(W_) + ["p_vol", "p_adv"]; O_ = {k: np.full(len(R), np.nan) for k in ("price_stale", "price_T", "joint_stale", "joint_T")}; O2 = {}; imp = 0; yy = np.nan_to_num(y)
for Y in YRS:
    te = np.flatnonzero(year == Y); tr = np.intersect1d(out_of([Y]), np.flatnonzero(use)); A, V_ = split(tr, Y); Xs = (X - X[tr].mean(0)) / X[tr].std(); one = np.ones(len(y))
    for nm, M in (("stale", XP), ("T", XT)):
        O_["price_" + nm][te], m = lgb(M, yy, tr, te, V_, A); O_["joint_" + nm][te], _ = fit(Joint, Xs, scale(M, tr), yy - yy[tr].mean(), one, A, V_, tr, te)
        if nm == "T": q = m.feature_importance("gain"); imp = imp + q / q.sum()
    print("year", Y, round(time.time() - T00), "s", flush=True)
for A_, B_ in itertools.combinations(YRS, 2):
    rw = np.flatnonzero((year == A_) | (year == B_)); tr = np.intersect1d(out_of([A_, B_]), np.flatnonzero(use)); A, V_ = split(tr, A_ + B_); O2[f"price_T_{A_}_{B_}"] = s_ = np.full(len(R), np.nan); s_[rw], _ = lgb(XT, yy, tr, rw, V_, A)
print("top refreshed inputs", {tn[k]: round(float(v), 3) for k, v in sorted(enumerate(imp / 6), key=lambda x: -x[1])[:15]}); np.savez(f"{E}/entry_scores.npz", **O_, **O2); W_.assign(tbi4_T=Q.c_tbi_4h, oi4_T=Q.x_oi_4h, fund1_T=Q.x_fund_1d, surge_T=Q.c_vsurge).to_parquet(f"{E}/entry_state.parquet"); print("ENTRY PREP DONE", round(time.time() - T00), "s")
