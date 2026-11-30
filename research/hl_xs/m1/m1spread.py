"""1-minute perp-spot spread model (Binance USD-M perp vs Binance spot), test 2024-07..2026-10.
Universe: per quarter, the top 60 perps by volume in the previous quarter + coins with a 0.5% gap event in the previous 12 months (4h data).
Target: P&L of short perp + long spot entered at the next minute's close and held 60 minutes (convergence + funding paid).
LightGBM walk-forward, refit every quarter on all earlier candidate rows (1-day gap).
  python3 m1spread.py download | features | fit | trade   (run on a 32-vCPU pod)
"""
import concurrent.futures as cf, glob, io, json, os, sys, time, urllib.request, zipfile
import numpy as np, pandas as pd

W = os.environ.get("M1_DIR", "/workspace/m1"); INP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "m1_inputs.json")))
U, SPOT = INP["universe"], INP["spot"]; BASE = "https://data.binance.vision"
QS = sorted(U); END = pd.Timestamp("2026-11-01", tz="UTC")
TEST_FROM = pd.Timestamp(os.environ.get("M1_TEST_FROM", "2024-07-01"), tz="UTC")
H = 60

def months_for(coin):
    if os.environ.get("M1_MONTHS"): return os.environ["M1_MONTHS"].split(",")
    ms = set()
    for q in QS:
        if coin in U[q]:
            q0 = pd.Timestamp(q, tz="UTC")
            for k in range(-1, 3):
                m = (q0 + pd.DateOffset(months=k)); ms.add(m.strftime("%Y-%m"))
    return sorted(m for m in ms if m <= "2026-10")

def fetch(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(1 + 2 * k)
        except Exception:
            time.sleep(1 + 2 * k)
    return None

def parse(b, cols):
    if not b: return None
    z = zipfile.ZipFile(io.BytesIO(b)); raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
    t = df[0].values; t = np.where(t > 1e14, t / 1000, t)
    out = pd.DataFrame({c: df[i].values for c, i in cols.items()}, index=(t // 60000).astype(np.int64))
    return out[~out.index.duplicated()]

KC = {"c": 4, "qv": 7, "tbq": 10}

def dl_coin(coin):
    p = f"{W}/raw/{coin}.npz"
    if os.path.exists(p): return coin, "cached"
    sp = SPOT.get(coin); ms = months_for(coin); parts = {"perp": [], "spot": []}; fund = []
    for m in ms:
        a = parse(fetch(f"{BASE}/data/futures/um/monthly/klines/{coin}/1m/{coin}-1m-{m}.zip"), KC)
        if a is not None: parts["perp"].append(a)
        if sp:
            b = parse(fetch(f"{BASE}/data/spot/monthly/klines/{sp}/1m/{sp}-1m-{m}.zip"), KC)
            if b is not None: parts["spot"].append(b)
        f = fetch(f"{BASE}/data/futures/um/monthly/fundingRate/{coin}/{coin}-fundingRate-{m}.zip")
        if f:
            z = zipfile.ZipFile(io.BytesIO(f)); d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
            d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float); fund.append(d[[0, 2]].values)
    if not parts["perp"] or not parts["spot"]:
        np.savez(p, empty=1); return coin, "no data"
    P = pd.concat(parts["perp"]); S = pd.concat(parts["spot"]); P = P[~P.index.duplicated()]; S = S[~S.index.duplicated()]
    F = np.concatenate(fund) if fund else np.zeros((0, 2))
    np.savez(p, pm=P.index.values, pc=P.c.values.astype(np.float64), pqv=P.qv.values.astype(np.float32), ptb=P.tbq.values.astype(np.float32),
             sm=S.index.values, sc=S.c.values.astype(np.float64), sqv=S.qv.values.astype(np.float32), stb=S.tbq.values.astype(np.float32), ft=F[:, 0], fr=F[:, 1])
    return coin, f"{len(P)} perp, {len(S)} spot, {len(F)} funding"

def cmd_download():
    os.makedirs(f"{W}/raw", exist_ok=True); coins = sorted(SPOT) if not os.environ.get("M1_COINS") else os.environ["M1_COINS"].split(","); t0 = time.time()
    with cf.ThreadPoolExecutor(48) as ex:
        for k, (c, msg) in enumerate(ex.map(dl_coin, coins)):
            if k % 20 == 0: print(k, len(coins), c, msg, round(time.time() - t0), "s", flush=True)
    print("DOWNLOAD DONE", round(time.time() - t0), flush=True)

FEATS = None

def coin_rows(coin):
    z = np.load(f"{W}/raw/{coin}.npz")
    if "empty" in z: return None
    m0 = int(max(z["pm"].min(), z["sm"].min())); m1 = int(min(z["pm"].max(), z["sm"].max()))
    idx = np.arange(m0, m1 + 1)
    def ser(m, v, fill):
        s = pd.Series(v, index=m).reindex(idx)
        return s.ffill(limit=30) if fill else s.fillna(0.0)
    P, S = ser(z["pm"], z["pc"], True), ser(z["sm"], z["sc"], True)
    pqv, ptb, sqv, stb = ser(z["pm"], z["pqv"], False), ser(z["pm"], z["ptb"], False), ser(z["sm"], z["sqv"], False), ser(z["sm"], z["stb"], False)
    ratio = P / S; mult = 10 ** np.round(np.log10(np.nanmedian(ratio.values))); gap = ratio / mult - 1
    live = P.notna() & S.notna() & (pqv.rolling(60, min_periods=1).sum() > 0) & (sqv.rolling(60, min_periods=1).sum() > 0)
    gap = gap.where(live)
    r = lambda x, n: x.rolling(n, min_periods=max(1, n // 3))
    lp, ls = np.log(P), np.log(S)
    d = {}
    d["gap"] = gap; d["gap_l1"] = gap.shift(1); d["gap_l5"] = gap.shift(5)
    for n in (5, 15, 60, 240, 1440): d[f"gap_m{n}"] = r(gap, n).mean()
    d["gap_sd60"], d["gap_sd1440"] = r(gap, 60).std(), r(gap, 1440).std()
    d["gap_z"] = (gap - d["gap_m1440"]) / d["gap_sd1440"]; d["gap_max60"] = r(gap, 60).max(); d["gap_min60"] = r(gap, 60).min()
    above = (gap > 0.002).astype(float); grp = (above != above.shift()).cumsum(); d["run_above"] = above.groupby(grp).cumsum()
    for n in (1, 5, 15, 60, 240): d[f"pr{n}"] = lp.diff(n)
    for n in (1, 5, 15, 60): d[f"sr{n}"] = ls.diff(n)
    d["sp_rel5"], d["sp_rel15"] = d["sr5"] - d["pr5"], d["sr15"] - d["pr15"]
    for n in (1, 5, 15, 60):
        d[f"ptbi{n}"] = 2 * r(ptb, n).sum() / r(pqv, n).sum() - 1; d[f"stbi{n}"] = 2 * r(stb, n).sum() / r(sqv, n).sum() - 1
    d["lpv5"], d["lpv60"], d["lsv5"], d["lsv60"] = np.log1p(r(pqv, 5).sum()), np.log1p(r(pqv, 60).sum()), np.log1p(r(sqv, 5).sum()), np.log1p(r(sqv, 60).sum())
    d["share60"] = r(sqv, 60).sum() / (r(sqv, 60).sum() + r(pqv, 60).sum()); d["pv_burst"] = np.log1p(r(pqv, 5).sum() * 12) - np.log1p(r(pqv, 1440).sum() / 24)
    d["rv60"], d["rv1440"] = r(lp.diff(), 60).std(), r(lp.diff(), 1440).std()
    # funding: last rate, past-24h sum, minutes to next settlement
    ft, fr = z["ft"], z["fr"]; o = np.argsort(ft); ft, fr = ft[o], fr[o]
    tms = (idx + 1) * 60000
    k = np.searchsorted(ft, tms, side="right") - 1
    last = np.where(k >= 0, fr[np.clip(k, 0, None)], np.nan); d["f_last"] = pd.Series(last, index=idx)
    cs = np.r_[0.0, np.cumsum(fr)]; k24 = np.searchsorted(ft, tms - 86400000, side="right")
    d["f_24h"] = pd.Series(cs[k + 1] - cs[k24], index=idx)
    nxt = np.searchsorted(ft, tms, side="right"); iv = np.median(np.diff(ft)) if len(ft) > 2 else 8 * 3600000
    lastt = np.where(k >= 0, ft[np.clip(k, 0, None)], np.nan)
    d["min_to_fund"] = pd.Series(((lastt + iv) - tms) / 60000, index=idx).clip(0, 600)
    d["fund_iv_h"] = pd.Series(np.full(len(idx), iv / 3600000), index=idx)
    d["hour"] = pd.Series((idx // 60) % 24, index=idx).astype(float)
    D = pd.DataFrame(d)
    # target: enter at close of t+1, exit at close of t+1+H, funding settled in between
    Pv, Sv = P.values, S.values; n = len(idx); e, x = np.arange(n) + 1, np.arange(n) + 1 + H
    ok = x < n; y = np.full(n, np.nan)
    conv = np.full(n, np.nan); conv[ok] = (Sv[x[ok]] / Sv[e[ok]] - 1) - (Pv[x[ok]] / Pv[e[ok]] - 1)
    te, tx = (idx + 2) * 60000, (idx + 2 + H) * 60000
    fpaid = cs[np.searchsorted(ft, tx, side="right")] - cs[np.searchsorted(ft, te, side="right")]
    D["conv"], D["fpaid"] = conv, fpaid; D["y"] = D["conv"] + D["fpaid"]
    D["y"] = D["y"].where(live.shift(-1 - H, fill_value=False).values & live.values)
    # minute timestamps, quarter membership
    ts = pd.to_datetime(idx * 60000, unit="ms", utc=True); inq = np.zeros(n, bool)
    for q in QS:
        if coin in U[q]:
            q0 = pd.Timestamp(q, tz="UTC"); inq |= np.asarray((ts >= q0) & (ts < q0 + pd.DateOffset(months=3)))
    D["inq"] = inq & live.values & (ts < END)
    cand = D["inq"] & ((D["gap"] >= float(os.environ.get("M1_CAND", "0.0015"))) | ((D["min_to_fund"] <= H) & (D["f_last"] >= 0.001)))
    np.savez_compressed(f"{W}/series/{coin}.npz", idx=idx, P=Pv, S=Sv, gap=gap.values, inq=D["inq"].values, ft=ft, fr=fr,
                        sqv60=r(sqv, 60).sum().values.astype(np.float32), pqv60=r(pqv, 60).sum().values.astype(np.float32))
    C = D[cand.values].copy(); C["minute"] = idx[cand.values]; C["coin"] = coin
    return C

def cmd_features():
    os.makedirs(f"{W}/series", exist_ok=True); coins = [c for c in sorted(SPOT) if os.path.exists(f"{W}/raw/{c}.npz")]; t0 = time.time(); parts = []
    with cf.ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as ex:
        for k, C in enumerate(ex.map(coin_rows, coins, chunksize=2)):
            if C is not None and len(C): parts.append(C)
            if k % 20 == 0: print(k, len(coins), round(time.time() - t0), "s", flush=True)
    A = pd.concat(parts, ignore_index=True); A.to_parquet(f"{W}/cand.parquet")
    print("FEATURES DONE rows", len(A), "coins", A.coin.nunique(), round(time.time() - t0), "s", flush=True)

def feats(A): return [c for c in A.columns if c not in ("conv", "fpaid", "y", "inq", "minute", "coin")]

def cmd_fit():
    import lightgbm as lgb
    A = pd.read_parquet(f"{W}/cand.parquet"); F = feats(A); t = pd.to_datetime(A.minute.values * 60000, unit="ms", utc=True)
    A["pred"] = np.nan; imp = None
    tq = pd.date_range(TEST_FROM, pd.Timestamp("2026-10-01", tz="UTC"), freq="QS-JAN")
    for q in tq:
        tr = (t < q - pd.Timedelta(days=1)) & A.y.notna().values; te = (t >= q) & (t < q + pd.DateOffset(months=3))
        if te.sum() == 0 or tr.sum() < 1000: continue
        Xtr = A.loc[tr, F].values.astype(np.float32); ytr = A.loc[tr, "y"].clip(-0.03, 0.03).values
        if len(Xtr) > 6_000_000:
            s = np.random.default_rng(0).choice(len(Xtr), 6_000_000, replace=False); Xtr, ytr = Xtr[s], ytr[s]
        m = lgb.LGBMRegressor(n_estimators=500, num_leaves=63, learning_rate=0.05, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, min_child_samples=500, n_jobs=os.cpu_count(), verbose=-1, random_state=0)
        m.fit(Xtr, ytr); A.loc[te, "pred"] = m.predict(A.loc[te, F].values.astype(np.float32)); imp = m.feature_importances_
        print("fit", q.date(), "train", len(Xtr), "test", int(te.sum()), flush=True)
    A[["coin", "minute", "pred", "y", "conv", "fpaid", "gap"]].to_parquet(f"{W}/pred.parquet")
    json.dump({k: round(float(v), 4) for k, v in sorted(zip(F, imp / imp.sum()), key=lambda x: -x[1])[:15]}, open(f"{W}/imp.json", "w"))
    print("FIT DONE", flush=True)

def sim(coin, sigmode, thr, ex_thr, delay, Pm):
    """Minute-level: signal at close of t, trade at close of t+delay. Exit when the signal falls below ex_thr (or the coin leaves the
    candidate set / universe), max 24h. Returns trades: (minute_in, hold_min, conv, funding, spot $vol 60m at entry, gap at entry)."""
    z = np.load(f"{W}/series/{coin}.npz"); idx, Pv, Sv, gap, inq = z["idx"], z["P"], z["S"], z["gap"], z["inq"]
    ft, fr = z["ft"], z["fr"]; cs = np.r_[0.0, np.cumsum(fr)]; n = len(idx)
    if sigmode == "model":
        sig = np.full(n, -np.inf); pos = np.searchsorted(idx, Pm[0]); sig[pos] = Pm[1]
    else:
        sig = np.where(np.isfinite(gap), gap, -np.inf)
    sig = np.where(inq, sig, -np.inf); t0 = np.searchsorted(idx, int(TEST_FROM.value // 60_000_000_000))
    out = []; i = t0
    cand = np.nonzero(sig >= thr)[0]; cand = cand[cand >= t0]; ci = 0
    while ci < len(cand):
        i = cand[ci]; e = i + delay
        if e >= n - 1: break
        j = i + 1; lim = min(i + 1440, n - 1 - delay)
        while j < lim and sig[j] >= ex_thr: j += 1
        x = j + delay
        if not (np.isfinite(Pv[e]) and np.isfinite(Sv[e]) and np.isfinite(Pv[x]) and np.isfinite(Sv[x])):
            ci = np.searchsorted(cand, j + 1); continue
        conv = (Sv[x] / Sv[e] - 1) - (Pv[x] / Pv[e] - 1)
        fp = cs[np.searchsorted(ft, (idx[x] + 1) * 60000, side="right")] - cs[np.searchsorted(ft, (idx[e] + 1) * 60000, side="right")]
        out.append((coin, int(idx[i]), int(x - e), conv, fp, float(z["sqv60"][i]), float(gap[i])))
        ci = np.searchsorted(cand, j + 1)
    return out

def cmd_trade():
    R = pd.read_parquet(f"{W}/pred.parquet"); R = R[R.pred.notna()]
    t = pd.to_datetime(R.minute.values * 60000, unit="ms", utc=True); res = {"imp": json.load(open(f"{W}/imp.json"))}
    acc = {}
    for nm, msk in (("all", np.ones(len(R), bool)), ("2025", t.year == 2025), ("2026", t.year == 2026)):
        r = R[msk & R.y.notna().values]; a = {"rows": len(r), "corr": round(float(np.corrcoef(r.pred, r.y.clip(-0.03, 0.03))[0, 1]), 3),
                                             "corr_gap_naive": round(float(np.corrcoef(r.gap, r.y.clip(-0.03, 0.03))[0, 1]), 3)}
        for q in (0.002, 0.003, 0.005, 0.01):
            h = r[r.pred >= q]; a[f"pred_ge_{q*100:g}pct"] = {"n": len(h), "pred_mean": round(float(h.pred.mean() * 100), 3) if len(h) else None,
                                                             "real_mean": round(float(h.y.mean() * 100), 3) if len(h) else None, "real_conv": round(float(h.conv.mean() * 100), 3) if len(h) else None,
                                                             "real_fund": round(float(h.fpaid.mean() * 100), 3) if len(h) else None}
        acc[nm] = a
    res["accuracy"] = acc; print(json.dumps(acc), flush=True)
    G = {c: (g.minute.values, g.pred.values) for c, g in R.groupby("coin")}
    coins = sorted(G)
    def run(mode, thr, ex_thr, delay):
        tr = []
        with cf.ProcessPoolExecutor(os.cpu_count()) as ex:
            for o in ex.map(sim, coins, [mode] * len(coins), [thr] * len(coins), [ex_thr] * len(coins), [delay] * len(coins), [G[c] for c in coins], chunksize=2): tr += o
        E = pd.DataFrame(tr, columns=["coin", "minute", "hold", "conv", "fund", "sqv60", "gap0"]); E["gross"] = E.conv + E.fund
        return E
    def summ(E):
        if not len(E): return {"n": 0}
        t = pd.to_datetime(E.minute.values * 60000, unit="ms", utc=True); yrs = (pd.Timestamp("2026-11-01", tz="UTC") - TEST_FROM).days / 365
        o = {"n": len(E), "per_day": round(len(E) / (yrs * 365), 1), "coins": int(E.coin.nunique()), "hold_median_min": float(E.hold.median()), "gross_mean_pct": round(E.gross.mean() * 100, 3),
             "conv_mean_pct": round(E.conv.mean() * 100, 3), "fund_mean_pct": round(E.fund.mean() * 100, 4), "gap0_median_pct": round(E.gap0.median() * 100, 3),
             "spot_usd_60m_median_k": round(E.sqv60.median() / 1e3, 0), "worst_gross_pct": round(E.gross.min() * 100, 2), "p5_gross_pct": round(E.gross.quantile(.05) * 100, 3)}
        for c in (0.0015, 0.003, 0.006):
            net = E.gross - c; o[f"cost{c*100:g}"] = {"mean_net_pct": round(net.mean() * 100, 3), "total_net_pct": round(net.sum() * 100, 1), "win": round(float((net > 0).mean()), 3),
                                                     "by_year_total": (net.groupby(t.year).sum() * 100).round(1).to_dict()}
        return o
    res["trade"] = {}
    for nm, mode, thr, ex_thr in (("model_0.3", "model", 0.003, 0.0005), ("model_0.5", "model", 0.005, 0.0005), ("model_1.0", "model", 0.01, 0.0005),
                                  ("gap_0.5", "gap", 0.005, 0.001), ("gap_1.0", "gap", 0.01, 0.001)):
        for delay in (1, 2, 5):
            E = run(mode, thr, ex_thr, delay); k = f"{nm}_delay{delay}"; res["trade"][k] = summ(E); print(k, json.dumps(res["trade"][k]), flush=True)
            if k == "model_0.5_delay1": E.to_csv(f"{W}/trades_model05_d1.csv", index=False)
    s = res["trade"]
    ok = lambda k: s[k].get("cost0.3", {}).get("total_net_pct", -1) > 0
    res["pass"] = bool(ok("model_0.5_delay1") and ok("model_0.5_delay5") and all(v > 0 for v in s["model_0.5_delay1"]["cost0.3"]["by_year_total"].values())
                       and s["model_0.5_delay1"]["cost0.3"]["total_net_pct"] > s["gap_0.5_delay1"].get("cost0.3", {}).get("total_net_pct", 0))
    json.dump(res, open(f"{W}/results_m1.json", "w"), indent=1); print("RESULT", json.dumps({"pass": res["pass"]}), flush=True)

if __name__ == "__main__":
    {"download": cmd_download, "features": cmd_features, "fit": cmd_fit, "trade": cmd_trade}[sys.argv[1]]()
