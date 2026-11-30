"""6 + 7 combined: put a funding FORECAST into the model's ranking, in the model's own units.
  signal = model forecast of the 72h vol-scaled residual return  -  lambda * forecast 72h funding / (sigma * sqrt(18))
Funding forecast: (a) past 72h funding (persistence), (b) LightGBM forecast of the next 72h funding, trained only on earlier data.
  python3 fcombo.py spec | run -> out/carry/fc_spec.json, out/carry/results_fcombo.json
"""
import gc, json, sys
import numpy as np, pandas as pd, lightgbm as lgb
import study as S, neutral as N, bpanel as B, blong as L, improve as I

LGB = dict(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=200, verbose=-1, random_state=0)

def spec():
    json.dump({"written": "2026-11-27, before running",
               "signals": {"model": "current model", "adj_past": "model - lambda x past 72h funding / (sigma sqrt 18)", "adj_pred": "model - lambda x predicted next-72h funding / (sigma sqrt 18)",
                           "pred_only": "minus predicted next-72h funding / (sigma sqrt 18), no model"},
               "lambda": "1 is the principled value (same units) and the one judged; 0.5 and 2 reported as sensitivity",
               "funding_forecast": "Binance: LightGBM on funding, premium, return, volume features, test years 2021..2026 each trained on earlier years (4-day gap). HL: same without premium features, expanding, refit every 60 days from 2025-03",
               "windows": "Binance 2021-06..2024-08, Binance 2024-08..2026-11, HL 2025-03..2026-11 (all used before; exploratory)",
               "pass": "for a book: adj_pred (lambda 1) beats the model on net AND Sharpe in all three windows. 'Prediction helps' additionally needs adj_pred >= adj_past on net in all three."},
              open("out/carry/fc_spec.json", "w"), indent=1)

def binance_forecast():
    import fundpred as FP
    D, side = FP.build(); n = len(FP.IDX)
    y72 = np.full(len(D), np.nan); syms = D["sym"].values; ii = D["i"].values
    cs = {s: np.r_[0.0, np.cumsum(sd["F"])] for s, sd in side.items()}
    for k in range(len(D)):
        i = ii[k]
        if i + 18 < n: y72[k] = cs[syms[k]][i + 19] - cs[syms[k]][i + 1]
    D["y72"] = y72; D["pred72"] = np.nan; yr = D.index.year.values
    for Y in range(2021, 2027):
        tr = (D.index < pd.Timestamp(f"{Y}-01-01", tz="UTC") - pd.Timedelta(days=4)) & D.y72.notna(); te = yr == Y
        m = lgb.LGBMRegressor(**LGB).fit(D.loc[tr, FP.FEATS].values[::2], D.loc[tr, "y72"].clip(-0.09, 0.09).values[::2]); D.loc[te, "pred72"] = m.predict(D.loc[te, FP.FEATS].values)
    t = D[D.pred72.notna() & D.y72.notna()]
    acc = {"model_corr": round(float(np.corrcoef(t.pred72, t.y72)[0, 1]), 3), "past_corr": round(float(np.corrcoef(t.f3d * 3, t.y72)[0, 1]), 3),
           "model_r2": round(float(1 - ((t.y72 - t.pred72) ** 2).sum() / ((t.y72 - t.y72.mean()) ** 2).sum()), 3), "past_r2": round(float(1 - ((t.y72 - t.f3d * 3) ** 2).sum() / ((t.y72 - t.y72.mean()) ** 2).sum()), 3)}
    print("binance 72h funding forecast", acc, flush=True)
    wide = D[D.pred72.notna()].pivot_table(index=D[D.pred72.notna()].index, columns="sym", values="pred72")
    return wide, acc

def hl_forecast(P, Fd, t0):
    F = pd.DataFrame(Fd, index=P.idx, columns=P.assets); lr = np.log(P.close).diff(); dv = P.dv
    r = lambda x, k: x.rolling(k, min_periods=max(2, k // 2))
    X = {"f1": F, "f24": F.rolling(6, min_periods=6).sum(), "f3d": r(F, 18).sum() / 3, "f7d": r(F, 42).sum() / 7, "r1d": lr.rolling(6).sum(), "r3d": lr.rolling(18).sum(), "r7d": lr.rolling(42).sum(),
         "vol7": lr.rolling(42, min_periods=20).std(), "ldv": np.log(r(dv, 6).sum() + 1), "dvr": np.log((r(dv, 6).sum() + 1) / (r(dv, 42).sum() / 7 + 1))}
    y = F.rolling(18, min_periods=18).sum().shift(-18)
    A = np.stack([v.values for v in X.values()], axis=-1); T, K = A.shape[0], A.shape[1]
    ok = F.notna().values & np.isfinite(A[..., 1]); pred = np.full((T, K), np.nan); yv = y.values
    for a in range(t0, T, 360):
        tr = np.zeros((T, K), bool); tr[:max(a - 24, 0)] = True; tr &= ok & np.isfinite(yv)
        if tr.sum() < 5000: continue
        m = lgb.LGBMRegressor(**LGB).fit(A[tr], np.clip(yv[tr], -0.09, 0.09)); te = np.zeros((T, K), bool); te[a:a + 360] = True; te &= ok
        pred[te] = m.predict(A[te])
    m_ = np.isfinite(pred) & np.isfinite(yv); past = (X["f3d"] * 3).values
    acc = {"model_corr": round(float(np.corrcoef(pred[m_], yv[m_])[0, 1]), 3), "past_corr": round(float(np.corrcoef(past[m_], yv[m_])[0, 1]), 3)}
    print("hl 72h funding forecast", acc, flush=True)
    return pred, acc

def window(P, Fd, a0, a1, model, pred72):
    F = pd.DataFrame(Fd, index=P.idx, columns=P.assets); past72 = F.rolling(18, min_periods=9).sum().values
    pred72 = np.where(np.isfinite(pred72), pred72, past72); scale = (P.sigma * np.sqrt(18)).values
    sig = {"model": model}
    for lam in (0.5, 1, 2):
        sig[f"adj_past_l{lam}"] = model - lam * past72 / scale; sig[f"adj_pred_l{lam}"] = model - lam * pred72 / scale
    sig["pred_only"] = -pred72 / scale
    print("  model score sd", round(float(np.nanstd(model[a0:a1])), 3), "| funding term sd", round(float(np.nanstd((pred72 / scale)[a0:a1])), 3), flush=True)
    out, ref = {}, {}
    for name, raw in sig.items():
        Sg = N.bucket_demean(P, raw); r = {}
        for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
            st, nf = L.book_stats(P, Wt, a0, a1, Fd); d = N.day(nf, 6)
            r[bn] = {"net": round(st["net"], 1), "gross": round(st["gross"], 1), "fund": round(st["fund"], 1), "sharpe": round(st["sharpe"], 2), "maxdd": round(st["maxdd"], 1)}
            if name == "model": ref[bn] = d
            else:
                dd = d - ref[bn]; r[bn]["t_vs_model"] = round(float(dd.mean() / dd.std() * np.sqrt(len(dd))), 2)
        out[name] = r; print(name, json.dumps(r), flush=True)
    return out

def run():
    res = {}; wide, res["binance_forecast_accuracy"] = binance_forecast(); gc.collect()
    W = B.load_binance()
    def bwin(P, a0, a1, z):
        pw = wide.reindex(index=P.idx, columns=P.assets).values
        return window(P, B.binance_funding(P), a0, a1, L.to_wide(P, z["t"], z["sym"], z["pred"]), pw)
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    print("== binance 2021-24"); res["binance_2021_2024"] = bwin(P, int(P.idx.get_indexer([I.DEV_FROM])[0]), int(P.idx.get_indexer([I.DEV_TO])[0]), np.load("out/imp_E0_baseline.npz"))
    del P; gc.collect()
    z = np.load("out/predL_bcont.npz"); end = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    print("== binance 2024-26"); res["binance_2024_2026"] = bwin(P, int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx), z)
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load("out/predL_C_pooled.npz"); ph, res["hl_forecast_accuracy"] = hl_forecast(P, Fd, t0)
    print("== hl"); res["hyperliquid_2025_2026"] = window(P, Fd, t0, len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]), ph)
    ws = [res[k] for k in ("binance_2021_2024", "binance_2024_2026", "hyperliquid_2025_2026")]; dec = {}
    for bn in ("top5", "neutral"):
        for v in ("adj_pred_l1", "adj_past_l1"):
            dec[f"{v}_{bn}_beats_model"] = bool(all(w[v][bn]["net"] > w["model"][bn]["net"] and w[v][bn]["sharpe"] > w["model"][bn]["sharpe"] for w in ws))
        dec[f"prediction_helps_{bn}"] = bool(all(w["adj_pred_l1"][bn]["net"] >= w["adj_past_l1"][bn]["net"] for w in ws))
    res["decisions"] = dec; json.dump(res, open("out/carry/results_fcombo.json", "w"), indent=1); print("DECISIONS", dec, flush=True)

if __name__ == "__main__":
    {"spec": spec, "run": run}[sys.argv[1]]()
