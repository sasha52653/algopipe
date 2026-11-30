"""Validation of the surviving pieces (spec: out/valid_spec.json).
  python3 valid.py series   -> out/valid/series.pkl, out/results_valid_decomp.json, out/results_maker_top5.json, out/valid/worst.json
  python3 valid.py final    -> out/results_valid_portfolio.json, out/results_valid_luck.json
"""
import gc, json, math, os, pickle, sys
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
import study as S, neutral as N, bpanel as B, blong as L, strat4 as T, maker as M, dd2

os.makedirs("out/valid", exist_ok=True)
MP = {k: v["symbol"] for k, v in json.load(open("data/bnc/map.json")).items() if v}


def wide(P, name):
    z = np.load(f"out/{name}.npz", allow_pickle=False); return L.to_wide(P, z["t"], z["sym"], z["pred"])


def daily(P, nf, start):
    s = pd.Series(nf, index=P.idx[start:start + len(nf)]); return s.groupby(s.index.floor("1D")).sum()


def comp(P, Wt, H, a0, a1, Fd):
    o, nf, st = T.run(P, Wt, H, a0, a1, Fd); return o, daily(P, nf, st)


def maker_grid(P, tau, a0, a1, Fd, sel=None):
    out = {"taker": M.msim(P, tau, a0, a1, L.H, Fd, mode="taker")[0]}
    combos = [(c, m) for c in (0.1, 0.25, 0.5) for m in (1, 2, 3)] if sel is None else [sel]
    for c, m in combos:
        out[f"c{c}_m{m}"] = M.msim(P, tau, a0, a1, L.H, Fd, c=c, fb_m=m)[0]
        print("   maker", c, m, out[f"c{c}_m{m}"]["net"], out[f"c{c}_m{m}"]["sharpe"], flush=True)
    if sel is not None:
        out[f"c{sel[0]}_m{sel[1]}_eps20"] = M.msim(P, tau, a0, a1, L.H, Fd, c=sel[0], fb_m=sel[1], eps=2e-3)[0]
    return out


def cmd_series():
    ser, decomp, mk, listq = {}, {}, {}, {}; sel = None
    pred = {"binance_2021_2024": ("imp_E0_baseline", "imp_E2c_net_target"), "binance_2024_2026": ("predL_bcont", "extra_e2c_binance_main"),
            "hyperliquid_2025_2026": ("predL_C_pooled", "extra_e2c_hl_main")}
    for name, P, Fd, a0, a1, model, first_ts in T.windows():
        print("==", name, flush=True); s = {}; o = {}
        Sg = N.bucket_demean(P, model); top5 = N.book_top5(P, Sg)
        o["top5"], s["top5"] = comp(P, top5, L.H, a0, a1, Fd)
        Wm, _ = dd2.stopped_book(P, Sg, a0, a1, k=2.5, sides=("short",)); o["top5_stop"], s["top5_stop"] = comp(P, Wm, 1, a0, a1, Fd)
        o["neutral_e2c"], s["neutral_e2c"] = comp(P, N.book_bucketed(P, N.bucket_demean(P, wide(P, pred[name][1]))), L.H, a0, a1, Fd)
        dvm = 1e6 if name.startswith("hyper") else 5e6
        Wl, _, _ = T.listing_book(P, first_ts, 1, 30, "btc", 0.40, dvm); o["listing"], s["listing"] = comp(P, Wl, 1, a0, a1, Fd)
        # listing short by quarter: new listings that entered the basket, average basket size, P&L
        n = (Wl < 0).sum(axis=1); idx = P.idx
        newin = ((Wl < 0) & ~np.vstack([np.zeros((1, Wl.shape[1]), bool), (Wl < 0)[:-1]])).sum(axis=1)
        q = pd.DataFrame({"new": newin, "n": n}, index=idx).iloc[a0:a1]; qq = q.index.to_period("Q").astype(str)
        listq[name] = {"names_entering": q.groupby(qq)["new"].sum().to_dict(), "avg_basket": q.groupby(qq)["n"].mean().round(2).to_dict(),
                       "net_pct": (s["listing"].groupby(s["listing"].index.to_period("Q").astype(str)).sum() * 100).round(1).to_dict()}
        # test 6: maker execution of the top-5 book
        tau = N.overlap(top5, L.H)
        if name == "binance_2021_2024":
            g = maker_grid(P, tau, a0, a1, Fd); sel_k = max([k for k in g if k != "taker"], key=lambda k: g[k]["sharpe"])
            sel = (float(sel_k.split("_")[0][1:]), int(sel_k.split("_")[1][1:])); mk[name] = {"grid": g, "selected": sel_k}
            print("  maker selected", sel_k, flush=True)
        else:
            mk[name] = maker_grid(P, tau, a0, a1, Fd, sel=sel)
        if name == "binance_2024_2026":
            # test 1: HL vs Binance on the same dates
            PH = N.extend(S.Panel("native", "4h")); th0 = np.nonzero(PH.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * PH.bpd
            b0 = int(P.idx.get_indexer([PH.idx[th0]])[0])
            o["decomp_b_binance_same_dates"], _ = comp(P, top5, L.H, b0, a1, Fd)
            listed = pd.DataFrame(False, index=P.idx, columns=P.assets)
            hlc = PH.close.reindex(P.idx).notna()
            for h, bsym in MP.items():
                if h in hlc.columns and bsym in listed.columns: listed[bsym] = listed[bsym] | hlc[h]
            Sg_c = N.bucket_demean(P, np.where(listed.values, model, np.nan))
            o["decomp_c_binance_hl_coins_only"], _ = comp(P, N.book_top5(P, Sg_c), L.H, b0, a1, Fd)
            th5 = pd.DataFrame(N.book_top5(PH, N.bucket_demean(PH, wide(PH, "predL_C_pooled"))), index=PH.idx, columns=PH.assets)
            Wd = pd.DataFrame(0.0, index=P.idx, columns=P.assets); cover = []
            for h in PH.assets:
                bsym = MP.get(h)
                if bsym in Wd.columns: Wd[bsym] += th5[h].reindex(P.idx).fillna(0.0).values
            held = np.abs(th5.values).sum(); mapped = sum(np.abs(th5[h].values).sum() for h in PH.assets if MP.get(h) in Wd.columns)
            o["decomp_d_hl_picks_on_binance"], _ = comp(P, Wd.values, L.H, b0, a1, Fd); o["decomp_d_hl_picks_on_binance"]["share_of_hl_picks_mapped"] = round(mapped / held, 3)
            del PH; gc.collect()
        if name.startswith("hyper"):
            o["decomp_a_hl"] = o["top5"]
            # BTC+ETH carry: short HL perp, long Binance spot, 0.5 each, held throughout; one round of entry costs
            parts = []
            for c, bsym in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT")):
                sp = pd.read_csv(f"data/bhist/spot/{bsym}.csv", index_col=0); sp.index = pd.to_datetime(sp.index, utc=True, format="ISO8601")
                sc = sp["s_c"][~sp.index.duplicated()].reindex(P.idx)
                j = P.assets.index(c); f = pd.Series(np.nan_to_num(Fd[:, j]), index=P.idx)
                parts.append(0.5 * (f + sc.pct_change(fill_method=None).fillna(0) - P.close[c].pct_change(fill_method=None).fillna(0)))
            cr = (parts[0] + parts[1]).iloc[a0 + 1:a1].copy(); cr.iloc[0] -= (4.5 + 10) / 1e4          # entry: perp taker + spot taker on 1.0 notional
            s["carry_btc_eth"] = cr.groupby(cr.index.floor("1D")).sum()
            o["carry_btc_eth"] = {"net": round(cr.sum() / (len(cr) / 2190) * 100, 1)}
            # test 4 inputs: worst days and the max-drawdown episode of the HL top-5 book, with positions
            d = s["top5"]; eq = d.cumsum(); trough = (eq.cummax() - eq).idxmax(); peak = eq[:trough].idxmax()
            worst = d.nsmallest(5).index
            days = sorted(set(worst) | set(pd.date_range(peak, trough, freq="1D")))
            Wpos = pd.DataFrame(tau, index=P.idx, columns=P.assets)
            keep = Wpos.index.floor("1D").isin(days)
            sub = Wpos[keep]; sub = sub.loc[:, (sub.abs() > 0).any()]
            json.dump({"peak": str(peak.date()), "trough": str(trough.date()), "worst_days": [str(x.date()) for x in worst], "days": [str(x.date()) for x in days],
                       "positions": {str(t): {c: float(v) for c, v in r.items() if abs(v) > 0} for t, r in sub.iterrows()},
                       "close_4h": {c: {str(t): float(v) for t, v in P.close[c][keep].items()} for c in sub.columns},
                       "path_4h": {str(t): float(v) for t, v in pd.Series(np.cumsum(T.run(P, top5, L.H, a0, a1, Fd)[1]), index=P.idx[a0 + L.H:a1]).items()}},
                      open("out/valid/worst.json", "w"))
        for k, v in o.items(): print(" ", k, json.dumps({a: b for a, b in v.items() if a in ("net", "sharpe", "maxdd", "fund", "cost", "share_of_hl_picks_mapped")}), flush=True)
        ser[name] = s; decomp[name] = o
    pickle.dump(ser, open("out/valid/series.pkl", "wb"))
    w2, hl = mk["binance_2024_2026"], mk["hyperliquid_2025_2026"]; k = mk["binance_2021_2024"]["selected"]
    mk["pass"] = bool(all(w[k]["net"] > w["taker"]["net"] and w[k]["sharpe"] > w["taker"]["sharpe"] and w[k + "_eps20"]["net"] > w["taker"]["net"] for w in (w2, hl)))
    json.dump(mk, open("out/results_maker_top5.json", "w"), indent=1)
    json.dump({"windows": decomp, "listing_by_quarter": listq}, open("out/results_valid_decomp.json", "w"), indent=1)
    print("MAKER PASS", mk["pass"], flush=True)


def dsr(r, n_trials):
    """Deflated Sharpe ratio on daily returns r, null Sharpe variance 1/T (Bailey & Lopez de Prado 2014)."""
    r = np.asarray(r); T_ = len(r); sr = r.mean() / r.std(ddof=1); g3 = skew(r); g4 = kurtosis(r, fisher=False)
    emc = 0.5772156649; v = 1.0 / T_
    sr0 = math.sqrt(v) * ((1 - emc) * norm.ppf(1 - 1.0 / n_trials) + emc * norm.ppf(1 - 1.0 / (n_trials * math.e))) if n_trials > 1 else 0.0
    z = (sr - sr0) * math.sqrt(T_ - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf(z)), float(sr * math.sqrt(365)), float(sr0 * math.sqrt(365))


def stats(d):
    eq = d.cumsum(); return {"net_pct_yr": round(d.mean() * 365 * 100, 1), "sharpe": round(float(d.mean() / d.std() * math.sqrt(365)), 2),
                             "maxdd_pct": round(float((eq.cummax() - eq).max() * 100), 1), "worst_day_pct": round(float(d.min() * 100), 1)}


def cmd_final():
    ser = pickle.load(open("out/valid/series.pkl", "rb")); out = {}
    for name in ("binance_2024_2026", "hyperliquid_2025_2026"):
        comps = ["top5_stop", "neutral_e2c", "listing"] + (["carry_btc_eth"] if name.startswith("hyper") else [])
        D = pd.DataFrame({c: ser[name][c] for c in comps}).dropna()
        r = {"days": len(D), "from": str(D.index[0].date()), "to": str(D.index[-1].date()), "components": {c: stats(D[c]) for c in comps},
             "correlation": D.corr().round(2).to_dict()}
        vol = D.std(); w_er = (1 / vol) / (1 / vol).sum()
        fixed = pd.Series({"top5_stop": 0.40, "neutral_e2c": 0.30, "listing": 0.15, "carry_btc_eth": 0.15})[comps]; fixed = fixed / fixed.sum()
        for lab, w in (("equal_risk", w_er), ("fixed_40_30_15_15", fixed)):
            p = (D * w).sum(axis=1); vt = 0.20 / (p.std() * math.sqrt(365))            # also scaled to 20% annual vol
            r[lab] = {"weights": w.round(3).to_dict(), **stats(p), "at_20pct_vol": stats(p * vt), "scale_for_20pct_vol": round(vt, 2)}
        r["top5_stop_alone_at_20pct_vol"] = stats(D["top5_stop"] * (0.20 / (D["top5_stop"].std() * math.sqrt(365))))
        out[name] = r; print(name, json.dumps({k: r[k] for k in ("equal_risk", "fixed_40_30_15_15")}), flush=True)
    json.dump(out, open("out/results_valid_portfolio.json", "w"), indent=1)
    luck = {}
    for name in ("binance_2024_2026", "hyperliquid_2025_2026"):
        for c in ("top5", "top5_stop", "neutral_e2c", "listing") + (("carry_btc_eth",) if name.startswith("hyper") else ()):
            d = ser[name][c].dropna(); row = {}
            for nt in (10, 100, 450):
                p, sr, sr0 = dsr(d.values, nt); row[f"N{nt}"] = {"prob_true_sharpe_above_0": round(p, 3), "null_max_sharpe_ann": round(sr0, 2)}
            row["sharpe_ann"] = round(sr, 2); row["days"] = len(d); luck[f"{name}:{c}"] = row; print(name, c, json.dumps(row), flush=True)
    json.dump(luck, open("out/results_valid_luck.json", "w"), indent=1)


if __name__ == "__main__":
    {"series": cmd_series, "final": cmd_final}[sys.argv[1]]()
