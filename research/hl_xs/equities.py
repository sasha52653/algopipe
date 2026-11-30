"""The same strategy on Hyperliquid's tokenized-equity markets (trade.xyz HIP-3 dex), Jan 2026 onwards.

  python3 equities.py rows   # equity panel rows with the same 64 portable features -> data/bhist/rows_xyz.npz (+ spec)
  python3 equities.py fit    # T: model C's crypto training data, applied to equities (zero-shot transfer)
                             # X: trained on the equity markets only (walk-forward)
  python3 equities.py eval   # IC, top-5 and neutral books at 7.5 and 15 bps/side with actual funding -> out/results_equities.json

Universe: xyz markets that pass the usual filter (>= $1M/day, >= 30 days, active), excluding commodities, FX, bonds and
3x ETFs; the hedge factor is XYZ100. Flow features (Binance taker flow) do not exist for equities and are left missing.
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, improve as I, sweep as W

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = f"{B.BH}/rows_xyz.npz"
EXCLUDE = {"SILVER", "BRENTOIL", "CL", "GOLD", "COPPER", "NATGAS", "PLATINUM", "PALLADIUM", "HO", "ALUMINIUM",
           "EUR", "JPY", "GBP", "TLT", "SOXL", "KORU"}
MIN_NAMES = 15


class EqPanel(S.Panel):
    def __init__(self, universe="equities"):
        close, high, low, vol, bpd = S.load_panel("4h")
        keep = [c for c in close.columns if c.startswith("xyz:") and (universe == "all" or c.split(":")[1] not in EXCLUDE)]
        self.factor = "xyz:XYZ100"
        self.bpd, self.group = bpd, "xyz"
        self.close, self.high, self.low, self.vol = close[keep], high[keep], low[keep], vol[keep]
        self.idx, self.assets = self.close.index, list(self.close.columns)
        self._derive()


def panel():
    P = N.extend(EqPanel())
    n = P.elig.sum(axis=1).values
    t0 = int(np.nonzero(n >= MIN_NAMES)[0][0])
    return P, t0


def cmd_rows():
    P, t0 = panel()
    nan = pd.DataFrame(np.nan, index=P.idx, columns=P.assets)
    F = B.portable_features(P, P.vol, nan, nan)
    r = B.stack_rows(P, F, P.idx[0], P.idx[-1] + pd.Timedelta(hours=4))
    ref = I.load(I.RH2)["names"][:64]
    assert list(r["names"]) == list(ref), "feature order differs from the crypto rows"
    I.save(ROWS, r)
    n = P.elig.sum(axis=1)
    spec = {"written_at": "2026-11-26, before any equity fit",
            "universe": f"trade.xyz markets passing the usual liquidity filter, excluding {sorted(EXCLUDE)}; factor XYZ100",
            "test_window": f"{P.idx[t0]} (first bar with >= {MIN_NAMES} eligible names) to {P.idx[-1]}",
            "eligible_names": {str(d.date()): int(n.loc[d]) for d in n.index[t0::6 * 30]},
            "models": {"T": "model C's training data (Binance + HL crypto, 64 portable features, 72h residual target), refit every 30 days, applied to equities unchanged",
                       "X": "same model trained on the equity rows only (expanding, refit every 30 days; starts once 5,000 training rows exist)",
                       "baselines": "no model: one-week residual reversal (-res_7d) and two-week residual momentum (+res_14d)"},
            "books": "top-5 and neutral (72h staggered hold), costs 7.5 and 15 bps/side (HIP-3 exchange fees are currently discounted; 15 bps allows for wider spreads), actual hourly funding",
            "reading": "about 10 months of data and 15-80 names: this can show that the strategy fails on equities, it cannot confirm an edge; a pass needs positive top-5 and neutral net at 15 bps and IC t >= 2"}
    json.dump(spec, open(f"{HERE}/out/equities_spec.json", "w"), indent=1)
    print("rows", r["X"].shape, "| test from", P.idx[t0], flush=True)


def cmd_fit():
    rx = I.load(ROWS)
    P, t0 = panel()
    a, z = P.idx[t0].as_unit("ns").value, P.idx[-1].as_unit("ns").value + 4 * I.HOUR
    blocks = L.blocks_from(a, z, 30)
    test = {k: v[rx["t"] >= a] for k, v in rx.items() if k != "names"}
    setup = dict(W.SETUP)
    rb, rh = I.load(I.RV2), I.load(I.RH2)
    train = {"X": np.concatenate([rb["X"][:, :64], rh["X"][:, :64]]), "t": np.concatenate([rb["t"], rh["t"]])}
    ytr = np.concatenate([rb["y18"], rh["y18"]]).astype(float)
    del rb, rh; gc.collect()
    t1 = time.time()
    pT = W.walk(W.BASE, setup, train, ytr, test, list(range(64)), blocks, [0, 1, 2])
    np.savez(f"{HERE}/out/eq_T.npz", t=test["t"], sym=test["sym"], pred=pT); print("T done", round(time.time() - t1), "s", flush=True)
    del train; gc.collect()
    t1 = time.time()
    pX = W.walk(W.BASE, setup, rx, rx["y"].astype(float), test, list(range(64)), blocks, [0, 1, 2])
    np.savez(f"{HERE}/out/eq_X.npz", t=test["t"], sym=test["sym"], pred=pX)
    print("X done", round(time.time() - t1), "s | X has predictions from", pd.Timestamp(int(test["t"][np.isfinite(pX)].min()), tz="UTC"), flush=True)


def book(P, Wt, a0, a1, Fd, cost):
    s = N.simulate(P, Wt, 18, a0, a1, Fd=Fd, cost_alt=cost)
    nf = s["gross"] - s["cost"] + s["fund"]; y = len(nf) / (6 * 365); eq = np.cumsum(nf)
    return dict(net=round(float(nf.sum() / y * 100), 1), sharpe=round(float(nf.mean() / nf.std() * np.sqrt(6 * 365)), 2),
                maxdd=round(float((np.maximum.accumulate(eq) - eq).max() * 100), 1), fund=round(float(s["fund"].sum() / y * 100), 1),
                cost=round(float(s["cost"].sum() / y * 100), 1), held_share=round(float((np.abs(s["W"][a0 + 18:a1]).sum(1) > 0).mean()), 2)), nf


def cmd_eval():
    P, t0 = panel()
    Fd, have = N.load_funding(P)
    nan = pd.DataFrame(np.nan, index=P.idx, columns=P.assets)
    F = B.portable_features(P, P.vol, nan, nan)
    _, resx2 = N.targets2(P, 18)
    T = len(P.idx)
    sig = {}
    for lab in ("T", "X"):
        z = np.load(f"{HERE}/out/eq_{lab}.npz", allow_pickle=False)
        sig[lab] = N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))
    sig["reversal_1w"] = N.bucket_demean(P, np.where(P.elig.values, -F["res_7d"].values, np.nan))
    sig["momentum_2w"] = N.bucket_demean(P, np.where(P.elig.values, F["res_14d"].values, np.nan))
    a0 = t0
    aX = int(np.nonzero(np.isfinite(sig["X"]).any(axis=1))[0][0])
    res = {"window": [str(P.idx[a0]), str(P.idx[-1])], "funding_coverage_names": len(have),
           "eligible_names_by_month": {str(k.date()): int(v) for k, v in P.elig.sum(axis=1).iloc[a0:].resample("MS").median().items()}}
    for win, start in (("full", a0), ("from_X_start", max(a0, aX))):
        bars = list(range(start, T - 18, 18))
        out = {}
        for lab, Sg in sig.items():
            from scipy.stats import rankdata
            ic = []
            for t in bars:
                ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
                ic.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 10 else np.nan)
            ic = np.array(ic)
            o = {"ic": round(float(np.nanmean(ic)), 4), "ic_t": round(float(np.nanmean(ic) / np.nanstd(ic) * np.sqrt(np.isfinite(ic).sum())), 2),
                 "n_ic_bars": int(np.isfinite(ic).sum())}
            for cost in (7.5e-4, 15e-4):
                for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
                    st, nf = book(P, Wt, start, T, Fd, cost)
                    o[f"{bn}_{cost * 1e4:g}bps"] = st
                    if cost == 7.5e-4 and bn == "top5":
                        o["top5_by_month"] = {str(k.date())[:7]: round(float(v * 100), 1) for k, v in pd.Series(nf, index=P.idx[start + 18:T]).resample("MS").sum().items()}
            out[lab] = o
            print(win, lab, json.dumps({k: v for k, v in o.items() if k != "top5_by_month"}), flush=True)
        res[win] = out
    # context: model C on HL crypto over the same window
    Pc = N.extend(S.Panel("native", "4h")); Fc, _ = N.load_funding(Pc)
    zc = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    Sc = N.bucket_demean(Pc, L.to_wide(Pc, zc["t"], zc["sym"], zc["pred"]))
    c0 = int(Pc.idx.get_indexer([P.idx[a0]])[0])
    res["crypto_model_C_same_window"] = {bn: book(Pc, Wt, c0, len(Pc.idx), Fc, 7.5e-4)[0]
                                         for bn, Wt in (("top5", N.book_top5(Pc, Sc)), ("neutral", N.book_bucketed(Pc, Sc)))}
    print("crypto C same window", res["crypto_model_C_same_window"], flush=True)
    json.dump(res, open(f"{HERE}/out/results_equities.json", "w"), indent=1)


if __name__ == "__main__":
    {"rows": cmd_rows, "fit": cmd_fit, "eval": cmd_eval}[sys.argv[1]]()
