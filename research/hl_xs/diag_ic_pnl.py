"""Why can IC rise while the top-5 book earns less?  Development window, no new fits.

For each development model: overall rank IC, the residual-return spread of the actual top-5 / bottom-5 picks,
IC inside the tails only, mean residual return by score quintile, where the picks sit in the volatility buckets,
and how often the top-5 set changes.          -> out/diag_ic_pnl.json
"""
import gc, json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
import neutral as N, bpanel as B, blong as L, improve as I

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["E0_baseline", "E2c_net_target", "E4a_bigger", "E4b_ranking", "E2b_positioning"]


def main():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    del W; gc.collect()
    _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    bars = list(range(a0, a1 - 18, 18))
    bk = P.bucket.values
    out = {}
    prev_sets = {}
    for name in MODELS:
        z = np.load(f"{HERE}/out/imp_{name}.npz", allow_pickle=False)
        Sg = N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))
        ic, spread, tail_ic, qmeans, pick_bk, churn = [], [], [], [], [], []
        last = None
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            if ok.sum() < 15:
                continue
            s, y, b = Sg[t, ok], resx2[t, ok], bk[t, ok]
            ic.append(np.corrcoef(rankdata(s), rankdata(y))[0, 1])
            o = np.argsort(s)
            spread.append((y[o[-5:]].mean() - y[o[:5]].mean()) * 1e4)
            n = len(s); k = max(5, n // 5)
            tails = np.concatenate([o[:k], o[-k:]])
            tail_ic.append(np.corrcoef(rankdata(s[tails]), rankdata(y[tails]))[0, 1])
            q = np.minimum((rankdata(s) - 1) / n * 5, 4.999).astype(int)
            qmeans.append([y[q == j].mean() * 1e4 for j in range(5)])
            pick_bk.append(np.concatenate([b[o[-5:]], b[o[:5]]]))
            ids = np.nonzero(ok)[0]
            cur = set(ids[o[-5:]]) | {-1 - i for i in ids[o[:5]]}
            if last is not None:
                churn.append(1 - len(cur & last) / 10)
            last = cur
        ic, spread, tail_ic, qmeans = map(np.array, (ic, spread, tail_ic, qmeans))
        pb = np.concatenate(pick_bk)
        out[name] = dict(
            ic=round(float(ic.mean()), 4),
            top5_minus_bottom5_resid_bps_per_72h=round(float(spread.mean()), 1),
            spread_t=round(float(spread.mean() / spread.std() * np.sqrt(len(spread))), 2),
            tail_only_ic=round(float(np.nanmean(tail_ic)), 4),
            quintile_mean_resid_bps=[round(float(v), 1) for v in qmeans.mean(axis=0)],
            q5_minus_q1_bps=round(float((qmeans[:, 4] - qmeans[:, 0]).mean()), 1),
            picks_share_by_vol_bucket=[round(float((pb == j).mean()), 3) for j in range(N.NB)],
            top5_set_change_per_72h=round(float(np.mean(churn)), 3),
        )
        # the top-5 book is dollar-neutral but not beta-neutral: split its gross P&L into factor-explained and the rest
        sim = N.simulate(P, N.book_top5(P, Sg), 18, a0, a1)
        st = N.stats(sim, 6)
        out[name]["top5_book"] = {k: round(float(st[k]), 3) for k in ("gross_ann", "cost_ann", "alpha_ann", "alpha_t", "beta_btc", "beta_alt",
                                                                      "r2_factors", "exante_bf_abs", "exante_ba_abs", "turn_day")}
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(f"{HERE}/out/diag_ic_pnl.json", "w"), indent=1)


if __name__ == "__main__":
    main()
