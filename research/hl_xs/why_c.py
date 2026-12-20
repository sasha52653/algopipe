"""Why model C makes money in its Hyperliquid backtest (the pooled model's walk-forward predictions, the top-5 book held 72h,
as in dd_attrib.py). Descriptive, no pass rule:
  legs           the book's P&L by leg (price, funding) and its costs, over the whole window and by half-year
  per_trade      gross earned per unit of weight traded, against the cost per side
  quintiles      the residual 72h return (the model's label) by prediction quintile, so where the ranking is right
  concentration  how much of the result the best days and the best coins carry
  picks          what the coins held look like: their percentile in the universe (50 = median) on volatility, beta to BTC,
                 dollar volume, 14-day return, 7-day funding and age, longs and shorts apart
-> out/why_c.json"""
import json, os
import numpy as np, pandas as pd
import study as S, neutral as N, blong as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx); b = P.bpd
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * b
    Fd, _ = N.load_funding(P); z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    s = N.simulate(P, N.book_top5(P, N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))), 18, t0, T, Fd=Fd)
    W = s["W"]; ret = np.nan_to_num(P.ret.values); fd = np.nan_to_num(Fd); a = t0 + 18
    pl = np.zeros_like(W); fu = np.zeros_like(W); pl[1:] = W[:-1] * ret[1:]; fu[1:] = -W[:-1] * fd[1:]
    lg = np.zeros_like(W, bool); sh = np.zeros_like(W, bool); lg[1:] = W[:-1] > 0; sh[1:] = W[:-1] < 0
    cost = np.zeros(T); cost[a:] = s["cost"]; idx = P.idx; res = {"window": [str(idx[a]), str(idx[-1])], "cost_per_side_bps": round(S.COST_ALT * 1e4, 2)}

    def legs(m):
        days = m.sum() / b; yr = lambda x: round(float(x) / days * 365 * 100, 1)
        e = {"days": round(float(days), 1), "long_price": yr((pl * lg)[m].sum()), "short_price": yr((pl * sh)[m].sum()), "long_funding": yr((fu * lg)[m].sum()),
             "short_funding": yr((fu * sh)[m].sum()), "costs": yr(-cost[m].sum())}
        e["net"] = round(sum(e[k] for k in ("long_price", "short_price", "long_funding", "short_funding", "costs")), 1)
        e["alt_index_pct"] = round(float(np.prod(1 + P.altret.values[m]) - 1) * 100, 1); e["btc_pct"] = round(float(np.prod(1 + P.fret.values[m]) - 1) * 100, 1)
        return e
    allm = np.zeros(T, bool); allm[a:] = True; res["legs"] = {"all": legs(allm)}
    half = pd.Series(idx.year.astype(str) + np.where(idx.month <= 6, " H1", " H2"), index=idx).to_numpy()
    for h in sorted(set(half[a:])):
        m = allm & (half == h)
        if m.sum() >= 30 * b:
            res["legs"][h] = legs(m)
    turn = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(1)[a:].sum()
    gross = pl[a:].sum(); res["per_trade"] = {"turnover_per_day": round(float(turn / ((T - a) / b)), 3), "gross_bps_per_unit_traded": round(float(gross / turn) * 1e4, 1),
                                             "gross_and_funding_bps_per_unit_traded": round(float((gross + fu[a:].sum()) / turn) * 1e4, 1)}
    d = pd.DataFrame({"t": z["t"], "sym": z["sym"], "pred": z["pred"], "y": z["resx"]}); d = d[np.isfinite(d.y) & np.isfinite(d.pred)]
    d["q"] = np.ceil(d.groupby("t")["pred"].rank(pct=True) * 5).clip(1, 5).astype(int)
    qm = d.groupby(["t", "q"])["y"].mean().unstack().mean() * 1e4
    res["quintiles"] = {"residual_72h_bps_by_prediction_quintile_low_to_high": [round(float(x), 1) for x in qm.values],
                        "ic": round(float(d.groupby("t").apply(lambda g: g["pred"].corr(g["y"], method="spearman")).mean()), 4)}
    net_bar = (pl + fu).sum(1) - cost; dn = pd.Series(net_bar[a:], index=idx[a:]).groupby((idx[a:] - pd.Timedelta(1, "ns")).floor("D")).sum()
    top = dn.sort_values(ascending=False)
    coin = pd.Series((pl + fu)[a:].sum(0) * 100, index=P.assets); cl = pd.Series(((pl + fu) * lg)[a:].sum(0) * 100, index=P.assets); cs = pd.Series(((pl + fu) * sh)[a:].sum(0) * 100, index=P.assets)
    res["concentration"] = {"days": int(len(dn)), "total_net_pct": round(float(dn.sum()) * 100, 1), "best_10_days_pct": round(float(top.head(10).sum()) * 100, 1),
                            "worst_10_days_pct": round(float(top.tail(10).sum()) * 100, 1), "share_of_days_positive": round(float((dn > 0).mean()), 3),
                            "coins_traded": int((np.abs(W[a:]).sum(0) > 0).sum()), "best_10_coins_pct": round(float(coin.sort_values().tail(10).sum()), 1),
                            "worst_10_coins_pct": round(float(coin.sort_values().head(10).sum()), 1),
                            "best_longs": {k: round(v, 1) for k, v in cl.sort_values().tail(5).iloc[::-1].items()},
                            "best_shorts": {k: round(v, 1) for k, v in cs.sort_values().tail(5).iloc[::-1].items()},
                            "worst_shorts": {k: round(v, 1) for k, v in cs.sort_values().head(5).items()}}
    close = P.close; first = close.notna().cumsum().gt(0); age = first.cumsum()
    ch = {"volatility": P.sigma, "beta_to_btc": P.beta, "dollar_volume": P.adv, "return_14d": close.pct_change(14 * b, fill_method=None),
          "funding_7d": pd.DataFrame(Fd, index=idx, columns=P.assets).rolling(7 * b, min_periods=b).mean(), "age": age}
    el = P.elig.values; rows = np.arange(a, T, b); out = {}
    for k, X in ch.items():
        R = X.where(P.elig).rank(axis=1, pct=True).values
        acc = {"long": [], "short": []}
        for t in rows:
            for side, m in (("long", W[t] > 0), ("short", W[t] < 0)):
                ok = m & el[t] & np.isfinite(R[t])
                if ok.any():
                    acc[side].append(float(np.average(R[t, ok], weights=np.abs(W[t, ok]))))
        out[k] = {side: round(float(np.mean(v)) * 100, 1) for side, v in acc.items() if v}
    res["picks_percentile"] = out
    json.dump(res, open(f"{HERE}/out/why_c.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
