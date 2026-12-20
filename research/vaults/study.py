"""Stage 1 of the vault study (research/vaults/protocol.json): does a vault's past success predict its future?
  study.py CFG OUT   (OUT holds pull.py's details.jsonl) -> OUT/stage1.json"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "trend"))
import majors as TM

MIN_AV, MIN_DAYS, SHARE, TOPN = 5e4, 90, 0.10, 10
FIRST, LAST = "2023-12-31", "2026-09-30"
log = TM.log


def histories(path):
    """Per vault: a month-end index of its return (PnL change over the account value before it), compounded, and its month-end account value."""
    V = {}
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line); at = d.get("allTime") or {}
        av, pl = at.get("accountValueHistory") or [], at.get("pnlHistory") or []
        if len(av) < 3 or len(pl) != len(av):
            continue
        t = pd.to_datetime([x[0] for x in av], unit="ms"); a = np.array([float(x[1]) for x in av]); p = np.array([float(x[1]) for x in pl])
        o = np.argsort(t.values); t, a, p = t[o], a[o], p[o]
        r = np.zeros(len(a)); prev = a[:-1]; ok = prev >= 1000
        r[1:] = np.where(ok, (p[1:] - p[:-1]) / np.where(ok, prev, 1.0), 0.0); r = np.clip(r, -1.0, 5.0)
        idx = pd.Series(np.cumprod(1 + r), index=t); av_s = pd.Series(a, index=t)
        V[d["vaultAddress"]] = {"name": d.get("name"), "idx": idx, "av": av_s, "first": t[0], "last": t[-1], "closed": bool(d.get("isClosed")),
                                "tvl_now": float(d.get("tvl_now") or 0.0), "pnl_life": float(p[-1]), "points": len(a),
                                "rets": pd.Series(r[1:], index=t[1:])}
    return V


def nwt(x, lag):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 5:
        return None
    xm = x - x.mean(); v = xm @ xm / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xm[k:] @ xm[:-k]) / n
    return round(float(x.mean() / np.sqrt(v / n)), 2) if v > 0 else None


def run(cfg_path, out):
    t0 = time.time(); V = histories(os.path.join(out, "details.jsonl")); log(f"{len(V)} vaults with a usable history ({time.time() - t0:.0f}s)")
    me = pd.date_range("2023-06-30", "2026-12-31", freq="ME")
    I = pd.DataFrame({a: v["idx"].reindex(v["idx"].index.union(me)).ffill().reindex(me) for a, v in V.items()})
    AV = pd.DataFrame({a: v["av"].reindex(v["av"].index.union(me)).ffill().reindex(me) for a, v in V.items()})
    first = pd.Series({a: v["first"] for a, v in V.items()}); last = pd.Series({a: v["last"] for a, v in V.items()})
    closed = pd.Series({a: v["closed"] for a, v in V.items()})
    mret = I.pct_change(fill_method=None); dep = mret.where(mret <= 0, (1 - SHARE) * mret)        # a depositor keeps 90% of a positive month
    res = {"protocol": "research/vaults/protocol.json", "vaults_with_history": len(V), "months": []}; ics, spread, top10, rows = [], [], [], []
    for m in me[(me >= FIRST) & (me <= LAST)]:
        k = me.get_loc(m)
        if k < 3 or k + 3 >= len(me):
            continue
        alive = (first <= m - pd.Timedelta(days=MIN_DAYS)) & ((~closed) | (last > m))
        el = [a for a in V if alive[a] and AV.at[m, a] >= MIN_AV and np.isfinite(I.at[m, a]) and np.isfinite(I.iat[k - 3, I.columns.get_loc(a)])]
        if len(el) < 10:
            continue
        trail = I.loc[m, el] / I.iloc[k - 3][el] - 1.0
        nxt = (1 + dep.iloc[k + 1:k + 4][el].fillna(0.0)).prod() - 1.0                        # after a close, the index stays: 0 return
        nx1 = dep.iloc[k + 1][el].fillna(0.0)
        sh = pd.Series({a: (lambda x: x.mean() / x.std() if len(x) >= 4 and x.std() > 0 else np.nan)(V[a]["rets"][(V[a]["rets"].index > m - pd.DateOffset(months=3)) & (V[a]["rets"].index <= m)]) for a in el})
        ic = trail.rank().corr(nxt.rank()); ics.append(ic)
        q = max(3, int(round(0.1 * len(el)))); top = trail.sort_values(ascending=False).index[:q]
        spread.append(float(nxt[top].mean() - nxt.drop(top).mean()))
        t10 = trail.sort_values(ascending=False).index[:TOPN]; top10.append(float(nx1[t10].mean()))
        shc = sh.dropna(); ic_s = shc.rank().corr(nxt[shc.index].rank()) if len(shc) >= 10 else np.nan
        qs = max(3, int(round(0.1 * len(shc)))) if len(shc) >= 10 else 0
        sp_s = float(nxt[shc.sort_values(ascending=False).index[:qs]].mean() - nxt.drop(shc.sort_values(ascending=False).index[:qs]).mean()) if qs else np.nan
        rows.append({"month": str(m.date()), "eligible": len(el), "ic": round(float(ic), 3), "top_decile_next3m_pct": round(float(nxt[top].mean()) * 100, 1),
                     "rest_next3m_pct": round(float(nxt.drop(top).mean()) * 100, 1), "top10_next1m_pct": round(top10[-1] * 100, 1),
                     "ic_sharpe": round(float(ic_s), 3) if np.isfinite(ic_s) else None, "spread_sharpe_pct": round(sp_s * 100, 1) if np.isfinite(sp_s) else None})
    res["months"] = rows; R = pd.DataFrame(rows)
    t10 = pd.Series(top10); c = (1 + t10).cumprod()
    res["summary"] = {"month_ends": len(rows), "eligible_median": int(R.eligible.median()) if len(R) else 0,
                      "ic_mean": round(float(np.mean(ics)), 3), "ic_t_nw3": nwt(ics, 3),
                      "top_decile_minus_rest_next3m_pct": round(float(np.mean(spread)) * 100, 1), "spread_t_nw3": nwt(spread, 3),
                      "top_decile_next3m_pct": round(float(R.top_decile_next3m_pct.mean()), 1), "rest_next3m_pct": round(float(R.rest_next3m_pct.mean()), 1),
                      "TOP10_pct_yr": round(float(t10.mean()) * 1200, 1), "TOP10_t": round(float(t10.mean() / t10.std() * np.sqrt(len(t10))), 2) if t10.std() > 0 else None,
                      "TOP10_maxdd_pct": round(float((1 - c / c.cummax()).max()) * 100, 1), "TOP10_months_positive": f"{int((t10 > 0).sum())}/{len(t10)}",
                      "sharpe_ranking": {"ic_mean": round(float(R.ic_sharpe.dropna().mean()), 3), "ic_t_nw3": nwt(R.ic_sharpe.dropna().to_numpy(), 3),
                                         "spread_pct": round(float(R.spread_sharpe_pct.dropna().mean()), 1), "spread_t_nw3": nwt(R.spread_sharpe_pct.dropna().to_numpy(), 3)}}
    try:
        D = TM.daily(cfg_path, "binance")[0]["BTC"]; b = D.groupby(D.index.to_period("M")).last().pct_change()
        months = [pd.Period(m[:7], "M") + 1 for m in R.month]; bm = b.reindex(months)
        res["summary"]["BTC_same_months_pct_yr"] = round(float(bm.mean()) * 1200, 1)
        res["summary"]["TOP10_corr_with_BTC"] = round(float(np.corrcoef(t10.to_numpy(), bm.to_numpy())[0, 1]), 2)
    except Exception as e:
        res["summary"]["btc_error"] = repr(e)[:200]
    s = res["summary"]; res["verdict"] = {"persists": bool((s["top_decile_minus_rest_next3m_pct"] > 0) and (s["spread_t_nw3"] or 0) >= 2 and s["TOP10_pct_yr"] > 0 and (s["TOP10_t"] or 0) >= 2)}
    m = me[(me <= pd.Timestamp("2026-11-30"))][-1]; k = me.get_loc(m)
    alive = (first <= m - pd.Timedelta(days=MIN_DAYS)) & ((~closed) | (last > m))
    el = [a for a in V if alive[a] and AV.at[m, a] >= MIN_AV and np.isfinite(I.at[m, a]) and np.isfinite(I.iat[k - 3, I.columns.get_loc(a)])]
    trail = (I.loc[m, el] / I.iloc[k - 3][el] - 1.0).sort_values(ascending=False)
    res["stage2_if_persists"] = [{"vault": a, "name": V[a]["name"], "trailing_3m_pct": round(float(trail[a]) * 100, 1)} for a in trail.index[:TOPN]]
    big = sorted([a for a, v in V.items() if not v["closed"] and v["first"] <= pd.Timestamp("2025-12-20") and v["pnl_life"] > 0], key=lambda a: -V[a]["tvl_now"])[:TOPN]
    res["stage2_otherwise"] = [{"vault": a, "name": V[a]["name"], "tvl_now": round(V[a]["tvl_now"]), "pnl_life": round(V[a]["pnl_life"]),
                                "age_days": int((pd.Timestamp("2026-12-20") - V[a]["first"]).days)} for a in big]
    json.dump(res, open(os.path.join(out, "stage1.json"), "w"), indent=1, default=str)
    log(f"summary: {res['summary']}"); log(f"STAGE 1 DONE: persists {res['verdict']['persists']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    run(sys.argv[1], os.path.expanduser(sys.argv[2]))
