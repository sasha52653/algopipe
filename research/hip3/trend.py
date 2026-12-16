"""Cross-asset trend following on 20 years of the underlyings and on the perps since listing; rules in
trend_protocol.json (frozen before any run). Usage: trend.py DIR OUT.json   (DIR: what fetch.py wrote)"""
import json, math, os, sys
import numpy as np, pandas as pd

MAIN = {"SP500": "index", "XYZ100": "index", "EWY": "index", "EWT": "index", "EWZ": "index", "GOLD": "metal", "SILVER": "metal", "CL": "oil", "BRENTOIL": "oil", "EUR": "fx", "BTC": "crypto", "ETH": "crypto"}
COST = 7.5e-4; TARGET = 0.10; CAP = 2.0


def load_cash(root, m):
    c = pd.read_parquet(os.path.join(root, "cash", m + ".parquet")); s = pd.Series(c["close"].to_numpy(float), index=pd.to_datetime(c["date"])); s = s[~s.index.duplicated()].sort_index()
    return s.where(s > 0)


def sleeve(px: pd.Series, look_months, long_only=False, cost=COST):
    """One market: daily net return of the monthly-rebalanced position, the position, and the traded notional."""
    px = px.dropna(); r = px.pct_change(); r[(px.shift(1) <= 0) | ~np.isfinite(r)] = 0.0
    r = r.clip(-0.5, 0.5); ppy = len(px) / max((px.index[-1] - px.index[0]).days / 365.25, 1e-9)
    vol = r.rolling(60, min_periods=40).std() * math.sqrt(ppy)
    me = px.groupby(px.index.to_period("M")).tail(1)                           # each month's last close
    sig = 0
    for L in look_months:
        sig = sig + np.sign(me / me.shift(L) - 1.0)
    sig = sig / len(look_months)
    if long_only:
        sig = sig.where(sig.isna(), 1.0)
    w_m = (sig * (TARGET / vol.reindex(me.index)).clip(upper=CAP)).dropna()
    w = w_m.reindex(px.index).ffill().shift(1)                                 # decided at the month's last close, held from the next day
    tr = w.fillna(0).diff().abs(); tr.iloc[0] = 0.0
    return (w * r - cost * tr).where(w.notna()), w, tr


def stats(d: pd.Series) -> dict:
    d = d.dropna(); m = (1 + d).groupby(d.index.to_period("M")).prod() - 1
    if len(m) < 12:
        return {"months": int(len(m))}
    eq = (1 + d).cumprod(); sh = float(m.mean() / m.std() * math.sqrt(12))
    return {"from": str(d.index[0])[:10], "to": str(d.index[-1])[:10], "months": int(len(m)), "pct_yr": round(float(m.mean()) * 1200, 2), "vol_pct": round(float(m.std()) * math.sqrt(12) * 100, 2),
            "sharpe": round(sh, 2), "t": round(float(m.mean() / m.std() * math.sqrt(len(m))), 2), "maxdd_pct": round(float((1 - eq / eq.cummax()).max()) * 100, 1), "_m": m}


def book(pxs: dict, look, long_only=False, cost=COST):
    cols = {m: sleeve(p, look, long_only, cost)[0] for m, p in pxs.items()}
    df = pd.DataFrame(cols).sort_index(); return df.mean(1, skipna=True), df


def clean(s):
    return {k: v for k, v in s.items() if k != "_m"}


def main(root, out):
    info = json.load(open(os.path.join(root, "markets.json")))
    pxs = {m: load_cash(root, m) for m in MAIN if os.path.exists(os.path.join(root, "cash", m + ".parquet"))}
    res = {"protocol": "research/hip3/trend_protocol.json", "markets": {m: {"class": MAIN[m], "from": str(p.dropna().index[0])[:10], "days": int(p.notna().sum())} for m, p in pxs.items()}, "missing": [m for m in MAIN if m not in pxs]}
    b, df = book(pxs, [12]); S = stats(b); mm = S["_m"]; res["main"] = clean(S)
    half = mm.index[len(mm) // 2]
    res["main"]["first_half"] = clean(stats(b[b.index.to_period("M") < half])); res["main"]["second_half"] = clean(stats(b[b.index.to_period("M") >= half]))
    res["main"]["by_5_years"] = {f"{y}-{y + 4}": clean(stats(b[(b.index.year >= y) & (b.index.year <= y + 4)])) for y in range(2007, 2027, 5)}
    res["main"]["by_market"] = {m: clean(stats(df[m])) for m in df}
    res["main"]["by_class"] = {c: clean(stats(df[[m for m in df if MAIN[m] == c]].mean(1))) for c in sorted(set(MAIN.values())) if any(MAIN[m] == c for m in df)}
    lo, _ = book(pxs, [12], long_only=True); L = stats(lo); res["long_only"] = clean(L)
    res["variants"] = {"1m": clean(stats(book(pxs, [1])[0])), "3m": clean(stats(book(pxs, [3])[0])), "6m": clean(stats(book(pxs, [6])[0])), "blend_1_3_6_12": clean(stats(book(pxs, [1, 3, 6, 12])[0])),
                       "costs_doubled": clean(stats(book(pxs, [12], cost=2 * COST)[0])), "without_oil": clean(stats(book({m: p for m, p in pxs.items() if MAIN[m] != "oil"}, [12])[0])),
                       "without_crypto": clean(stats(book({m: p for m, p in pxs.items() if MAIN[m] != "crypto"}, [12])[0]))}
    tr = pd.DataFrame({m: sleeve(p, [12])[2] for m, p in pxs.items()}); res["main"]["turnover_per_year_per_market"] = round(float(tr.sum().sum() / tr.notna().sum().sum() * 252), 2)
    if "BTC" in pxs:
        bm = (1 + pxs["BTC"].pct_change()).groupby(pxs["BTC"].index.to_period("M")).prod() - 1; j = pd.concat([mm, bm], axis=1).dropna(); res["main"]["corr_monthly_with_btc"] = round(float(j.corr().iloc[0, 1]), 2)
    stocks = {m: load_cash(root, m) for m, i in info.items() if i.get("type") == "EQUITY" and (i.get("cash_days") or 0) >= 1260}
    res["single_stocks"] = {"n": len(stocks), "trend": clean(stats(book(stocks, [12])[0])), "long_only": clean(stats(book(stocks, [12], long_only=True)[0]))}
    # the perps since listing: the same positions (decided on the underlyings) on the perp's own daily closes, with funding paid
    rows = {}
    for m in pxs:
        pp, fp = os.path.join(root, "perp", m + ".parquet"), os.path.join(root, "funding", m + ".parquet")
        if not os.path.exists(pp):
            continue
        p = pd.read_parquet(pp); c = pd.Series(p["c"].to_numpy(float), index=pd.to_datetime(p["t"] + 3600_000, unit="ms")); dc = c.resample("1D").last().dropna()
        _, w, _ = sleeve(pxs[m], [12]); wd = w.reindex(dc.index, method="ffill"); rp = dc.pct_change()
        f = pd.read_parquet(fp) if os.path.exists(fp) else None
        fd = pd.Series(f["rate"].to_numpy(float), index=pd.to_datetime(f["t"], unit="ms")).resample("1D").sum().reindex(dc.index).fillna(0) if f is not None else 0.0
        ru = pxs[m].pct_change().reindex(dc.index)
        rows[m] = {"days": int(rp.notna().sum()), "position_mean": round(float(wd.mean()), 2), "on_perp_pct": round(float((wd * rp).sum()) * 100, 2), "on_underlying_pct": round(float((wd * ru).sum()) * 100, 2),
                   "funding_paid_pct": round(float((wd * fd).sum()) * 100, 2), "funding_ann_pct_of_notional_long": round(float(pd.Series(fd).mean()) * 365 * 100, 1) if f is not None else None}
    res["perps_since_listing"] = rows
    if rows:
        k = len(pxs); res["perps_book"] = {"on_perp_pct": round(sum(r["on_perp_pct"] for r in rows.values()) / k, 2), "on_underlying_pct": round(sum(r["on_underlying_pct"] for r in rows.values()) / k, 2),
                                           "funding_paid_pct": round(sum(r["funding_paid_pct"] for r in rows.values()) / k, 2), "markets_with_perp": len(rows), "of": k}
    M = res["main"]; holds = bool(M["sharpe"] >= 0.5 and M["t"] >= 2.5 and M["first_half"].get("pct_yr", -1) > 0 and M["second_half"].get("pct_yr", -1) > 0 and M["sharpe"] > L["sharpe"])
    res["verdict"] = {"holds": holds, "beats_long_only": bool(M["sharpe"] > L["sharpe"])}
    json.dump(res, open(out, "w"), indent=1, default=str); print(json.dumps({k: res[k] for k in ("main", "long_only", "variants", "single_stocks", "perps_book", "verdict") if k in res}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:])
