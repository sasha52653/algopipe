"""Hyperliquid's stock and index perps while the cash market is closed: three questions, fixed before the data was read.

The perps trade around the clock; the underlyings trade 09:30 to 16:00 New York time on weekdays. Only US-listed stocks,
ETFs and indices are used (the futures-based markets are open almost all day). Perp prices are 1h closes: "close" =
16:00 New York, "pre-open" = 09:00 the next session day, "post-open" = 10:00.

Q1 FADE   Does the perp overshoot while the market is closed? After a closed-hours move of more than 1% (16:00 to 09:00
          next session), take the opposite position at 09:00 and hold to 16:00. Weeknights and weekends separately.
Q2 NIGHT  The overnight premium: stocks have earned their return between the close and the next open for decades. (a) on
          20 years of the underlyings: mean close-to-open and open-to-close return, per year; (b) on the perps: long at
          16:00, out at 09:00 the next session, after funding and costs.
Q3 CARRY  What does funding pay while the market is closed against while it is open, and is the perp's premium different?
Costs: 7.5 bps a side (4.5 fee + 3 slippage; the builder venue's fee is taken as the base fee - an assumption to check
before trading). A trade is one market over one closed period; t-statistics are clustered by calendar date, because all
markets move together on a date. A candidate needs t >= 2.5 after costs, and for Q2 the same sign in the 20-year record.
Usage: study.py DIR OUT.json"""
import glob, json, os, sys
import numpy as np, pandas as pd

COST = 7.5e-4; NY = "America/New_York"


def tstat(v: pd.Series, by: pd.Series):
    g = (v - v.mean()).groupby(by).sum(); se = np.sqrt((g ** 2).sum()) / len(v)
    return round(float(v.mean() / se), 2) if se > 0 else None


def summ(d: pd.DataFrame, col: str, cost: float):
    if len(d) < 20:
        return {"n": int(len(d))}
    v = d[col] - cost
    return {"n": int(len(d)), "dates": int(d["date"].nunique()), "markets": int(d["m"].nunique()), "gross_bps": round(float(d[col].mean()) * 1e4, 1), "net_bps": round(float(v.mean()) * 1e4, 1),
            "t": tstat(v, d["date"]), "win": round(float((v > 0).mean()), 2)}


def main(root, out):
    info = json.load(open(os.path.join(root, "markets.json"))); rows, fund, hist = [], [], {}
    for m, i in info.items():
        if i.get("tz") != NY or i.get("type") not in ("EQUITY", "ETF", "INDEX") or not i.get("cash_days"):
            continue
        p = pd.read_parquet(os.path.join(root, "perp", m + ".parquet")); p["end"] = pd.to_datetime(p["t"] + 3600_000, unit="ms", utc=True).dt.tz_convert(NY)
        px = p.set_index("end")["c"]
        c = pd.read_parquet(os.path.join(root, "cash", m + ".parquet")); c["d"] = pd.to_datetime(c["date"])
        # Q2a on the long record
        on = c["open"] / c["close"].shift(1) - 1; day = c["close"] / c["open"] - 1
        ok = on.abs() < 0.5
        hist[m] = {"years": round(len(c) / 252, 1), "overnight_pct_yr": round(float(on[ok].mean()) * 252 * 100, 1), "intraday_pct_yr": round(float(day[ok].mean()) * 252 * 100, 1),
                   "overnight_t": round(float(on[ok].mean() / on[ok].std() * np.sqrt(ok.sum())), 2), "intraday_t": round(float(day[ok].mean() / day[ok].std() * np.sqrt(ok.sum())), 2)}
        f = pd.read_parquet(os.path.join(root, "funding", m + ".parquet"))
        if len(f):
            f["ts"] = pd.to_datetime(f["t"], unit="ms", utc=True).dt.tz_convert(NY); hh = f["ts"].dt.hour + f["ts"].dt.minute / 60
            f["open"] = (f["ts"].dt.dayofweek < 5) & (hh > 9.5) & (hh <= 16); f["m"] = m; fund.append(f[["m", "ts", "rate", "premium", "open"]])
            cf = f.set_index("ts")["rate"].sort_index().cumsum()
        days = c[c["d"] >= px.index.min().tz_localize(None).normalize()].reset_index(drop=True)
        for k in range(1, len(days)):
            d0, d1 = days["d"].iloc[k - 1], days["d"].iloc[k]
            t_close = pd.Timestamp(d0.date(), tz=NY) + pd.Timedelta(hours=16); t_pre = pd.Timestamp(d1.date(), tz=NY) + pd.Timedelta(hours=9)
            t_post = t_pre + pd.Timedelta(hours=1); t_end = pd.Timestamp(d1.date(), tz=NY) + pd.Timedelta(hours=16)
            try:
                a, b, e, z = px.loc[t_close], px.loc[t_pre], px.loc[t_post], px.loc[t_end]
            except KeyError:
                continue
            fpaid = float(cf.loc[t_close:t_pre].iloc[-1] - cf.loc[:t_close].iloc[-1]) if len(f) and len(cf.loc[:t_close]) and len(cf.loc[t_close:t_pre]) else 0.0
            rows.append({"m": m, "date": d1, "weekend": (d1 - d0).days >= 3, "closed": b / a - 1, "session": z / b - 1, "gap_cash": days["open"].iloc[k] / days["close"].iloc[k - 1] - 1,
                         "day_cash": days["close"].iloc[k] / days["open"].iloc[k] - 1, "funding_closed": fpaid})
    d = pd.DataFrame(rows); res = {"markets": sorted(d["m"].unique()), "nights": int(len(d)), "from": str(d["date"].min())[:10], "to": str(d["date"].max())[:10], "cost_bps_per_side": COST * 1e4}
    res["tracking"] = {"corr_perp_closed_vs_cash_gap": round(float(d["closed"].corr(d["gap_cash"])), 3), "slope": round(float(np.polyfit(d["closed"], d["gap_cash"], 1)[0]), 3),
                       "perp_closed_abs_bps": round(float(d["closed"].abs().median()) * 1e4, 1), "cash_gap_abs_bps": round(float(d["gap_cash"].abs().median()) * 1e4, 1)}
    # Q1: fade the closed-hours move
    d["fade"] = -np.sign(d["closed"]) * d["session"]; big = d[d["closed"].abs() > 0.01]
    res["Q1_fade"] = {"all_nights": summ(big, "fade", 2 * COST), "weeknights": summ(big[~big["weekend"]], "fade", 2 * COST), "weekends": summ(big[big["weekend"]], "fade", 2 * COST),
                      "after_up_moves": summ(big[big["closed"] > 0], "fade", 2 * COST), "after_down_moves": summ(big[big["closed"] < 0], "fade", 2 * COST),
                      "every_night_no_threshold": summ(d, "fade", 2 * COST)}
    # Q2: the overnight premium
    d["night"] = d["closed"] - d["funding_closed"]
    res["Q2_overnight"] = {"perps_all": summ(d, "night", 2 * COST), "perps_weeknights": summ(d[~d["weekend"]], "night", 2 * COST), "perps_weekends": summ(d[d["weekend"]], "night", 2 * COST),
                           "perps_session_long": summ(d, "session", 2 * COST), "funding_paid_bps_per_night": round(float(d["funding_closed"].mean()) * 1e4, 2),
                           "cash_20y": hist, "cash_20y_median": {"overnight_pct_yr": float(np.median([h["overnight_pct_yr"] for h in hist.values()])), "intraday_pct_yr": float(np.median([h["intraday_pct_yr"] for h in hist.values()]))},
                           "cash_20y_long_history_only": {m: h for m, h in hist.items() if h["years"] >= 10}}
    if fund:
        f = pd.concat(fund)
        res["Q3_funding"] = {k: {"rate_pct_yr": round(float(g["rate"].mean()) * 24 * 365 * 100, 1), "premium_bps": round(float(g["premium"].mean()) * 1e4, 2), "hours": int(len(g))}
                             for k, g in (("market_open", f[f["open"]]), ("market_closed", f[~f["open"]]))}
    json.dump(res, open(out, "w"), indent=1, default=str)
    show = {k: v for k, v in res.items() if k != "Q2_overnight"}; q2 = {k: v for k, v in res["Q2_overnight"].items() if k != "cash_20y"}
    print(json.dumps(show, indent=1, default=str)); print(json.dumps(q2, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
