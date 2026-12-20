"""Trend following on the crypto majors with a volatility target (research/trend/protocol.json, frozen before any run).
  majors.py run CFG OUT   -> OUT/trend_majors.json, OUT/trend_majors_daily.csv"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP, DAY = "research-20261219-fresh3", pd.Timedelta(days=1)
VENUES = {"binance": {"factor": "binance:perp:BTCUSDT", "from": "2020-01-01 00:00", "window": ("2021-01-01", "2026-12-16")},
          "hyperliquid": {"factor": "hl:perp:BTC", "from": "2024-08-14 00:00", "window": ("2025-03-01", "2026-12-16")}}
EXCLUDE = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "EUR", "GBP", "AEUR", "USDE", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}
TOP, HIST, LOOKS, HALF, COVDAYS, TARGET, GROSS, MAXW, BAND, COST = 10, 180, (20, 60, 120), 30, 180, 0.20, 2.0, 0.5, 0.0, 10.4e-4   # BAND 0.02 in run 1
log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def coin(venue, name):
    """The coin a perp trades, or None when it is excluded (Binance: USDT-margined only, no stablecoins or index contracts)."""
    s = name.split(":")[-1]
    if venue == "binance":
        if not s.endswith("USDT"):
            return None
        s = s[:-4]
    return None if s in EXCLUDE else s


def daily(cfg_path, venue):
    """UTC days (indexed by the midnight that ends them): last close, dollar volume, funding."""
    from pilot.loop import load_config
    from bt.validation import Session
    from bt.data.store import Store
    c = load_config(cfg_path); v = VENUES[venue]
    spec = {"schema": "data/1", "snapshot": SNAP, "venue": venue, "bar": "4h", "tables": ["bars", "funding"], "from": v["from"], "to": "2026-12-17 00:00",
            "factor": v["factor"], "precision": "float32", "funding_time_round": "none"}
    pn = Session(Store(os.path.expanduser(c["store"])), {"p": spec}, lambda m: None).panel("p").main_view()
    t = pd.to_datetime(np.asarray(pn.times, np.int64)); names = [str(x) for x in pn.instruments]
    keep = [(j, coin(venue, n)) for j, n in enumerate(names)]; keep = [(j, s) for j, s in keep if s]
    cols = [s for _, s in keep]; jj = [j for j, _ in keep]; end = t.ceil("D")             # a bar closing at 00:00 ends its day
    f = lambda k: pd.DataFrame(np.asarray(pn[k], float)[:, jj], index=t, columns=cols)
    cl4, qv4 = f("close"), f("quote_volume"); qv4 = qv4.where(np.isfinite(qv4) & (qv4 > 0), f("volume") * cl4)      # addendum 2: no quote volume on HL
    log(f"{venue}: quote volume present on {float((np.isfinite(f('quote_volume')) & (f('quote_volume') > 0)).to_numpy().mean()):.3f} of coin-bars")
    close = cl4.groupby(end).last(); dv = qv4.groupby(end).sum(min_count=1); fund = f("funding").groupby(end).sum(min_count=1)
    close = close.loc[:, ~close.columns.duplicated()]; dv = dv.loc[:, close.columns]; fund = fund.loc[:, close.columns]
    return close, dv, fund


def book(close, dv, fund, mode="trend", only=None, late=False, cost=COST):
    """The daily book. mode trend | long. only: restrict members to these coins. late: positions decided at a close traded one day later."""
    idx = close.index; C = close.to_numpy(); n, m = C.shape
    lr = np.log(close).diff(); sd = lr.ewm(halflife=HALF, min_periods=60).std().to_numpy()
    hist = np.isfinite(C).cumsum(0); L = lr.fillna(0.0).to_numpy()
    ret = np.vstack([np.full((1, m), np.nan), C[1:] / C[:-1] - 1.0]); F = fund.fillna(0.0).to_numpy()
    dvol = dv.fillna(0.0).rolling(30, min_periods=1).sum().to_numpy()
    lam = 0.5 ** (1.0 / HALF); ew = lam ** np.arange(COVDAYS)[::-1]; ew /= ew.sum()
    members = np.zeros(m, bool); W = np.zeros((n, m)); member_log = {}
    for k in range(n):
        if idx[k].day == 1 or k == 0:                                                  # the month's ten, from the last 30 days
            ok = (hist[k] >= HIST) & np.isfinite(C[k])
            if only is not None:
                ok &= np.isin(close.columns, list(only))
            order = np.argsort(-np.where(ok, dvol[k], -np.inf)); top = [j for j in order[:TOP] if ok[j]]
            members = np.zeros(m, bool); members[top] = True; member_log[str(idx[k].date())] = [close.columns[j] for j in top]
        mm = np.flatnonzero(members & np.isfinite(C[k]) & np.isfinite(sd[k]) & (sd[k] > 0))
        if len(mm) == 0 or k < COVDAYS:
            continue
        if mode == "long":
            s = np.ones(len(mm))
        else:
            zs = []
            for Lb in LOOKS:
                past = C[k - Lb, mm]; z = np.log(C[k, mm] / past) / (sd[k, mm] * np.sqrt(Lb)); zs.append(np.clip(np.nan_to_num(z), -2, 2) / 2)
            s = np.mean(zs, axis=0)
        sa = sd[k, mm] * np.sqrt(365); u = np.sign(s) / sa
        R = L[k - COVDAYS + 1:k + 1, mm]; mu = ew @ R; cov = (R - mu).T @ ((R - mu) * ew[:, None])
        vu = float(np.sqrt(max(u @ cov @ u, 0.0) * 365))
        if vu <= 0:
            continue
        w = np.clip(TARGET / vu * s / sa, -MAXW, MAXW); g = np.abs(w).sum()
        W[k, mm] = w * (GROSS / g if g > GROSS else 1.0)
    if late:
        W = np.vstack([np.zeros((1, m)), W[:-1]])
    H = np.zeros((n, m)); h = np.zeros(m); tr = np.zeros(n)
    for k in range(n):
        tgt = W[k]; new = h.copy(); move = np.abs(tgt - h) > BAND; new[move] = tgt[move]
        new[(tgt == 0) & (np.abs(h) > 0) & ~move] = 0.0                                    # leaving the ten (or no target): close
        new[~np.isfinite(C[k])] = 0.0; tr[k] = np.abs(new - h).sum(); h = new; H[k] = h
    r = np.nan_to_num(ret); out = pd.DataFrame(index=idx[:-1])                            # P&L of the day after each close, labelled by its date
    Hp = H[:-1]; rn = r[1:]; Fn = F[1:]
    out["long_price"] = (Hp * rn * (Hp > 0)).sum(1); out["short_price"] = (Hp * rn * (Hp < 0)).sum(1)
    out["long_funding"] = -(Hp * Fn * (Hp > 0)).sum(1); out["short_funding"] = -(Hp * Fn * (Hp < 0)).sum(1)
    out["costs"] = -cost * tr[:-1]; out["net"] = out.sum(axis=1); out["turnover"] = tr[:-1]; out["gross_exposure"] = np.abs(Hp).sum(1); out["net_exposure"] = Hp.sum(1)
    out.index = pd.to_datetime(out.index)                                               # a close at midnight D starts the day earned: label D
    return out, member_log


def stats(d):
    s = d["net"]; n = len(s); c = s.cumsum(); yr = s.groupby(s.index.year)
    mon = s.groupby(s.index.to_period("M")).sum()
    e = {"days": n, "net_pct_yr": round(float(s.mean()) * 36500, 1), "vol_pct_yr": round(float(s.std() * np.sqrt(365)) * 100, 1),
         "sharpe": round(float(s.mean() / s.std() * np.sqrt(365)), 2) if s.std() > 0 else None,
         "t": round(float(s.mean() / s.std() * np.sqrt(n)), 2) if s.std() > 0 else None, "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1),
         "months_positive": f"{int((mon > 0).sum())}/{len(mon)}"}
    for k in ("long_price", "short_price", "long_funding", "short_funding", "costs"):
        e[k + "_pct_yr"] = round(float(d[k].mean()) * 36500, 1)
    v = float(s.std() * np.sqrt(365))
    if v > 0:
        e["net_pct_yr_at_20pct_vol"] = round(e["net_pct_yr"] * 0.20 / v, 1); e["maxdd_pct_at_20pct_vol"] = round(e["maxdd_pct"] * 0.20 / v, 1)
    e["turnover_per_day"] = round(float(d.turnover.mean()), 3); e["gross_exposure_mean"] = round(float(d.gross_exposure.mean()), 2)
    e["net_exposure_mean"] = round(float(d.net_exposure.mean()), 2)
    e["by_year"] = {int(y): {"net_pct": round(float(x.sum()) * 100, 1), "sharpe": round(float(x.mean() / x.std() * np.sqrt(365)), 2) if x.std() > 0 else None,
                             "days": int(len(x))} for y, x in yr}
    return e


def run(cfg_path, out):
    t0 = time.time(); res = {"protocol": "research/trend/protocol.json", "venues": {}}; series = {}
    for venue, v in VENUES.items():
        close, dv, fund = daily(cfg_path, venue); a, b = pd.Timestamp(v["window"][0]), pd.Timestamp(v["window"][1])
        log(f"{venue}: {close.shape[0]} days {close.index[0].date()}..{close.index[-1].date()}, {close.shape[1]} coins ({time.time() - t0:.0f}s)")
        runs = {"main": {}, "long_only": {"mode": "long"}, "btc_eth": {"only": ("BTC", "ETH")}, "btc_eth_long_only": {"mode": "long", "only": ("BTC", "ETH")},
                "costs_doubled": {"cost": 2 * COST}, "one_day_late": {"late": True}}
        V = {"window": [str(a.date()), str((b - DAY).date())], "runs": {}}
        for name, kw in runs.items():
            d, mem = book(close, dv, fund, **kw); d = d[(d.index >= a) & (d.index < b)]
            V["runs"][name] = stats(d); series[f"{venue} {name}"] = d["net"]
            if name == "main":
                V["members_first_of_year"] = {k: x for k, x in mem.items() if k[5:] == "01-01" and a.year <= int(k[:4])}
            r = V["runs"][name]; years = ", ".join(f"{y}: {x['net_pct']}" for y, x in r["by_year"].items())
            log(f"{venue} {name}: net {r['net_pct_yr']}%/yr vol {r['vol_pct_yr']} sharpe {r['sharpe']} t {r['t']} dd {r['maxdd_pct']} months {r['months_positive']} | "
                f"long {r['long_price_pct_yr']} short {r['short_price_pct_yr']} funding {r['long_funding_pct_yr']}/{r['short_funding_pct_yr']} costs {r['costs_pct_yr']} "
                f"turnover {r['turnover_per_day']} gross {r['gross_exposure_mean']} net exp {r['net_exposure_mean']} | years {years}")
        btc = close["BTC"]; br = (btc.shift(-1) / btc - 1.0); br.index = pd.to_datetime(br.index); br = br[(br.index >= a) & (br.index < b)]
        bm = (1 + br).groupby(br.index.to_period("M")).prod() - 1; crash = [p for p, x in bm.items() if x < -0.15]
        sm = {k: series[f"{venue} {k}"].groupby(series[f"{venue} {k}"].index.to_period("M")).sum() for k in ("main", "long_only")}
        V["btc_down_15pct_months"] = [{"month": str(p), "btc_pct": round(float(bm[p]) * 100, 1), "trend_pct": round(float(sm["main"].get(p, 0.0)) * 100, 1),
                                       "long_only_pct": round(float(sm["long_only"].get(p, 0.0)) * 100, 1)} for p in crash]
        x = series[f"{venue} main"]; V["corr_daily_with_btc"] = round(float(x.corr(br.reindex(x.index))), 3)
        res["venues"][venue] = V
    try:
        import pickle
        mc = pickle.load(open(os.path.expanduser("~/algopipe-research/hl/out/valid/series.pkl"), "rb"))["hyperliquid_2025_2026"]["top5"]
        mc.index = pd.to_datetime(mc.index).tz_localize(None) if getattr(mc.index, "tz", None) else pd.to_datetime(mc.index)
        for venue in VENUES:
            x = series[f"{venue} main"]; j = x.index.intersection(mc.index)
            res["venues"][venue]["corr_daily_with_model_c"] = {"r": round(float(x[j].corr(mc[j])), 3), "days": int(len(j))}
    except Exception as e:
        res["model_c_correlation_error"] = repr(e)[:200]
    bn, hl = res["venues"]["binance"]["runs"], res["venues"]["hyperliquid"]["runs"]
    yp = sum(1 for y, x in bn["main"]["by_year"].items() if x["net_pct"] > 0)
    res["verdict"] = {"binance_t_ge_2": bool((bn["main"]["t"] or 0) >= 2), "binance_years_positive": f"{yp}/{len(bn['main']['by_year'])}",
                      "beats_long_only_sharpe": bool((bn["main"]["sharpe"] or -9) > (bn["long_only"]["sharpe"] or -9)), "hyperliquid_positive": bool(hl["main"]["net_pct_yr"] > 0)}
    res["verdict"]["works"] = bool(res["verdict"]["binance_t_ge_2"] and yp >= 4 and res["verdict"]["beats_long_only_sharpe"] and res["verdict"]["hyperliquid_positive"])
    pd.DataFrame(series).to_csv(os.path.join(out, "trend_majors_daily.csv")); json.dump(res, open(os.path.join(out, "trend_majors.json"), "w"), indent=1)
    log(f"TREND DONE: {res['verdict']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        os.makedirs(os.path.expanduser(sys.argv[3]), exist_ok=True); run(sys.argv[2], os.path.expanduser(sys.argv[3]))
