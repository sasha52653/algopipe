"""Event study: a coin pays >= 1%/day funding to shorts. Short perp + long spot from the next bar.
Binance perps with Binance spot, 2020-01..2026-11.  -> out/carry/results_1pct.json
"""
import glob, json, os
import numpy as np, pandas as pd
BH = "data/bhist"; IDX = pd.date_range("2020-01-01", "2026-11-26", freq="4h", tz="UTC"); ms = IDX.as_unit("ms").asi8
def rd(p, cols):
    if not os.path.exists(p) or os.path.getsize(p) < 100: return None
    df = pd.read_csv(p, index_col=0); df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    return df[~df.index.duplicated()][cols].reindex(IDX)
def fund(s):
    fs = [x for x in (f"{BH}/funding/{s}.csv", f"{BH}/funding_late/{s}.csv") if os.path.exists(x)]
    f = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates("calc_time")
    t = pd.to_numeric(f["calc_time"], errors="coerce").values; r = pd.to_numeric(f["rate"], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(r) & (t >= ms[0] - 4 * 3600 * 1000); b = np.searchsorted(ms, t[ok].astype(np.int64)); g = b < len(ms)
    a = np.full(len(ms), np.nan)
    if g.sum(): a[b[g].min():b[g].max() + 1] = np.bincount(b[g], weights=r[ok][g], minlength=len(ms))[b[g].min():b[g].max() + 1]
    return a
ev = []
for p in sorted(glob.glob(f"{BH}/funding/*.csv")):
    s = os.path.basename(p)[:-4]
    sp, pk, pr = rd(f"{BH}/spot/{s}.csv", ["s_c", "s_qv"]), rd(f"{BH}/klines/{s}.csv", ["close", "high", "volume"]), rd(f"{BH}/prem/{s}.csv", ["p_c"])
    if sp is None or pk is None: continue
    F = pd.Series(fund(s), index=IDX); f24 = F.rolling(6, min_periods=6).sum()
    pc, sc, hi = pk["close"].values, sp["s_c"].values, pk["high"].values; Fv = F.fillna(0).values; f24v = f24.values
    sdv = (sp["s_qv"].rolling(6, min_periods=3).sum()).values; pdv = (pk["close"] * pk["volume"]).rolling(6, min_periods=3).sum().values
    prem = pr["p_c"].values if pr is not None else np.full(len(IDX), np.nan)
    i, n = 6, len(IDX)
    while i < n - 1:
        if f24v[i] >= 0.01 and np.isfinite(sc[i]) and np.isfinite(pc[i]):
            e = i                                              # decide at close of bar e, enter at that close
            out = {"sym": s, "t": str(IDX[e]), "f24_at_entry": f24v[e], "prem_at_entry": prem[e], "spot_usd_24h": sdv[e], "perp_usd_24h": pdv[e]}
            for H in (1, 3, 7, 14, 30):
                x = min(e + 6 * H, n - 1)
                if not (np.isfinite(sc[x]) and np.isfinite(pc[x])): break
                fsum = Fv[e + 1:x + 1].sum()
                basis = (sc[x] / sc[e] - 1) - (pc[x] / pc[e] - 1)
                out[f"d{H}_fund"] = fsum; out[f"d{H}_basis"] = basis; out[f"d{H}_net"] = fsum + basis - 0.003
                out[f"d{H}_maxrun"] = np.nanmax(hi[e + 1:x + 1]) / pc[e] - 1       # worst move against the short
                out[f"d{H}_spot_ret"] = sc[x] / sc[e] - 1
            # rule exit: hold while trailing 24h funding > 0.1%, max 30 days
            x = e + 1
            while x < min(e + 180, n - 1) and not (np.isfinite(f24v[x]) and f24v[x] < 0.001): x += 1
            if np.isfinite(sc[x]) and np.isfinite(pc[x]):
                out["rule_days"] = (x - e) / 6; out["rule_fund"] = Fv[e + 1:x + 1].sum()
                out["rule_basis"] = (sc[x] / sc[e] - 1) - (pc[x] / pc[e] - 1); out["rule_net"] = out["rule_fund"] + out["rule_basis"] - 0.003
                out["rule_maxrun"] = np.nanmax(hi[e + 1:x + 1]) / pc[e] - 1
            ev.append(out); i = x + 6                           # next event only after this one is closed
        else:
            i += 1
E = pd.DataFrame(ev); E.to_csv("out/carry/events_1pct.csv", index=False)
print("events", len(E), "coins", E["sym"].nunique()); print(E.groupby(E["t"].str[:4]).size().to_dict())
res = {"n_events": len(E), "n_coins": int(E["sym"].nunique()), "by_year": E.groupby(E["t"].str[:4]).size().to_dict()}
q = lambda c: {k: round(float(v) * 100, 2) for k, v in E[c].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).items()} | {"mean": round(float(E[c].mean()) * 100, 2)}
for H in (1, 3, 7, 14, 30):
    res[f"hold_{H}d"] = {k: q(f"d{H}_{k}") for k in ("fund", "basis", "net", "maxrun", "spot_ret")} | {"win_rate": round(float((E[f"d{H}_net"] > 0).mean()), 3)}
res["rule_exit"] = {k: q(f"rule_{k}") for k in ("fund", "basis", "net", "maxrun")} | {"days_median": float(E["rule_days"].median()), "days_mean": round(float(E["rule_days"].mean()), 1), "win_rate": round(float((E["rule_net"] > 0).mean()), 3)}
res["entry"] = {"f24": q("f24_at_entry"), "prem": q("prem_at_entry"), "spot_usd_24h_median_m": round(float(E["spot_usd_24h"].median()) / 1e6, 2), "perp_usd_24h_median_m": round(float(E["perp_usd_24h"].median()) / 1e6, 2)}
res["maxrun_share_over"] = {f"{int(k*100)}%": round(float((E["rule_maxrun"] > k).mean()), 3) for k in (0.2, 0.5, 1.0)}
json.dump(res, open("out/carry/results_1pct.json", "w"), indent=1); print(json.dumps(res, indent=1))
