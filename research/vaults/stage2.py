"""Stage 2 of the vault study (research/vaults/protocol.json): what the picked vaults hold and do, and whether copying their
positions late would have paid. Positions from the account archive (hourly, 25 May 2025 to 17 Dec 2026).
  stage2.py CFG OUT   (OUT holds stage1.json and details.jsonl) -> OUT/stage2.json"""
import glob, json, os, pickle, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "hlp"), os.path.join(HERE, "..", "trend")]
import hlp as HL

COST, DAY = 10.4e-4, 86400 * 10**9
log = HL.log


def rows_for(users):
    out = []
    for f in sorted(glob.glob(os.path.join(HL.DAYS, "*.parquet"))):
        d = pd.read_parquet(f, columns=["user", "coin", "hour", "pos0", "pos1", "t0", "t1", "notional", "pnl", "fee"], filters=[("user", "in", list(users))])
        if len(d):
            out.append(d)
    d = pd.concat(out, ignore_index=True); d["user"] = d["user"].astype(str); d["coin"] = d["coin"].astype(str)
    d = d.sort_values(["user", "coin", "hour", "t1"]); g = d.groupby(["user", "coin", "hour"], sort=False)
    return pd.DataFrame({"pos0": g["pos0"].first(), "pos1": g["pos1"].last(), "notional": g["notional"].sum()}).reset_index()


def daily_stats(x):
    x = x.dropna(); n = len(x); c = x.cumsum()
    return {"days": n, "pct_yr_per_unit_gross": round(float(x.mean()) * 36500, 1), "sharpe": round(float(x.mean() / x.std() * np.sqrt(365)), 2) if x.std() > 0 else None,
            "t": round(float(x.mean() / x.std() * np.sqrt(n)), 2) if x.std() > 0 else None, "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1)}


def run(cfg_path, out):
    t0 = time.time(); s1 = json.load(open(os.path.join(out, "stage1.json")))
    pick = s1["stage2_if_persists"] if s1["verdict"]["persists"] else s1["stage2_otherwise"]
    names = {p["vault"]: p["name"] for p in pick}; R = rows_for(names); log(f"{len(pick)} vaults, {len(R)} archive rows ({time.time() - t0:.0f}s)")
    det = {}
    for line in open(os.path.join(out, "details.jsonl")):
        d = json.loads(line)
        if d["vaultAddress"] in names:
            at = d.get("allTime") or {}; det[d["vaultAddress"]] = pd.Series([float(x[1]) for x in at.get("accountValueHistory", [])],
                                                                          index=pd.to_datetime([x[0] for x in at.get("accountValueHistory", [])], unit="ms"))
    C, V, F = HL.bars(cfg_path); times = C.index; coins = list(C.columns); dtime = pd.to_datetime(times)
    with np.errstate(all="ignore"):
        r = (C / C.shift(1) - 1.0).fillna(0.0)
    Fn = F.fillna(0.0); day = (times.to_numpy() - 1) // DAY
    btc, hype = C["BTC"], C.get("HYPE")
    bd = (btc.groupby(day).last().pct_change()); hd = hype.groupby(day).last().pct_change() if hype is not None else None
    try:
        mc = pickle.load(open(os.path.expanduser("~/algopipe-research/hl/out/valid/series.pkl"), "rb"))["hyperliquid_2025_2026"]["top5"]
        mc.index = (pd.to_datetime(mc.index).tz_localize(None) if getattr(mc.index, "tz", None) else pd.to_datetime(mc.index)).normalize()
        mcd = pd.Series(mc.to_numpy(), index=(mc.index.astype(np.int64) // DAY))
    except Exception:
        mcd = None
    res = {"vaults": {}}
    for a, nm in names.items():
        rr = R[R.user == a]
        if rr.empty:
            res["vaults"][nm] = {"note": "no trades in the archive"}; continue
        pos = HL.inventory(rr, times, coins, [a]); usd = pos * C; gross = usd.abs().sum(axis=1); net = usd.sum(axis=1)
        live = gross > 0
        if live.sum() < 24 * 30:
            res["vaults"][nm] = {"note": f"held positions on only {int(live.sum())} hours"}; continue
        w = usd.div(gross.where(gross > 0), axis=0).fillna(0.0)                        # positions per unit of gross exposure
        own = ((w.shift(1) * r).sum(axis=1) - (w.shift(1) * Fn).sum(axis=1)).groupby(day).sum()
        e = {"hours_with_positions_share": round(float(live.mean()), 3), "coins_traded": int((usd.abs().sum() > 0).sum()),
             "top_coins_share_of_gross": {k: round(float(v), 3) for k, v in (usd.abs().sum() / usd.abs().sum().sum()).sort_values(ascending=False).head(6).items()},
             "long_share_of_gross": round(float(usd.clip(lower=0).sum().sum() / usd.abs().sum().sum()), 3),
             "net_over_gross_mean": round(float((net / gross.where(gross > 0)).mean()), 3), "gross_usd_median": round(float(gross[live].median()), 0)}
        av = det.get(a)
        if av is not None and len(av):
            avh = av.reindex(av.index.union(dtime)).ffill().reindex(dtime).to_numpy(); lev = gross.to_numpy() / np.where(avh > 0, avh, np.nan)
            e["gross_over_account_value_median"] = round(float(np.nanmedian(lev[live.to_numpy()])), 2)
        trn = (w.diff().abs().sum(axis=1)).groupby(day).sum(); e["turnover_per_day_of_gross"] = round(float(trn[trn.index.isin(np.unique(day[live.to_numpy()]))].mean()), 3)
        e["holding_days_approx"] = round(2.0 / e["turnover_per_day_of_gross"], 1) if e["turnover_per_day_of_gross"] > 0 else None
        e["own_positions_marked"] = daily_stats(own[own.index.isin(np.unique(day[live.to_numpy()]))])
        e["corr_daily_with_btc"] = round(float(own.corr(bd.reindex(own.index))), 2)
        if hd is not None:
            e["corr_daily_with_hype"] = round(float(own.corr(hd.reindex(own.index))), 2)
        if mcd is not None:
            j = own.index.intersection(mcd.index); e["corr_daily_with_model_c"] = round(float(own[j].corr(mcd[j])), 2) if len(j) > 30 else None
        for lag in (1, 24):
            wc = w.shift(lag).fillna(0.0); g = (wc.shift(1) * r).sum(axis=1) - (wc.shift(1) * Fn).sum(axis=1) - COST * wc.diff().abs().sum(axis=1)
            cp = g.groupby(day).sum(); e[f"copy_{lag}h_late"] = daily_stats(cp[cp.index.isin(np.unique(day[live.to_numpy()]))])
        res["vaults"][nm] = e
        log(f"{nm}: {json.dumps(e)[:900]}")
    json.dump(res, open(os.path.join(out, "stage2.json"), "w"), indent=1, default=str); log(f"STAGE 2 DONE ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    run(sys.argv[1], os.path.expanduser(sys.argv[2]))
