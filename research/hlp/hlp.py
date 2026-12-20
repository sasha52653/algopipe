"""HLP inventory (research/hlp/protocol.json, frozen before any run).
  hlp.py run CFG OUT   -> OUT/hlp.json"""
import glob, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); PROT = json.load(open(os.path.join(HERE, "protocol.json")))
MM, LQ = PROT["accounts"]["market_making"], PROT["accounts"]["liquidators"]; ACC = {**MM, **LQ}
DAYS = os.path.expanduser("~/algopipe-research/hl_accounts/days")
SNAP, DAY = "research-20261219-fresh3", 86400 * 10**9
DEV, VAL = ("2025-06-01", "2026-03-01"), ("2026-03-01", "2026-12-16")
IC_H, HOLDS, COST, MAKER, SIDE, MIN_NAMES, ADV = (1, 4, 24, 72), (4, 24, 72), 10.4e-4, 1.5e-4, 5, 15, 1e6
log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def hlp_rows():
    out = []
    for f in sorted(glob.glob(os.path.join(DAYS, "*.parquet"))):
        d = pd.read_parquet(f, columns=["user", "coin", "hour", "pos0", "pos1", "t0", "t1", "liq_by"], filters=[("user", "in", list(ACC))])
        if len(d):
            out.append(d)
    d = pd.concat(out, ignore_index=True); d["user"] = d["user"].astype(str); d["coin"] = d["coin"].astype(str)
    d = d.sort_values(["user", "coin", "hour", "t1"])                                        # an hour split over two files: first start, last end
    g = d.groupby(["user", "coin", "hour"], sort=False)
    return pd.DataFrame({"pos0": g["pos0"].first(), "pos1": g["pos1"].last(), "liq_by": g["liq_by"].sum()}).reset_index()


def bars(cfg_path):
    from pilot.loop import load_config
    from bt.validation import Session
    from bt.data.store import Store
    c = load_config(cfg_path)
    spec = {"schema": "data/1", "snapshot": SNAP, "venue": "hyperliquid", "bar": "1h", "tables": ["bars", "funding"], "from": "2025-05-01 00:00",
            "to": "2026-12-17 00:00", "factor": "hl:perp:BTC", "precision": "float32", "funding_time_round": "none",
            "sources": ["hyperliquid_api", "hyperliquid_s3"]}                                        # addendum 1: the API alone keeps ~7 months of 1h bars
    pn = Session(Store(os.path.expanduser(c["store"])), {"p": spec}, lambda m: None).panel("p").main_view()
    t = np.asarray(pn.times, np.int64); coins = [str(x).split(":")[-1] for x in pn.instruments]
    f = lambda k: pd.DataFrame(np.asarray(pn[k], float), index=t, columns=coins)
    return f("close"), f("volume"), f("funding")


def inventory(rows, times, coins, accounts):
    """The accounts' summed position per coin at the end of each hour (coins), carried forward between fills."""
    inv = pd.DataFrame(0.0, index=times, columns=coins)
    for u in accounts:
        r = rows[rows.user == u]
        if r.empty:
            continue
        p1 = r.pivot_table(index="hour", columns="coin", values="pos1", aggfunc="last"); p1.index = p1.index.astype(np.int64) * 10**6
        p0 = r.sort_values("hour").groupby("coin")["pos0"].first()
        p1 = p1.reindex(p1.index.union(times)).ffill().reindex(times).reindex(columns=coins)
        p1 = p1.fillna(p0.reindex(coins)).fillna(0.0); inv += p1
    return inv


def nwt(x, lag):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 5:
        return None
    xm = x - x.mean(); v = xm @ xm / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xm[k:] @ xm[:-k]) / n
    return round(float(x.mean() / np.sqrt(v / n)), 2) if v > 0 else None


def ic_daily(S, C, uni, k):
    """Each hour's rank IC between S and the next k hours' log return minus the universe's mean; averaged by day."""
    lc = np.log(C); fwd = (lc.shift(-k) - lc).where(uni); rel = fwd.sub(fwd.mean(axis=1), axis=0)
    s = S.where(uni & rel.notna()); rs = s.rank(axis=1); rr = rel.where(s.notna()).rank(axis=1)
    ok = s.notna().sum(axis=1) >= MIN_NAMES
    rs = rs.sub(rs.mean(axis=1), axis=0); rr = rr.sub(rr.mean(axis=1), axis=0)
    ic = (rs * rr).sum(axis=1) / np.sqrt((rs ** 2).sum(axis=1) * (rr ** 2).sum(axis=1)); ic = ic.where(ok)
    return ic.groupby((ic.index - 1) // DAY).mean().dropna()


def picks(dm):
    fin = np.isfinite(dm); cnt = fin.sum(1)
    o = np.argsort(np.where(fin, dm, np.inf), axis=1, kind="stable")
    top = np.take_along_axis(o, np.maximum(cnt[:, None] - SIDE + np.arange(SIDE)[None, :], 0), axis=1)
    idx = np.concatenate([top, o[:, :SIDE]], axis=1); idx[cnt < MIN_NAMES] = -1
    return idx


def book(S, C, fund, uni, H, sign):
    """Sub-book each hour: long the 5 largest sign*S, short the 5 smallest, +-0.1, held H hours. Daily gross, funding, turnover."""
    dm = (sign * S).where(uni).to_numpy(float); idx = picks(dm); T, N = dm.shape
    tgt = np.zeros((T, N)); rr = np.flatnonzero(idx[:, 0] >= 0)
    tgt[rr[:, None], idx[rr, :SIDE]] = 0.5 / SIDE; tgt[rr[:, None], idx[rr, SIDE:]] = -0.5 / SIDE
    cs = np.cumsum(tgt, axis=0); w = cs.copy(); w[H:] -= cs[:-H]; w /= H
    Cv = C.to_numpy(float)
    with np.errstate(all="ignore"):
        r = np.where(np.isfinite(Cv[1:] / Cv[:-1]), Cv[1:] / Cv[:-1] - 1.0, 0.0)
    fu = np.nan_to_num(fund.to_numpy(float)); g = np.zeros(T); f = np.zeros(T); tr = np.zeros(T)
    g[1:] = np.einsum("ij,ij->i", w[:-1], r); f[1:] = -np.einsum("ij,ij->i", w[:-1], fu[1:]); tr[1:] = np.abs(np.diff(w, axis=0)).sum(1)
    day = (S.index.to_numpy() - 1) // DAY
    return pd.DataFrame({"gross": g, "funding": f, "turnover": tr}, index=S.index).groupby(day).sum()


def stats(D, a, b, cost=COST):
    lo, hi = pd.Timestamp(a).value // DAY, pd.Timestamp(b).value // DAY; D = D[(D.index >= lo) & (D.index < hi)]
    net = D.gross + D.funding - cost * D.turnover; n = len(net); c = net.cumsum()
    mon = net.groupby(pd.to_datetime(net.index * DAY).to_period("M")).sum()
    return {"days": n, "net_pct_yr": round(float(net.mean()) * 36500, 1), "t": round(float(net.mean() / net.std() * np.sqrt(n)), 2) if net.std() > 0 else None,
            "months_positive": f"{int((mon > 0).sum())}/{len(mon)}", "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1),
            "gross_pct_yr": round(float(D.gross.mean()) * 36500, 1), "funding_pct_yr": round(float(D.funding.mean()) * 36500, 1),
            "cost_pct_yr": round(float(-(cost * D.turnover).mean()) * 36500, 1), "turnover_per_day": round(float(D.turnover.mean()), 2),
            "breakeven_bps": round(float((D.gross.sum() + D.funding.sum()) / D.turnover.sum()) * 1e4, 2) if D.turnover.sum() > 0 else None}


def run(cfg_path, out):
    t0 = time.time(); res = {"protocol": "research/hlp/protocol.json"}
    rows = hlp_rows(); log(f"HLP rows: {len(rows)}, by account {rows.groupby('user').size().rename(index=ACC).to_dict()} ({time.time() - t0:.0f}s)")
    C, V, F = bars(cfg_path); times = C.index; coins = list(C.columns)
    cov = C.notna().groupby(pd.to_datetime(times).to_period("Q")).mean().mean(axis=1).round(2).to_dict(); log(f"close coverage by quarter: {cov}")
    miss = sorted(set(rows.coin) - set(coins)); log(f"bars: {C.shape}, HLP coins without bars: {len(miss)} {miss[:10]} ({time.time() - t0:.0f}s)")
    dv = (V * C).fillna(0.0); adv = dv.rolling(168, min_periods=72).sum() / 7.0; hist = C.notna().cumsum()
    uni = (adv >= ADV) & (hist >= 720) & C.notna()
    invs = {"all": inventory(rows, times, coins, ACC), "market_making": inventory(rows, times, coins, MM), "liquidators": inventory(rows, times, coins, LQ)}
    S = {k: (v * C / adv).where(uni) for k, v in invs.items()}
    a = invs["all"] * C; res["inventory_usd"] = {"median_abs_per_coin": round(float(a.abs().where(uni).stack().median()), 0),
                                                "p99_abs_per_coin": round(float(a.abs().where(uni).stack().quantile(0.99)), 0),
                                                "median_gross_total": round(float(a.abs().sum(axis=1).median()), 0),
                                                "median_net_total": round(float(a.sum(axis=1).median()), 0)}
    log(f"inventory: {res['inventory_usd']} ({time.time() - t0:.0f}s)")
    res["ic"] = {}
    for comp, s in S.items():
        res["ic"][comp] = {}
        for k in IC_H:
            ic = ic_daily(s, C, uni, k); e = {}
            for lab, (x, y) in (("development", DEV), ("validation", VAL)):
                lo, hi = pd.Timestamp(x).value // DAY, pd.Timestamp(y).value // DAY; z = ic[(ic.index >= lo) & (ic.index < hi)]
                e[lab] = {"mean": round(float(z.mean()), 4), "t": nwt(z.to_numpy(), max(1, k // 24 + 2)), "days": int(len(z))}
            res["ic"][comp][f"{k}h"] = e
        log(f"IC {comp}: {res['ic'][comp]} ({time.time() - t0:.0f}s)")
    res["books"] = {}; Ds = {}
    for side, sign in (("FOLLOW", 1.0), ("FADE", -1.0)):
        for H in HOLDS:
            D = book(S["all"], C, F, uni, H, sign); Ds[(side, H)] = D
            res["books"][f"{side} {H}h"] = {"development": stats(D, *DEV), "validation": stats(D, *VAL)}
            log(f"{side} {H}h: dev {res['books'][f'{side} {H}h']['development']} | val {res['books'][f'{side} {H}h']['validation']}")
    choice = max(res["books"], key=lambda k: res["books"][k]["development"]["t"] or -99); side, H = choice.split()[0], int(choice.split()[1][:-1])
    v = res["books"][choice]["validation"]; icv = res["ic"]["all"][f"{H}h"]; sg = 1 if side == "FOLLOW" else -1
    same = bool(np.sign(icv["development"]["mean"]) == sg and np.sign(icv["validation"]["mean"]) == sg)
    res["choice"] = {"book": choice, "validation": v, "maker_bound_validation": stats(Ds[(side, H)], *VAL, cost=MAKER), "ic_same_sign_both_periods": same}
    res["verdict"] = {"works": bool(v["net_pct_yr"] > 0 and (v["t"] or 0) >= 2 and same)}
    lq = rows[rows.user.isin(list(LQ)) & (rows.liq_by >= 5e5)].copy(); lq["dir"] = np.sign(lq.pos1 - lq.pos0); lq["t"] = lq.hour.astype(np.int64) * 10**6
    lc = np.log(C); ev = {}
    for k in IC_H:
        fwd = (lc.shift(-k) - lc); rel = fwd.sub(fwd.where(uni).mean(axis=1), axis=0); x = []
        for _, e in lq.iterrows():
            if e.coin in rel.columns and e.t in rel.index and e.dir != 0 and np.isfinite(rel.at[e.t, e.coin]):
                x.append(e.dir * rel.at[e.t, e.coin])
        x = np.array(x); ev[f"{k}h"] = {"events": int(len(x)), "mean_bps": round(float(x.mean()) * 1e4, 1) if len(x) else None,
                                         "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if len(x) > 2 and x.std() > 0 else None,
                                         "win": round(float((x > 0).mean()), 3) if len(x) else None}
    res["liquidator_events"] = ev; log(f"liquidator takeovers >= $500k: {ev}")
    json.dump(res, open(os.path.join(out, "hlp.json"), "w"), indent=1)
    log(f"HLP DONE: choice {choice}, validation {v}, IC same sign {same}, works {res['verdict']['works']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        os.makedirs(os.path.expanduser(sys.argv[3]), exist_ok=True); run(sys.argv[2], os.path.expanduser(sys.argv[3]))
