"""Buying after forced selling, held for days (research/forced/protocol.json, frozen before any run).
  forced.py run CFG OUT   -> OUT/forced.json, OUT/forced_events.csv"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "trend"))
import majors as TM

METRICS = os.path.expanduser("~/algopipe-research/hl/data/bhist/metrics")
VEN = {"binance": {"factor": "binance:perp:BTCUSDT", "from": "2020-01-01 00:00", "tables": ["bars", "funding"], "window": ("2022-01-01", "2026-12-16"),
                   "half": "2024-07-01"},
       "hyperliquid": {"factor": "hl:perp:BTC", "from": "2024-08-14 00:00", "tables": ["bars", "funding", "asset_ctx"], "window": ("2024-09-01", "2026-12-16"),
                       "half": None}}
COST, ADV, MINHIST, HALF, BETADAYS, SIZE, SLOTS, CONTROL_OI = 10.4e-4, 1e6, 60, 30, 60, 0.10, 10, -0.02
RULES = {"main": (3.0, -0.10), "loose": (2.0, -0.05), "strict": (4.0, -0.20)}
HOLDS = (1, 3, 5)
log = TM.log


def binance_oi(idx, cols):
    """Open interest in coins at the end of each day, from the 4h positioning archive (top-100 coin-days only)."""
    out = pd.DataFrame(np.nan, index=idx, columns=cols); found = 0
    for c in cols:
        p = os.path.join(METRICS, f"{c}USDT.csv")
        if not os.path.exists(p):
            continue
        m = pd.read_csv(p)
        if not {"t", "oi"} <= set(m.columns) or m.empty:                                  # an archive file with no rows
            continue
        t = pd.to_datetime(m["t"], utc=True).dt.tz_convert(None)
        s = pd.Series(m["oi"].to_numpy(float), index=t.to_numpy()); s = s.groupby(t.dt.ceil("D").to_numpy()).last()
        out[c] = s.reindex(idx).to_numpy(); found += 1
    log(f"binance open interest: {found} coins with an archive")
    return out


def daily(cfg_path, venue):
    from pilot.loop import load_config
    from bt.validation import Session
    from bt.data.store import Store
    c = load_config(cfg_path); v = VEN[venue]
    spec = {"schema": "data/1", "snapshot": TM.SNAP, "venue": venue, "bar": "4h", "tables": v["tables"], "from": v["from"], "to": "2026-12-17 00:00",
            "factor": v["factor"], "precision": "float32", "funding_time_round": "none"}
    pn = Session(Store(os.path.expanduser(c["store"])), {"p": spec}, lambda m: None).panel("p").main_view()
    t = pd.to_datetime(np.asarray(pn.times, np.int64)); names = [str(x) for x in pn.instruments]
    keep, seen = [], set()
    for j, n in enumerate(names):
        s = TM.coin(venue, n)
        if s and s not in seen:
            keep.append((j, s)); seen.add(s)
    jj = [j for j, _ in keep]; cols = [s for _, s in keep]; end = t.ceil("D")
    f = lambda k: pd.DataFrame(np.asarray(pn[k], float)[:, jj], index=t, columns=cols)
    cl4 = f("close"); qv4 = f("quote_volume"); qv4 = qv4.where(np.isfinite(qv4) & (qv4 > 0), f("volume") * cl4)
    D = {"close": cl4.groupby(end).last(), "dv": qv4.groupby(end).sum(min_count=1), "fund": f("funding").groupby(end).sum(min_count=1)}
    D["oi"] = f("ctx.oi").groupby(end).last() if venue == "hyperliquid" else binance_oi(D["close"].index, cols)
    return D


def events(D):
    """Every FORCED and CONTROL event of every rule, with the forward results of each hold."""
    C = D["close"]; Cf = C.ffill(); lr = np.log(C).diff(); sd = lr.ewm(halflife=HALF, min_periods=30).std().shift(1)
    oi = D["oi"]; och = oi / oi.shift(1) - 1.0; adv = D["dv"].rolling(7, min_periods=5).mean(); hist = C.notna().cumsum()
    r = C.pct_change(fill_method=None); rb = r["BTC"]
    beta = r.rolling(BETADAYS, min_periods=40).cov(rb).div(rb.rolling(BETADAYS, min_periods=40).var(), axis=0).clip(0, 3)
    F = D["fund"].fillna(0.0); ok = (adv >= ADV) & (hist >= MINHIST) & oi.notna() & oi.shift(1).notna() & (oi.shift(1) > 0) & C.notna()
    fwd = {}
    for H in HOLDS:
        rc = Cf.shift(-H) / C - 1.0; rbh = rc["BTC"]; fc = F.rolling(H).sum().shift(-H); fb = fc["BTC"]
        fwd[H] = (rc, rbh, fc, fb)
    rows = []
    for rule, (sig, cut) in RULES.items():
        drop = ok & (lr <= -sig * sd)
        for grp, m in (("FORCED", drop & (och <= cut)), ("CONTROL", drop & (och >= CONTROL_OI))):
            st = m.stack(); st = st[st]
            for (day, cn) in st.index:
                b = float(beta.at[day, cn]) if np.isfinite(beta.at[day, cn]) else 1.0
                e = {"rule": rule, "group": grp, "day": day, "coin": cn, "z": float(lr.at[day, cn] / sd.at[day, cn]), "oi_change": float(och.at[day, cn]), "beta": b}
                for H, (rc, rbh, fc, fb) in fwd.items():
                    x = rc.at[day, cn]
                    if not np.isfinite(x) or not np.isfinite(rbh.get(day, np.nan)):
                        e[f"net_{H}d"] = e[f"unhedged_{H}d"] = np.nan; continue
                    e[f"net_{H}d"] = float(x - b * rbh[day] - fc.at[day, cn] + b * fb[day] - 2 * COST * (1 + b))
                    e[f"unhedged_{H}d"] = float(x - fc.at[day, cn] - 2 * COST)
                rows.append(e)
    E = pd.DataFrame(rows)
    if len(E):
        n = E[(E.rule == "main") & (E.group == "FORCED")].groupby("day").size(); E["forced_coins_that_day"] = E["day"].map(n).fillna(0).astype(int)
    return E


def ev_stats(e, col):
    x = e[col].dropna(); d = e.loc[x.index, "day"]
    if len(x) == 0:
        return {"events": 0}
    dm = x.groupby(d).mean(); n = len(dm); ds = x.groupby(d).sum().sort_values(ascending=False)
    return {"events": int(len(x)), "days": n, "coins": int(e.loc[x.index, "coin"].nunique()), "mean_bps": round(float(x.mean()) * 1e4, 1),
            "day_mean_bps": round(float(dm.mean()) * 1e4, 1), "t_days": round(float(dm.mean() / dm.std() * np.sqrt(n)), 2) if n > 2 and dm.std() > 0 else None,
            "median_bps": round(float(x.median()) * 1e4, 1), "win": round(float((x > 0).mean()), 3),
            "best3_days_share": round(float(ds.head(3).sum() / x.sum()), 2) if x.sum() != 0 else None}


def welch(a, b, col):
    da = a[col].dropna().groupby(a.loc[a[col].dropna().index, "day"]).mean(); db = b[col].dropna().groupby(b.loc[b[col].dropna().index, "day"]).mean()
    if len(da) < 3 or len(db) < 3:
        return None
    return {"diff_bps": round(float(da.mean() - db.mean()) * 1e4, 1), "t": round(float((da.mean() - db.mean()) / np.sqrt(da.var() / len(da) + db.var() / len(db))), 2)}


def book(D, e, a, b, H=3):
    """The 10%-per-event book of the main FORCED events, at most 10 open, largest open-interest falls first."""
    C = D["close"].ffill(); r = C.pct_change(fill_method=None).fillna(0.0); F = D["fund"].fillna(0.0); days = C.index; k_of = {d: k for k, d in enumerate(days)}
    pnl = np.zeros(len(days)); open_until = []
    for day, g in e.sort_values(["day", "oi_change"]).groupby("day"):
        k = k_of[day]; open_until = [x for x in open_until if x > k]
        for _, ev in g.iterrows():
            if len(open_until) >= SLOTS or k + H >= len(days) or not np.isfinite(ev[f"net_{H}d"]):
                continue
            cn, bt = ev["coin"], ev["beta"]; sl = slice(k + 1, k + H + 1)
            pnl[sl] += SIZE * (r[cn].to_numpy()[sl] - bt * r["BTC"].to_numpy()[sl] - F[cn].to_numpy()[sl] + bt * F["BTC"].to_numpy()[sl])
            pnl[k + 1] -= SIZE * COST * (1 + bt); pnl[k + H] -= SIZE * COST * (1 + bt); open_until.append(k + H)
    s = pd.Series(pnl, index=days); s = s[(s.index > a) & (s.index <= b)]; c = s.cumsum(); mon = s.groupby(s.index.to_period("M")).sum()
    return {"net_pct_yr": round(float(s.mean()) * 36500, 1), "t": round(float(s.mean() / s.std() * np.sqrt(len(s))), 2) if s.std() > 0 else None,
            "maxdd_pct": round(float((c.cummax() - c).max()) * 100, 1), "months_positive": f"{int((mon > 0).sum())}/{len(mon)}",
            "days_invested_share": round(float((s != 0).mean()), 3)}


def run(cfg_path, out):
    t0 = time.time(); res = {"protocol": "research/forced/protocol.json", "venues": {}}; allE = []
    for venue, v in VEN.items():
        D = daily(cfg_path, venue); a, b = pd.Timestamp(v["window"][0]), pd.Timestamp(v["window"][1])
        log(f"{venue}: {D['close'].shape[0]} days, {D['close'].shape[1]} coins, open interest on {float(D['oi'].notna().to_numpy().mean()):.3f} of coin-days ({time.time() - t0:.0f}s)")
        E = events(D); E = E[(E.day >= a) & (E.day < b)].copy(); E["venue"] = venue; allE.append(E)
        V = {"window": [str(a.date()), str((b - pd.Timedelta(days=1)).date())], "rules": {}}
        for rule in RULES:
            Fo, Co = E[(E.rule == rule) & (E.group == "FORCED")], E[(E.rule == rule) & (E.group == "CONTROL")]
            R = {"FORCED": {f"{H}d": ev_stats(Fo, f"net_{H}d") for H in HOLDS}, "CONTROL": {f"{H}d": ev_stats(Co, f"net_{H}d") for H in HOLDS},
                 "FORCED_unhedged_3d": ev_stats(Fo, "unhedged_3d"), "CONTROL_unhedged_3d": ev_stats(Co, "unhedged_3d"),
                 "forced_minus_control_3d": welch(Fo, Co, "net_3d")}
            if rule == "main":
                R["by_forced_coins_that_day"] = {lab: ev_stats(Fo[m], "net_3d") for lab, m in (("1", Fo.forced_coins_that_day == 1),
                                                 ("2-4", Fo.forced_coins_that_day.between(2, 4)), ("5+", Fo.forced_coins_that_day >= 5))}
                if v["half"]:
                    h = pd.Timestamp(v["half"]); R["halves_3d"] = {"first": ev_stats(Fo[Fo.day < h], "net_3d"), "second": ev_stats(Fo[Fo.day >= h], "net_3d")}
                R["book_3d"] = book(D, Fo, a, b)
            V["rules"][rule] = R
            f3, c3 = R["FORCED"]["3d"], R["CONTROL"]["3d"]
            log(f"{venue} {rule}: FORCED 3d {f3.get('events')} events / {f3.get('days')} days, mean {f3.get('mean_bps')} bps, day-mean {f3.get('day_mean_bps')} t {f3.get('t_days')} "
                f"win {f3.get('win')} best3 {f3.get('best3_days_share')} | 1d {R['FORCED']['1d'].get('day_mean_bps')} 5d {R['FORCED']['5d'].get('day_mean_bps')} | "
                f"CONTROL 3d {c3.get('events')} events day-mean {c3.get('day_mean_bps')} t {c3.get('t_days')} | diff {R['forced_minus_control_3d']} | "
                f"unhedged {R['FORCED_unhedged_3d'].get('day_mean_bps')} ({time.time() - t0:.0f}s)")
        m = V["rules"]["main"]; bc = "; ".join(k + ": " + str(x.get("day_mean_bps")) + " bps, t " + str(x.get("t_days")) + ", n " + str(x.get("events")) for k, x in m["by_forced_coins_that_day"].items())
        log(f"{venue} main by coins that day: {bc}")
        log(f"{venue} main book: {m['book_3d']} halves: {m.get('halves_3d')}")
        res["venues"][venue] = V
    bn, hl = res["venues"]["binance"]["rules"]["main"], res["venues"]["hyperliquid"]["rules"]["main"]
    f, d, hv = bn["FORCED"]["3d"], bn["forced_minus_control_3d"] or {}, bn.get("halves_3d", {})
    res["verdict"] = {"binance_forced_t_ge_2": bool((f.get("day_mean_bps") or 0) > 0 and (f.get("t_days") or 0) >= 2),
                      "beats_control_t_ge_2": bool((d.get("diff_bps") or 0) > 0 and (d.get("t") or 0) >= 2),
                      "both_halves_positive": bool(all((x.get("day_mean_bps") or 0) > 0 for x in hv.values()) and len(hv) == 2),
                      "hyperliquid_positive": bool((hl["FORCED"]["3d"].get("day_mean_bps") or 0) > 0)}
    res["verdict"]["works"] = bool(all(res["verdict"].values()))
    pd.concat(allE).to_csv(os.path.join(out, "forced_events.csv"), index=False); json.dump(res, open(os.path.join(out, "forced.json"), "w"), indent=1, default=str)
    log(f"FORCED DONE: {res['verdict']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        os.makedirs(os.path.expanduser(sys.argv[3]), exist_ok=True); run(sys.argv[2], os.path.expanduser(sys.argv[3]))
