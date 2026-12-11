"""Two measurements on the account data, before any more cohorts:

1. PERSISTENCE. At each month start, accounts are ranked by a trailing statistic (24-hour mark-out per notional, and
   realised profit per notional), and their REALISED value over the following month is measured. If the worst-timed
   accounts of one month are not worse than average in the next, no rule that picks them can work.
2. HORIZON. For fills whose exact time and price are kept (an account's only fill in a coin in that hour), the price
   move after the trade, signed by the trade's direction, at 0 (against the mid at the fill), 1, 5, 15 minutes, 1, 4 and
   24 hours, from the minute price archive: where do the losers lose - in the first minutes, or over days?
Usage: persistence.py DAYS_DIR MINUTE_DIR OUT.json"""
import io, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cohorts as C

MIN_VOL = 1e4                                                                 # weighted daily notional to be ranked
HORIZONS = (0, 1, 5, 15, 60, 240, 1440)
FIRST, LAST = "20250901", "20260621"


def minute_prices(mdir: str, day: str):
    import lz4.frame
    f = os.path.join(mdir, f"{day}.csv.lz4")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())), usecols=["time", "coin", "mid_px", "mark_px"])
    d["m"] = ((pd.to_datetime(d["time"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(minutes=1)).astype(np.int64)
    d["px"] = d["mid_px"].where(d["mid_px"] > 0, d["mark_px"])
    return d.pivot_table(index="m", columns="coin", values="px", aggfunc="last")


def groups(s: pd.DataFrame) -> dict:
    act = s["vol60"] >= MIN_VOL; me = s["mark_edge"]
    lo, hi = me[act].quantile(0.1), me[act].quantile(0.9)
    return {"worst timing (bottom tenth)": act & (me <= lo), "best timing (top tenth)": act & (me >= hi),
            "middle": act & (me > lo) & (me < hi), "chronically liquidated": s["liq60"] > 1e5, "new (10 days)": s["age"] <= 10,
            "small takers": (s["gross"] < 1e4) & (s["taker"] > 0.9) & (s["vol60"] > 100), "makers": (s["taker"] < 0.2) & (s["vol60"] > 1e5),
            "realised losers (bottom tenth by edge)": act & (s["edge"] <= s["edge"][act].quantile(0.1))}


def main(days_dir, mdir, out):
    snaps = {}; sample = {}

    def on_day(day, st, s):
        if not FIRST <= day < LAST:
            return
        nu = len(st.users)
        if day[6:] == "01":
            snaps[day] = {"mark_edge": s["mark_edge"].copy(), "edge": s["edge"].copy(), "vol60": s["vol60"].copy(), "taker": s["taker"].copy(),
                          "cum_mark": st.cum_mark[:nu].copy(), "cum_mvol": st.cum_mvol[:nu].copy(), "pnl_all": st.pnl_all[:nu].copy(), "cum_vol": st.cum_vol[:nu].copy()}
        if pd.Timestamp(day).dayofweek == 2:                                  # Wednesdays: the horizon sample
            names = sorted(st.users, key=st.users.get)
            df = pd.DataFrame({k: s[k] for k in ("mark_edge", "edge", "vol60", "taker", "liq60", "gross", "age")}, index=names)
            sample[day] = df[s["_known"] & (s["idle"] <= 60)]
    C.run(days_dir, None, [], to=LAST, on_day=on_day, log=lambda m: None)
    print("replay done:", len(snaps), "month starts,", len(sample), "sample days", flush=True)
    res = {"persistence": {}, "horizon": {}}
    # ---- 1. persistence, month to month
    months = sorted(snaps)
    for stat, cnum, cden in (("mark_edge", "cum_mark", "cum_mvol"), ("edge", "pnl_all", "cum_vol")):
        rows, corr = [], []
        for a, b in zip(months[:-1], months[1:]):
            A, B = snaps[a], snaps[b]; n = len(A["vol60"])
            num = B[cnum][:n] - A[cnum]; den = B[cden][:n] - A[cden]
            ok = (A["vol60"] >= MIN_VOL) & np.isfinite(A[stat]) & (den > 30 * MIN_VOL * 0.2)      # ranked before, and active after
            if ok.sum() < 500:
                continue
            past = A[stat][ok]; nxt = num[ok] / den[ok] * 1e4; w = den[ok]
            corr.append(float(pd.Series(past).corr(pd.Series(nxt), method="spearman")))
            dec = pd.qcut(pd.Series(past).rank(method="first"), 10, labels=False)
            rows.append(pd.DataFrame({"dec": dec.to_numpy(), "past": past, "next": nxt, "w": w, "num": num[ok]}))
        if not rows:
            continue
        d = pd.concat(rows); g = d.groupby("dec")
        res["persistence"][stat] = {"months": len(rows), "accounts_per_month": int(len(d) / len(rows)), "rank_correlation": round(float(np.mean(corr)), 3),
                                    "rank_correlation_by_month": [round(c, 3) for c in corr],
                                    "by_past_tenth": [{"tenth": int(k) + 1, "past_median_bps": round(float(x["past"].median()), 1), "next_median_bps": round(float(x["next"].median()), 1),
                                                       "next_weighted_bps": round(float(x["num"].sum() / x["w"].sum() * 1e4), 2), "share_next_positive": round(float((x["next"] > 0).mean()), 3)}
                                                      for k, x in g]}
    # ---- 2. the horizon of the loss
    acc = {}
    for day in sorted(sample):
        nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
        p0, p1 = minute_prices(mdir, day), minute_prices(mdir, nxt)
        f = os.path.join(days_dir, f"{day}.parquet")
        if p0 is None or p1 is None or not os.path.exists(f):
            continue
        px = pd.concat([p0, p1]).sort_index(); px = px[~px.index.duplicated()]
        d = pd.read_parquet(f, columns=["user", "coin", "t1", "pos0", "pos1", "notional", "taker", "n", "px"])
        d = d[(d["n"] == 1) & (d["notional"] > 0) & ~d["coin"].astype(str).str.startswith("#")]
        d = d[d["coin"].astype(str).isin(px.columns)]
        st = sample[day]
        sgn = np.sign(d["pos1"] - d["pos0"]).to_numpy(); m0 = (d["t1"].to_numpy() // 60000).astype(np.int64)
        ci = px.columns.get_indexer(d["coin"].astype(str)); P = px.to_numpy(); mi = px.index.to_numpy()
        fill = d["px"].to_numpy(float); mk = {}
        for h in HORIZONS:
            r = np.searchsorted(mi, m0 + h + (1 if h else 0))                 # the first snapshot after t + h (h = 0: the snapshot of the fill's minute)
            r0 = np.searchsorted(mi, m0) if h == 0 else r
            ok = r0 < len(mi)
            v = np.full(len(d), np.nan); v[ok] = P[np.minimum(r0, len(mi) - 1)[ok], ci[ok]]
            mk[h] = sgn * (v / fill - 1) * 1e4
        M = pd.DataFrame(mk, index=d.index); M["w"] = d["notional"].to_numpy(); M["taker"] = (d["taker"].to_numpy() > 0.5 * d["notional"].to_numpy())
        M = M[np.isfinite(M[list(HORIZONS)]).all(axis=1) & (M[list(HORIZONS)].abs() < 3000).all(axis=1)]
        G = pd.DataFrame(groups(st)); flags = G.reindex(d.loc[M.index, "user"].astype(str).to_numpy()).fillna(False).to_numpy(bool)   # a hashed lookup per fill
        print(day, len(M), "single fills", flush=True)
        for gi, g in enumerate(G.columns):
            sel = M[flags[:, gi]]
            for side, x in (("taker", sel[sel["taker"]]), ("maker", sel[~sel["taker"]])):
                a = acc.setdefault((g, side), {"n": 0, "w": 0.0, **{h: 0.0 for h in HORIZONS}, **{f"e{h}": 0.0 for h in HORIZONS}})
                a["n"] += len(x); a["w"] += float(x["w"].sum())
                for h in HORIZONS:
                    a[h] += float((x[h] * x["w"]).sum()); a[f"e{h}"] += float(x[h].sum())
    for (g, side), a in acc.items():
        if a["n"] >= 500:
            res["horizon"].setdefault(g, {})[side] = {"fills": a["n"], "notional_musd": round(a["w"] / 1e6, 1),
                                                      "weighted_bps": {str(h): round(a[h] / a["w"], 1) for h in HORIZONS},
                                                      "mean_bps": {str(h): round(a[f"e{h}"] / a["n"], 1) for h in HORIZONS}}
    res["sample_days"] = len(sample)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
