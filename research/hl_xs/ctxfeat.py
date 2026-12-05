"""Hyperliquid asset-context program: do open interest, premium/funding and spread (from the Hyperliquid S3 archive,
1-minute snapshots condensed to hourly bars in ~/hl-archive/hourly) improve model C on Hyperliquid?

Development: Hyperliquid 2024-10-01 .. 2026-01-01 (the council's development window). Model C's pooled setup:
LightGBM (current settings, 3 seeds), training on Binance rows plus Hyperliquid rows before each block (purge 19 bars),
refit every 30 days, rows on every 3rd bar. The new inputs exist only for Hyperliquid rows (missing on Binance rows;
LightGBM learns where missing values go). Confirmation, once, for an adopted variant: Hyperliquid 2026-01-01 ..
2026-09-14 (the archive's daily files are cut short after that).

  python3 ctxfeat.py protocol
  python3 ctxfeat.py prep             # inputs aligned to the Hyperliquid rows; checks the time convention
  python3 ctxfeat.py fit NAME         # O0_current | O1_oi | O2_premium_funding | O3_spread | O4_all
  python3 ctxfeat.py evaldev
  python3 ctxfeat.py evalconfirm
"""
import gc, glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
import study as S, neutral as N, bpanel as B, blong as L, improve as I, sweep as SW

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/ctxfeat"
HOURLY = os.path.expanduser("~/hl-archive/hourly")
CTX = f"{B.BH}/rows_hl_ctx.npz"
HOUR = I.HOUR
CUR = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
           subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0)
SETUP = dict(target="y18", transform=None, purge=19, row_step=3)
DEV = (pd.Timestamp("2024-10-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC"))
CONF = (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-09-14", tz="UTC"))
GROUPS = {"oi": ["oi_chg_1d", "oi_chg_3d", "oi_chg_7d", "oi_turn"],
          "pf": ["prem_1d", "prem_chg", "fund_1d", "fund_7d"],
          "liq": ["spread_1d", "spread_chg"]}
VARIANTS = {"O0_current": [], "O1_oi": ["oi"], "O2_premium_funding": ["pf"], "O3_spread": ["liq"], "O4_all": ["oi", "pf", "liq"]}


def cols_for(groups):
    raw = [c for g in groups for c in GROUPS[g]]
    return raw + ["xr_" + c for c in raw]


# ------------------------------------------------------------------------------------------------ inputs
def hourly_wide():
    x = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HOURLY}/*.parquet"))], ignore_index=True)
    x = x.drop_duplicates(["bar", "coin"], keep="last")
    idx = pd.date_range(x["bar"].min(), x["bar"].max(), freq="h")
    W = {}
    for k in ("open_interest", "oi_usd", "day_ntl_vlm", "premium_mean", "funding", "spread_bps_mean", "mark_px"):
        W[k] = x.pivot(index="bar", columns="coin", values=k).reindex(idx).astype(float)
    return W


def features(W):
    """Wide hourly inputs; each at hour label T uses snapshots up to T only."""
    lo = np.log(W["open_interest"].where(W["open_interest"] > 0)).ffill(limit=3)
    F = {"oi_chg_1d": lo.diff(24), "oi_chg_3d": lo.diff(72), "oi_chg_7d": lo.diff(168),
         "oi_turn": np.log((W["oi_usd"] / W["day_ntl_vlm"]).where(W["day_ntl_vlm"] > 0))}
    pm = W["premium_mean"]
    F["prem_1d"] = pm.rolling(24, min_periods=12).mean()
    F["prem_chg"] = F["prem_1d"] - pm.rolling(168, min_periods=84).mean()
    fu = W["funding"]
    F["fund_1d"] = fu.rolling(24, min_periods=12).mean() * 8760
    F["fund_7d"] = fu.rolling(168, min_periods=84).mean() * 8760
    sp = W["spread_bps_mean"].where(W["spread_bps_mean"] > 0)
    F["spread_1d"] = np.log(sp.rolling(24, min_periods=12).mean())
    F["spread_chg"] = F["spread_1d"] - np.log(sp.rolling(168, min_periods=84).mean())
    return F


def cmd_prep():
    rh = I.load(I.RH2)
    W = hourly_wide()
    # time convention: a row's close is known at its bar's end; find which label matches the panel's close
    Ph = S.Panel("native", "4h")
    col = {a: i for i, a in enumerate(Ph.assets)}; mk = W["mark_px"]
    best = None
    for off in (0, 4):
        d = []
        for a in [c for c in ("ETH", "SOL", "DOGE", "AVAX", "LINK") if c in col and c in mk.columns]:
            c = Ph.close[a].dropna(); c = c[(c.index >= DEV[0]) & (c.index < DEV[1])]
            m = mk[a].reindex(c.index + pd.Timedelta(hours=off))
            d.append(np.nanmedian(np.abs(np.log(c.values / m.values))))
        e = float(np.nanmedian(d)); print(f"label offset +{off}h: median |log(close / mark)| = {e:.5f}", flush=True)
        if best is None or e < best[1]:
            best = (off, e)
    off = best[0]; print("using offset", off, "h", flush=True)
    del Ph; gc.collect()
    F = features(W)
    lab = pd.to_datetime(rh["t"], utc=True) + pd.Timedelta(hours=off)
    names = [c for g in GROUPS.values() for c in g]
    X = np.full((len(lab), 2 * len(names)), np.nan, np.float32)
    for j, n in enumerate(names):
        f = F[n]
        ti = f.index.get_indexer(lab); ci = f.columns.get_indexer(rh["sym"])
        ok = (ti >= 0) & (ci >= 0)
        v = f.to_numpy(np.float64); X[ok, j] = v[ti[ok], ci[ok]]
    X[~np.isfinite(X)] = np.nan
    df = pd.DataFrame(X[:, :len(names)]); df["t"] = rh["t"]
    X[:, len(names):] = (df.groupby("t").rank(pct=True).to_numpy() - 0.5).astype(np.float32)   # rank among the bar's rows
    allnames = names + ["xr_" + n for n in names]
    I.save(CTX, {"X": X, "names": np.array(allnames), "offset_h": np.array([off])})
    dev = (rh["t"] >= DEV[0].value) & (rh["t"] < DEV[1].value); conf = (rh["t"] >= CONF[0].value) & (rh["t"] < CONF[1].value)
    print("rows", X.shape, "| coins matched", round(float(np.isin(rh["sym"], W["mark_px"].columns).mean()), 3), flush=True)
    for j, n in enumerate(names):
        print(f"  {n:12s} coverage dev {np.isfinite(X[dev, j]).mean():.3f} conf {np.isfinite(X[conf, j]).mean():.3f}", flush=True)


# ------------------------------------------------------------------------------------------------ fitting
def design(name):
    rb, rh, cx = I.load(I.RV2), I.load(I.RH2), I.load(CTX)
    allnames = list(cx["names"]); want = cols_for(VARIANTS[name])
    j = [allnames.index(c) for c in want]
    Xb = np.hstack([rb["X"][:, :64], np.full((len(rb["t"]), len(j)), np.nan, np.float32)]).astype(np.float32)
    Xh = np.hstack([rh["X"][:, :64], cx["X"][:, j]]).astype(np.float32)
    return rb, rh, Xb, Xh


def cmd_fit(name):
    os.makedirs(OUT, exist_ok=True)
    rb, rh, Xb, Xh = design(name)
    X = np.vstack([Xb, Xh]); t = np.concatenate([rb["t"], rh["t"]])
    y = np.concatenate([SW.target(rb, SETUP), SW.target(rh, SETUP)])
    te_all = (rh["t"] >= DEV[0].value) & (rh["t"] < CONF[1].value)
    sub = ((t // (4 * HOUR)) % SETUP["row_step"] == 0) & np.isfinite(y)
    purge = SETUP["purge"] * 4 * HOUR
    pred = np.full(len(rh["t"]), np.nan)
    lp = dict(CUR, subsample_freq=1, verbose=-1, n_jobs=1)
    t0 = time.time()
    blocks = L.blocks_from(DEV[0].value, CONF[1].value, 30)
    for k, (s, e) in enumerate(blocks):
        tr = sub & (t <= s - purge)
        te = te_all & (rh["t"] >= s) & (rh["t"] < e)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        pred[te] = np.mean([lgb.LGBMRegressor(random_state=sd, **lp).fit(X[tr], y[tr]).predict(Xh[te]) for sd in range(3)], axis=0)
        print(f"  block {k + 1}/{len(blocks)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())} test {int(te.sum())}", flush=True)
    I.save(f"{OUT}/p_{name}.npz", {"t": rh["t"][te_all], "sym": rh["sym"][te_all], "pred": pred[te_all]})
    print(name, "done", X.shape[1], "inputs", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------ read-outs
def evaluate(window, segs, names):
    P = N.extend(S.Panel("native", "4h"))
    Fd, _ = N.load_funding(P); _, resx2 = N.targets2(P, 18)
    a0 = int(P.idx.searchsorted(window[0])); a1 = int(P.idx.searchsorted(window[1]))
    bars = list(range(a0, a1 - 18, 18)); idx = P.idx[a0 + 18:a1]
    from scipy.stats import rankdata
    wide = {}
    for n in names:
        z = np.load(f"{OUT}/p_{n}.npz", allow_pickle=False); wide[n] = L.to_wide(P, z["t"], z["sym"], z["pred"])

    def icb(Sg):
        o = []
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)

    def seg(nf):
        s = pd.Series(nf, index=idx[:len(nf)])
        return {k: round(float(s.loc[a:z].sum() * 100), 1) for k, (a, z) in segs.items()}

    out, ref = {}, {}
    ic0 = icb(N.bucket_demean(P, wide["O0_current"]))
    for n, raw in wide.items():
        Sg = N.bucket_demean(P, raw); x = icb(Sg); d = x - ic0
        r = {"ic": float(np.nanmean(x)), "ic_t": float(np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum())),
             "dIC": float(np.nanmean(d)), "dIC_t": float(np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())) if n != "O0_current" else 0.0}
        for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
            st, nf = L.book_stats(P, Wt, a0, a1, Fd)
            r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"] = float(st["net"]), float(st["sharpe"]), float(st["maxdd"])
            r[f"{bn}_segments"] = seg(nf)
            if n == "O0_current":
                ref[bn] = nf
            else:
                dd = N.day(nf, b=6) - N.day(ref[bn], b=6)
                r[f"{bn}_d_net"] = float(dd.mean() * 365 * 100); r[f"{bn}_d_t"] = float(dd.mean() / dd.std() * np.sqrt(len(dd)))
        out[n] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        print(n, json.dumps(out[n]), flush=True)
    return out


def cmd_evaldev():
    segs = {"2024 Q4": ("2024-10-01", "2025-01-01"), "2025 H1": ("2025-01-01", "2025-07-01"), "2025 H2": ("2025-07-01", "2026-01-01")}
    out = evaluate(DEV, segs, list(VARIANTS))
    o0 = out["O0_current"]; ok = {}
    for v in VARIANTS:
        if v == "O0_current":
            continue
        o = out[v]
        ok[v] = bool(o["dIC_t"] >= 2.0 and o["top5_net"] >= o0["top5_net"] and o["neutral_net"] >= o0["neutral_net"])
    passed = [v for v in ok if ok[v]]
    out["passes"] = ok; out["adopted"] = max(passed, key=lambda v: out[v]["top5_net"]) if passed else None
    print("DECISION", ok, "adopted:", out["adopted"], flush=True)
    json.dump(out, open(f"{HERE}/out/results_ctxfeat_dev.json", "w"), indent=1)


def cmd_evalconfirm():
    v = json.load(open(f"{HERE}/out/results_ctxfeat_dev.json"))["adopted"]
    if v is None:
        print("nothing adopted; no confirmation"); return
    segs = {"2026 Q1": ("2026-01-01", "2026-04-01"), "2026 Q2": ("2026-04-01", "2026-07-01"), "2026 Q3": ("2026-07-01", "2026-09-14")}
    out = evaluate(CONF, segs, ["O0_current", v])
    out["adopted"] = v
    out["adopt"] = {bn: bool(out[v][f"{bn}_net"] > out["O0_current"][f"{bn}_net"]) for bn in ("top5", "neutral")}
    print("ADOPT", out["adopt"], flush=True)
    json.dump(out, open(f"{HERE}/out/results_ctxfeat_confirm.json", "w"), indent=1)


def cmd_protocol():
    os.makedirs(OUT, exist_ok=True)
    p = f"{HERE}/out/ctxfeat_protocol.json"
    assert not os.path.exists(p), "protocol already frozen"
    json.dump({
        "frozen_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + ", before any fit of this program",
        "question": "do Hyperliquid open interest, premium/funding and spread inputs improve model C on Hyperliquid?",
        "development": "Hyperliquid 2024-10-01 to 2026-01-01; model C pooled setup (Binance rows + Hyperliquid rows before each block, purge 19 bars, refit every 30 days, rows on every 3rd bar, 3 seeds, current LightGBM settings); new inputs missing on Binance rows",
        "inputs": {"oi": "log change of open interest (coins) over 1, 3, 7 days; log(open interest in dollars / 24h volume)",
                   "pf": "mean premium over 1 day and its change vs 7 days; mean funding over 1 and 7 days (annualised)",
                   "liq": "log mean impact spread over 1 day and its change vs 7 days",
                   "ranks": "each also as a percentile rank among the bar's rows",
                   "timing": "each input at a bar uses archive snapshots up to the time the bar's close is known (offset checked against the panel's closes)"},
        "variants": {k: v for k, v in VARIANTS.items()},
        "metrics": "bucket-neutral rank IC on non-overlapping 72h bars (paired vs O0); top-5 and neutral books net of research costs (7.5 bps/side) and actual funding, 72h staggered; net by segment",
        "decision": "a variant passes if the paired IC gain vs O0 has t >= 2, top-5 net >= O0 and neutral net >= O0; adopted = the passing variant with the highest top-5 net; none -> model C stays",
        "confirmation": "once, only for the adopted variant: Hyperliquid 2026-01-01 to 2026-09-14 (complete archive days), same walk-forward; adopt for a book if its net beats O0's there; nothing changed after seeing it",
    }, open(p, "w"), indent=1)
    print("frozen", p)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fit":
        cmd_fit(sys.argv[2])
    else:
        {"protocol": cmd_protocol, "prep": cmd_prep, "evaldev": cmd_evaldev, "evalconfirm": cmd_evalconfirm}[c]()
