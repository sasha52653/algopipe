"""Robustness of selling 60 minutes after an Upbit notice for 4 hours (seen in fade.py's report, so nothing here is a clean test except the December events). Usage: fade2.py TEXT_MORE_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); s = open(f"{here}/fade.py").read(); s0 = s.replace("os.path.dirname(os.path.abspath(__file__))", repr(here)); cut = s0.index('ev, last = [], {}; TK'); exec(s0[:cut]); Vv = pd.read_parquet(f"{O}/listings.parquet")
want = {(z, day(t + k)) for c, t in zip(Vv.c, Vv.t) for z in (sym.get(c), "BTCUSDT") if z for k in (0, 60 * MIN, 310 * MIN, 790 * MIN)}; miss = [w for w in want if not os.path.exists(f"{K}/{w[0]}-{w[1]}.parquet")]
with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); print("fetched", r.count(1), "missing", r.count(0))
e = (-(-Vv.t // MIN) * MIN).astype("int64")
for dl in (15, 60, 120, 240):
    for h in (4, 12): Vv[f"f{dl}_{h}"] = [-rel(c, i + dl * MIN, i + (dl + h * 60) * MIN) - 40 for c, i in zip(Vv.c, e)]
Vv["y"] = pd.to_datetime(Vv.t, unit="ms"); Vv["half"] = Vv.y.dt.year.astype(str) + "H" + ((Vv.y.dt.month > 6) + 1).astype(str); Vv["adv"] = [adv(c, t) for c, t in zip(Vv.c, Vv.t)]; Vv["dec"] = Vv.y >= "2026-11-28"; f = lambda q, k: st(q[k].to_numpy(), q.d.to_numpy()); P = lambda *a: print(*a, flush=True)
U = Vv[(Vv.g == "upbit")]; UH = U[U.hl]; P("\nBinance prices against BTC, 40 bps a trade. Upbit, coins on Hyperliquid:"); [P("   sell after", k[1:].split("_")[0], "min, hold", k.split("_")[1], "h", f(UH[~UH.dec], k)) for k in ("f15_4", "f60_4", "f120_4", "f240_4", "f60_12")]; P("  by half-year, 60 min 4h:", {h: (round(float(g.f60_4.mean())), round(float((g.f60_4 > 0).mean()), 2), len(g)) for h, g in UH[UH.f60_4.notna()].groupby("half")})
P("  December 2026 (not in the Hyperliquid prices above):"); [P("     ", str(r.y)[:16], r.c, "on HL" if r.hl else "not on HL", "jump by minute 3", round(r.pre180), "| sell after 15 min", round(r.f15_4) if np.isfinite(r.f15_4) else None, "| 60 min", round(r.f60_4) if np.isfinite(r.f60_4) else None, "| 60 min, 12h", round(r.f60_12) if np.isfinite(r.f60_12) else None) for r in U[U.dec].itertuples()]
P("Upbit, coins not on Hyperliquid:", f(U[~U.hl], "f60_4")); P("size of the jump by minute 3, coins on Hyperliquid:", {lab: f(UH[(UH.pre180 >= lo) & (UH.pre180 < hi)], "f60_4") for lab, lo, hi in (("under 5%", -1e9, 500), ("5-12%", 500, 1200), ("over 12%", 1200, 1e9))})
for g in ("bithumb", "us", "binance spot", "bybit", "okx", "binance alpha"): q = Vv[(Vv.g == g) & Vv.hl]; P(f"  {g}, on Hyperliquid, 60 min 4h:", f(q, "f60_4"))
rg = np.random.default_rng(0); o = []
for k in range(5): z = [(c, int(t + rg.integers(3, 40) * DAY)) for c, t in zip(UH.c, UH.t)]; o += [-rel(c, -(-t // MIN) * MIN + 60 * MIN, -(-t // MIN) * MIN + 300 * MIN) - 40 for c, t in z if os.path.exists(f"{K}/{sym[c]}-{day(t)}.parquet")]
P("same coins on other days that happen to be in the cache:", len(o), round(float(np.nanmean(o))) if o else None); print("FADE2 DONE")
