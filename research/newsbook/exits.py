"""exits_protocol.json. Usage: exits.py EMBED_DIR"""
import os, sys, json
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; E = os.path.expanduser(sys.argv[1]); rsrc = open(f"{here}/reference.py").read().split("def show(")[0]; sys.argv = ["x", E, "/dev/null"]; exec(rsrc)
W_ = np.load(f"{E}/entry/compact_wf.npz"); R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ixr = np.flatnonzero((p0 >= W0) & (p0 < END) & np.isfinite(s0) & R0.asset.isin(names).to_numpy()); sc, cu = W_["score"][ixr], W_["cut"][ixr]
STRAT = {"news_market": np.where(np.abs(np.nan_to_num(sc)) >= np.nan_to_num(cu, nan=9e9), np.clip(np.nan_to_num(sc), -3, 3), 0), "news_jump": np.where(big, z, 0)}
VT = np.where(el, np.nan_to_num(np.array(VL[gi // 60], float)), 0); od = np.argsort(-VT, axis=1)[:, :20]; HM = np.zeros((T, nc), bool); np.put_along_axis(HM, od, True, axis=1); HM &= VT > 0
hr = np.zeros(T - 1); hf = np.zeros(T - 1); HP = np.zeros((T - 1, 241), np.float32)                     # basket return per bar and its minute path inside the bar
for t in range(T - 1):
    m = np.flatnonzero(HM[t]); m = m[np.isfinite(C[t, m]) & np.isfinite(C[t + 1, m])]
    if len(m): hr[t] = (C[t + 1, m] / C[t, m] - 1).mean(); hf[t] = FU[t, m].mean(); q = np.array(mid[gi[t]:gi[t] + 241, m], float) / C[t, m]; q[0] = 1; q[240] = C[t + 1, m] / C[t, m]; HP[t] = np.nanmean(pd.DataFrame(q).ffill().to_numpy(), axis=1) - 1
print("basket ready", flush=True); BAR = 240
def slices(z_, K=6):
    ix = np.flatnonzero((z_ != 0) & (i0 + K < T - 1)); n = np.zeros((T + 20, nc)); [np.add.at(n, (i0[ix] + j, ca[ix]), 1) for j in range(K)]; t = i0[ix][:, None] + np.arange(K); c = ca[ix]; S_ = z_[ix][:, None] / n[t, c[:, None]] * W[t, c[:, None]]; return ix, t, c, S_
def paths(t, c, K=6):
    n = len(c); P = np.full((n, K * BAR + 1), np.nan, np.float32); g0 = gi[t[:, 0]]
    for i in range(n): P[i] = mid[g0[i]:g0[i] + K * BAR + 1, c[i]]
    P[:, ::BAR][:, :K + 1] = C[np.c_[t, t[:, -1] + 1], c[:, None]]; seen = np.isfinite(P).mean(); return pd.DataFrame(P).ffill(axis=1).to_numpy(), seen
def exit_at(kind, a, b, mv):
    """First minute whose close breaks the level; -1 if none."""
    if kind == "stop": h = mv <= -a
    elif kind == "target": h = mv >= a
    elif kind == "trailing": h = np.maximum.accumulate(np.maximum(mv, 0), 1) - mv >= a
    elif kind == "stop+target": h = (mv <= -a) | (mv >= b)
    elif kind == "break-even": h = (np.maximum.accumulate(mv, 1) >= a) & (mv <= 0)
    h = h[:, :-2]; return np.where(h.any(1), h.argmax(1), -1)
def run(t, c, S_, P, ex, K=6):
    """Daily net of the book when slice i is closed at minute ex[i] + 1 (never for -1)."""
    n = len(c); x = np.where(ex >= 0, ex + 1, 10**9); bar_x = np.where(ex >= 0, x // BAR, 99); g = np.zeros(T - 1); cost = np.zeros(T - 1); pos_ = np.zeros((T + 1, nc)); held = np.zeros((T + 1, nc)); netx = np.zeros(T - 1)
    for j in range(K):
        on = bar_x >= j; full = bar_x > j; part = bar_x == j; tj = t[:, j]; s = S_[:, j]; r_c = P[:, (j + 1) * BAR] / P[:, j * BAR] - 1; np.add.at(pos_, (tj[on], c[on]), s[on]); np.add.at(held, (tj[full], c[full]), s[full]); np.add.at(g, tj[full], (s * (np.nan_to_num(r_c) - hr[tj]) - s * (FU[tj, c] - hf[tj]))[full])
        if part.any():
            i = np.flatnonzero(part); mi = x[i] - j * BAR; q = P[i, x[i]] / P[i, j * BAR] - 1; f = mi / BAR; np.add.at(g, tj[i], s[i] * (np.nan_to_num(q) - HP[tj[i], mi]) - s[i] * f * (FU[tj[i], c[i]] - hf[tj[i]])); m_ = gi[tj[i]] + mi; hsx = (np.array(ask[m_, c[i]], float) / np.array(bid[m_, c[i]], float) - 1) / 2; hsx = np.where(np.isfinite(hsx), np.minimum(hsx, .02), 25e-4); np.add.at(cost, tj[i], np.abs(s[i]) * (4.5e-4 + hsx + 5e-4)); np.add.at(netx, tj[i], s[i])
    pos_, held = pos_[:T], held[:T]; dl = np.abs(pos_ - np.vstack([np.zeros(nc), held[:-1] * (1 + r0)]))[:-1]; net = pos_.sum(1); nh = held.sum(1); dn = np.abs(net - np.r_[0, nh[:-1] * (1 + hr)])[:-1]; return day(g - cost - (dl * (4.5e-4 + hs[:-1])).sum(1) - 5e-4 * dn)
V = [("stop", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("target", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("trailing", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("stop+target", a, b) for a, b in ((1, 2), (1, 3), (1.5, 3), (2, 2))] + [("break-even", 1, None)]; lab = lambda v: f"{v[0]} {v[1]}" + (f"/{v[2]}" if v[2] else ""); dd = lambda v: round(float((np.cumsum(v / v.std() * .01) - np.maximum.accumulate(np.cumsum(v / v.std() * .01))).min() * 100 / 1.0), 1); tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); out = {}
for nm, z_ in STRAT.items():
    ix, t, c, S_ = slices(z_); P, seen = paths(t, c); sg = np.sign(z_[ix]); s24 = sv[t[:, 0], c] * 6 ** .5; ok = np.isfinite(s24) & (s24 > 0) & np.isfinite(P).all(1); ix, t, c, S_, P, sg, s24 = ix[ok], t[ok], c[ok], S_[ok], P[ok], sg[ok], s24[ok]; mv = sg[:, None] * (P / P[:, :1] - 1) / s24[:, None]; none = np.full(len(c), -1); base_ = run(t, c, S_, P, none); print(f"\n== {nm}: {len(c)} trades, minutes seen {seen:.2f}, one unit = {np.median(s24) * 100:.1f}% (median 24h volatility), base Sharpe {sh(base_)}", flush=True)
    H = np.ones((len(c), 6 * BAR + 1), np.float32)
    for j in range(6): H[:, j * BAR:(j + 1) * BAR + 1] = H[:, j * BAR:j * BAR + 1] * (1 + HP[t[:, j]])
    dy_ = gi[t[:, 0]] // 1440; w_ = np.abs(S_[:, 0]); why = {}
    for a in (-2, -1.5, -1, -.5, .5, 1, 1.5, 2, 3):
        e = exit_at("stop" if a < 0 else "target", abs(a), None, mv); i = np.flatnonzero(e >= 0); x = e[i] + 1; left = sg[i] * ((P[i, -1] / P[i, x] - 1) - (H[i, -1] / H[i, x] - 1)) * 1e4; g = pd.Series(left * w_[i]).groupby(dy_[i]).mean(); why[a] = {"share of trades": round(len(i) / len(c), 2), "still to come, bps": round(float(np.average(left, weights=w_[i])), 1), "t": round(N.I4.nwt(g.to_numpy(), 3), 2)}
    print("  after first touching a level:"); [print(f"    {a:+.1f}: {v}") for a, v in why.items()]; Dv = {"base (24h)": base_}
    for v in V: Dv[lab(v)] = run(t, c, S_, P, exit_at(v[0], v[1], v[2], mv))
    for K in (2, 3, 12, 18): i2, t2, c2, S2 = slices(z_, K); P2 = C[np.c_[t2, t2[:, -1] + 1], c2[:, None]]; ok = np.isfinite(P2).all(1); full = np.repeat(P2[ok], 1, axis=1); PP = np.full((ok.sum(), K * BAR + 1), 1, np.float32); PP[:, ::BAR] = full; Dv[f"hold {K * 4}h"] = run(t2[ok], c2[ok], S2[ok], PP, np.full(ok.sum(), -1), K); del PP
    tab = {k: {"sharpe": sh(v), "years": [sh(v[yr == y]) for y in (2024, 2025, 2026)], "vs base t": tt(v, base_) if k[0:4] != "base" else None, "worst fall at equal risk": dd(v), "exits": None} for k, v in Dv.items()}
    for v in V: tab[lab(v)]["exits"] = round(float((exit_at(v[0], v[1], v[2], mv) >= 0).mean()), 2)
    print(pd.DataFrame(tab).T.to_string(), flush=True); ks = list(Dv); M = np.stack([Dv[k] for k in ks]); left = np.zeros(M.shape[1]); ch = {}
    for y in (2024, 2025, 2026): q = yr == y; k = max(range(len(ks)), key=lambda i: M[i][~q].mean() / M[i][~q].std()); ch[y] = ks[k]; left[q] = M[k][q]
    bestall = ks[int(np.argmax([m.mean() / m.std() for m in M]))]; out[nm] = {"why": why, "table": tab, "chosen on the other years": ch, "left-out Sharpe": sh(left), "vs base t": tt(left, base_), "best on all years": bestall, "variants above base": f"{sum(tab[k]['sharpe'] > tab['base (24h)']['sharpe'] for k in ks[1:])} of {len(ks) - 1}"}; print("  chosen on the other years:", ch, "-> left-out Sharpe", sh(left), "against", sh(base_), "paired t", out[nm]["vs base t"], "| best on all years:", bestall, "|", out[nm]["variants above base"], "above the base", flush=True)

# ---- check sample: Binance 2021-23 on 4h highs and lows
src = open(f"{TX}/combo_test.py").read(); sys.argv = ["x", E]; ns = {"__name__": "chk", "__file__": f"{TX}/combo_test.py"}; exec(src.split('print("== PART 1')[0], ns); g_ = ns; G = np.load(f"{E}/entry_scores.npz"); yq, useq, pubq = g_["yr"], g_["use"], g_["pub"]; Rq = g_["R"]; YR = [2021, 2022, 2023, 2024, 2025, 2026]
cs = ["high", "low", "close", "quote_volume"]; q = pd.concat([pq.read_table(x, columns=["time", "instrument"] + cs).to_pandas() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet")) if os.path.basename(x) < "2024-02"]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); gr = np.arange(q.time.min(), q.time.max() + H4, H4); HI, LO, CB, QV = (q.pivot(index="time", columns="asset", values=c_).reindex(gr) for c_ in cs); elb = (QV.rolling(42, min_periods=42).mean() * 6 >= 1e6) & CB.notna(); rb = CB.pct_change(fill_method=None).clip(-.9, 3); mb = rb.where(elb.shift(1, fill_value=False)).mean(axis=1).to_numpy(); svb = rb.rolling(180, min_periods=36).std().to_numpy(); Wb = np.nan_to_num(np.minimum(.01 / svb, 2)); cb, hb, lb = CB.to_numpy(), HI.to_numpy(), LO.to_numpy(); ib = np.searchsorted(gr, pubq + 180 * 10**9); cc = CB.columns.get_indexer(Rq.asset); jt = G["joint_T"]; cutq = np.array([np.nanquantile(np.abs(jt[useq & (yq != Y)]), .8) for Y in YR]); Zc = {"news_market": np.where(np.abs(np.nan_to_num(jt)) >= cutq[np.clip(yq - 2021, 0, 5)], np.clip(np.nan_to_num(jt), -3, 3), 0), "news_jump": np.where(np.abs(g_["jump"]) >= 2, np.clip(g_["S"]["news"], -2, 2), 0)}; db = (gr[1:] - 1) // DAY; dsb = np.arange(pd.Timestamp("2021-01-01").value // DAY, pd.Timestamp("2024-01-01").value // DAY); print("\n== check sample, Binance 2021-23")
def chk(z_, v, K=6):
    ix = np.flatnonzero(useq & (yq <= 2023) & (z_ != 0) & (cc >= 0) & (ib + K < len(gr))); t, c = ib[ix], cc[ix]; sg = np.sign(z_[ix]); n = np.zeros((len(gr) + 20, cb.shape[1])); [np.add.at(n, (t + j, c), 1) for j in range(K)]; e0, s24 = cb[t, c], svb[t, c] * 6 ** .5; g = np.zeros(len(gr)); on = np.isfinite(e0) & np.isfinite(s24); peak = np.zeros(len(ix)); prev = np.zeros(len(ix)); a, b = (v[1], v[2]) if v else (None, None)
    for j in range(K):
        s = z_[ix] / n[t + j, c] * Wb[t + j, c]; p0_, p1_ = cb[t + j, c], cb[t + j + 1, c]; up = sg * (np.where(sg > 0, hb[t + j + 1, c], lb[t + j + 1, c]) / e0 - 1) / s24; dn = sg * (np.where(sg > 0, lb[t + j + 1, c], hb[t + j + 1, c]) / e0 - 1) / s24; lev = np.full(len(ix), np.nan)
        if v:
            k = v[0]
            if k in ("stop", "stop+target"): lev = np.where(dn <= -a, np.minimum(-a, prev), lev)
            if k == "trailing": lev = np.where(peak - dn >= a, np.minimum(peak - a, prev), lev)
            if k == "break-even": lev = np.where((peak >= a) & (dn <= 0), np.minimum(0, prev), lev)
            tg = a if k == "target" else b
            if k in ("target", "stop+target"): lev = np.where(np.isnan(lev) & (up >= tg), np.maximum(tg, prev), lev)
        hit = on & np.isfinite(lev); slip = 10e-4 if v and v[0] != "target" else 0; ret = np.where(hit, (e0 * (1 + sg * lev * s24)) / p0_ - 1, p1_ / p0_ - 1); ok = on & np.isfinite(ret); np.add.at(g, t[ok] + j + 1, (s * (ret - mb[t + j + 1]))[ok] - np.where(hit, np.abs(s) * slip, 0)[ok]); last = np.where(hit | (j == K - 1), 1, 0); np.add.at(g, t[ok] + j + 1, -(np.abs(s) * 15e-4 * ((j == 0) + last))[ok]); peak = np.maximum(peak, np.nan_to_num(up)); prev = np.nan_to_num(sg * (p1_ / e0 - 1) / s24); on = on & ~hit
    v_ = np.bincount(np.clip(db - dsb[0], 0, len(dsb)), g[1:] * ((db >= dsb[0]) & (db <= dsb[-1])), minlength=len(dsb) + 1)[:len(dsb)]; return v_
yb = pd.to_datetime(dsb * DAY).year
for nm, z_ in Zc.items():
    b0 = chk(z_, None); tb = {"base (24h)": {"sharpe": sh(b0), "years": [sh(b0[yb == Y]) for Y in (2021, 2022, 2023)]}}
    for v in V: x = chk(z_, v); tb[lab(v)] = {"sharpe": sh(x), "years": [sh(x[yb == Y]) for Y in (2021, 2022, 2023)], "vs base t": tt(x, b0)}
    for K in (2, 3, 12, 18): x = chk(z_, None, K); tb[f"hold {K * 4}h"] = {"sharpe": sh(x), "years": [sh(x[yb == Y]) for Y in (2021, 2022, 2023)], "vs base t": tt(x, b0)}
    print(nm); print(pd.DataFrame(tb).T.to_string(), flush=True); o = out[nm]; o["check"] = tb; k = o["best on all years"]; o["verdict"] = "ADOPT " + k if o["vs base t"] >= 1.65 and k != "base (24h)" and tb[k]["sharpe"] > tb["base (24h)"]["sharpe"] else "KEEP 24h"; print("  verdict", nm, o["verdict"])
json.dump(out, open(f"{E}/entry/exits.json", "w"), indent=1, default=str); print("EXITS DONE")
