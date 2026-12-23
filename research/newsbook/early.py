"""early_protocol.json. Usage: early.py prep EMBED_DIR | early.py fit EMBED_DIR MINUTES | early.py eval EMBED_DIR"""
import os, sys, json, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); ARG = sys.argv[3:]; DS = (5, 15, 30, 60); OUT = f"{E}/early"; os.makedirs(OUT, exist_ok=True); T00 = time.time(); import feat as X_


def rows_():
    """Rows, embeddings, jump, present target and the net (combo_prep.py up to its first score)."""
    s = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); return ((p - m) / s, [np.mean"); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s.split("S = {k: np.full(")[0], globals())


def prep():
    rows_(); n = len(R); OFF = sorted({-5, 3} | {d + k for d in DS for k in (0, 1)}); PX, BX = {o: np.full(n, np.nan) for o in OFF}, {o: np.full(n, np.nan) for o in OFF}; VS = {d: np.zeros((n, 4)) for d in DS}; tm = np.stack([pm + o * MIN for o in OFF]); days = np.unique(tm // DAY); cs = ["close", "quote_volume", "volume", "taker_buy_volume"]
    for d0 in days:
        f = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(d0 * DAY):%Y-%m-%d}.parquet"
        if not os.path.exists(f): continue
        q = pq.read_table(f, columns=["time", "instrument"] + cs, read_dictionary=["instrument"]).unify_dictionaries(); c = q.column("instrument").combine_chunks(); c = c.chunk(0) if hasattr(c, "num_chunks") else c; nm = [asset_of(i, {}) for i in c.dictionary.to_pylist()]; un = {x: i for i, x in enumerate(dict.fromkeys(nm))}; g_ = np.array([un[x] for x in nm])[c.indices.to_numpy()]; m = (q.column("time").to_numpy().astype(np.int64) - d0 * DAY) // MIN; M = np.full((4, 1440, len(un)), np.nan)      # a bar is stamped at its end: close at m is the price at minute m
        for k, x in enumerate(cs): M[k][m, g_] = q.column(x).to_numpy()
        ci_ = np.array([un.get(x, -1) for x in a])
        for k, o in enumerate(OFF):
            w = np.flatnonzero((tm[k] // DAY == d0)); mi = (tm[k][w] - d0 * DAY) // MIN; j = ci_[w]; PX[o][w] = np.where(j >= 0, M[0][mi, np.maximum(j, 0)], np.nan); BX[o][w] = M[0][mi, un["BTC"]]
        cum = np.concatenate([np.zeros((4, 1, len(un))), np.cumsum(np.nan_to_num(np.stack([M[1], M[2], M[3], np.isfinite(M[1]).astype(float)])), 1)], 1)
        for d in DS:                                                       # bars ending after post + 3 minutes and at or before E
            lo, hi = (pm + 3 * MIN - d0 * DAY) // MIN + 1, (pm + d * MIN - d0 * DAY) // MIN; w = np.flatnonzero((hi >= 0) & (lo <= 1439) & (ci_ >= 0)); VS[d][w] += (cum[:, np.minimum(hi[w], 1439) + 1, ci_[w]] - cum[:, np.maximum(lo[w], 0), ci_[w]]).T
    b0 = pd.concat([pq.read_table(x, columns=["instrument"]).to_pandas().drop_duplicates() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); b0 = b0[~b0.instrument.str.contains("BUSD|USDC$|_")].drop_duplicates("instrument", keep="last"); sym = {asset_of(i, {}): i.split(":")[2] for i in b0.instrument}; dsn = lambda t_: f"{pd.Timestamp(t_):%Y-%m-%d}"
    def fill(ix, s_, dst):
        fs = [f"{K}/{s_}-{z}.parquet" for z in sorted({dsn(x) for x in tm[:, ix].ravel()})]; fs = [f for f in fs if os.path.exists(f)]
        if not fs: return
        k = pd.concat([pd.read_parquet(f, columns=["time", "open"]) for f in fs]).drop_duplicates("time"); se = pd.Series(k.open.to_numpy(float), index=k.time.astype("datetime64[ns]").astype("int64"))      # a cached kline is stamped at its start: open at m is the price at minute m
        for z, o in enumerate(OFF): v = se.reindex(tm[z, ix]).to_numpy(); dst[o][ix] = np.where(np.isfinite(dst[o][ix]), dst[o][ix], v)
    ms = np.flatnonzero(~np.isfinite(sum(PX.values()))); [fill(i.to_numpy(), s_, PX) for s_, i in pd.Series(ms).groupby([sym[a[i]] for i in ms])]; fill(np.flatnonzero(~np.isfinite(sum(BX.values()))), "BTCUSDT", BX)
    for d in DS: PX[d + 1] = np.where(np.isfinite(PX[d + 1]), PX[d + 1], PX[d]); BX[d + 1] = np.where(np.isfinite(BX[d + 1]), BX[d + 1], BX[d])
    print("minute prices ready", {o: round(float(np.isfinite(PX[o] + BX[o])[use].mean()), 3) for o in OFF}, round(time.time() - T00), "s", flush=True)
    cs = ["high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades"]; q = pd.concat([pq.read_table(f, columns=["time", "instrument"] + cs).to_pandas() for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); gr = np.arange(q.time.min(), q.time.max() + H4, H4); PF = {c: q.pivot(index="time", columns="asset", values=c).reindex(gr) for c in cs}; Fb, sig, adv_, _ = X_.bars(PF); cj = PF["close"].columns.get_indexer(a); CB = PF["close"].to_numpy(); btcj = PF["close"].columns.get_loc("BTC"); aM, sM = adv_.to_numpy(), sig.to_numpy()
    ns = lambda t_: t_.to_numpy() if t_.dtype == np.int64 else pd.to_datetime(t_, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy(); need = set(a)
    def load(pat, cols):
        o = []
        for f in sorted(glob.glob(f"{N.RAW}/{pat}/*.parquet")): z = pq.read_table(f, columns=["time", "instrument"] + cols).to_pandas(); am = {i: asset_of(i, {}) for i in z.instrument.unique() if not any(w in i for w in ("BUSD", "_")) and not i.endswith("USDC")}; z["asset"] = z.instrument.map(am); z = z[z.asset.isin(need)]; z["time"] = ns(z.time); z[cols] = z[cols].astype(np.float32); o.append(z[["time", "asset"] + cols])
        z = pd.concat(o).drop_duplicates(["time", "asset"]).sort_values("time"); return {k: v for k, v in z.groupby("asset")}
    FU, PR, PO = load("binance_archive/funding/-", ["rate"]), load("binance_archive/premium/4h", ["close"]), load("binance_vision/positioning/-", ["oi", "oi_usd", "ls_accounts"]); em = (np.array([], np.int64),) + (np.array([]),) * 3; bpost = (pub // H4) * H4; W0_ = pd.read_parquet(f"{E}/entry_state.parquet"); v8, i8 = W0_.vol8.to_numpy(float), W0_.imb8.to_numpy(float); rg = np.random.default_rng(0)
    def inputs(d, ix, cut=None):
        """Inputs of rows ix at E = pm + d minutes. cut: the largest time any source may show (for the poisoned-future check), per row."""
        Em = pm[ix] + d * MIN; b = Em // H4 * H4; ti = np.searchsorted(gr, b); c = cj[ix]; FA = X_.pick(Fb, ti, c); D_ = np.full((len(ix), len(X_.DERIV)), np.nan); aT = aM[ti, c]
        for s_, k in pd.Series(np.arange(len(ix))).groupby(a[ix]):
            k = k.to_numpy(); fu = (FU[s_].time.to_numpy(), FU[s_].rate.to_numpy(float)) if s_ in FU else em[:2]; pr = (PR[s_].time.to_numpy(), PR[s_].close.to_numpy(float)) if s_ in PR else em[:2]; po = (PO[s_].time.to_numpy(), *(PO[s_][x].to_numpy(float) for x in ("oi", "oi_usd", "ls_accounts"))) if s_ in PO else em
            if cut is None: D_[k] = X_.deriv(Em[k], bpost[ix][k], aT[k], fu, pr, po).to_numpy()
            else:
                for i in k: g = lambda s0, lim: tuple(np.where(s0[0] > lim, 1e3 * rg.standard_normal(len(s0[0])), v) if j else v for j, v in enumerate(s0)); D_[i:i + 1] = X_.deriv(Em[i:i + 1], bpost[ix][i:i + 1], aT[i:i + 1], g(fu, Em[i] + MIN), g(pr, Em[i]), g(po, Em[i] - 5 * MIN)).to_numpy()
        W = X_.post(pub[ix], Em, vol[ix], np.stack([PX[-5][ix], PX[3][ix], PX[d][ix]]), np.stack([BX[-5][ix], BX[3][ix], BX[d][ix]]), v8[ix], i8[ix]); gm = (Em - b) / H4; s4, sb = sM[ti, c], sM[ti, btcj]; mv = (PX[d][ix] / CB[ti, c] - 1); mb = BX[d][ix] / CB[ti, btcj] - 1; sq = np.maximum(gm, 1 / 240) ** .5; v = VS[d][ix]; full = v[:, 3] >= d - 3
        G = pd.DataFrame({"gap_move": np.clip((mv - mb) / (s4 * sq), -8, 8), "gap_abs": np.abs(np.clip((mv - mb) / (s4 * sq), -8, 8)), "gap_btc": np.clip(mb / (sb * sq), -8, 8), "gap_time": gm, "volS": np.where(full, np.log((v[:, 0] + 1) / (aT * (d - 3) / 1440 + 1)), np.nan), "imbS": np.where(full & (v[:, 1] > 0), 2 * v[:, 2] / np.where(v[:, 1] > 0, v[:, 1], 1) - 1, np.nan)}); return pd.concat([FA.reset_index(drop=True), pd.DataFrame(D_, columns=X_.DERIV), W.reset_index(drop=True), G], axis=1)
    y_grid = np.full((len(gr), len(PF["close"].columns)), np.nan); fwd = np.clip(CB[6:] / CB[:-6] - 1, -.9, 3); elg = (aM[:-6] >= 1e6) & np.isfinite(CB[:-6]); y_grid[:-6] = fwd - np.nanmean(np.where(elg, fwd, np.nan), axis=1)[:, None]
    for d in DS:
        F_ = inputs(d, np.arange(n)); Em = pm + d * MIN; Td = -(-Em // H4) * H4; ti = np.minimum(np.searchsorted(gr, Td), len(gr) - 1); leg = (CB[ti, cj] / PX[d + 1] - 1) - (CB[ti, btcj] / BX[d + 1] - 1); leg = np.where(Td == Em, 0, leg); y_ = np.clip((leg + y_grid[ti, cj]) / (vol * 6 ** .5), -4, 4); b = Em // H4 * H4; ratio = PX[d + 1] / CB[np.searchsorted(gr, b), cj]; F_.to_parquet(f"{OUT}/f{d}.parquet"); np.savez(f"{OUT}/y{d}.npz", y=y_, E=Em, T=Td, ratio=ratio, leg=leg)
        # poisoned future: bars after E, funding, premium and positioning after their limits
        sm = rg.choice(np.flatnonzero(use & np.isfinite(y_)), 400, replace=False); P2 = inputs(d, sm, cut=True); A1 = F_.iloc[sm].reset_index(drop=True); bad = float(np.nanmax(np.abs(P2.to_numpy(float) - A1.to_numpy(float)))); nan_same = bool((P2.isna() == A1.isna()).all().all()); worst = 0.0
        for i in sm[:25]:
            hi = int(np.searchsorted(gr, Em[i] // H4 * H4)); lo = max(hi - 400, 0); Z = {k: v.iloc[lo:hi + 8].copy() for k, v in PF.items()}; clean, _, _, _ = X_.bars({k: v.iloc[lo:hi + 1] for k, v in PF.items()})
            for k in Z: Z[k].iloc[hi - lo + 1:] = np.abs(rg.standard_normal(Z[k].iloc[hi - lo + 1:].shape)) * 1e3 + 1
            dirty, _, _, _ = X_.bars(Z); u, w = (X_.pick(x, np.array([hi - lo]), cj[[i]]).to_numpy(float) for x in (clean, dirty)); worst = max(worst, float(np.nanmax(np.abs(u - w))))
        age = {"4h bars": (Em - Em // H4 * H4) / MIN, "minute prices": np.zeros(n)}; pos = [(Em[i] - PO[a[i]].time.to_numpy()[np.searchsorted(PO[a[i]].time.to_numpy(), Em[i] - 5 * MIN, "right") - 1]) / MIN for i in sm if a[i] in PO and np.searchsorted(PO[a[i]].time.to_numpy(), Em[i] - 5 * MIN, "right") > 0]
        print(f"E = post + {d} min: inputs {F_.shape[1]}, finite {np.isfinite(F_.to_numpy(float)[use]).mean():.3f} | poisoned future: largest change per-coin inputs {bad:.1e} (missing pattern same: {nan_same}), 4h-bar inputs {worst:.1e} | age in minutes, median / largest: 4h bars {np.median(age['4h bars']):.0f} / {age['4h bars'].max():.0f}, open interest {np.median(pos):.0f} / {np.quantile(pos, .99):.0f} (99%)", round(time.time() - T00), "s", flush=True); assert bad < 1e-6 and nan_same and worst < 1e-6
    print("EARLY PREP DONE")


def fit_(d):
    rows_(); Q = np.load(f"{OUT}/y{d}.npz"); XT = pd.read_parquet(f"{OUT}/f{d}.parquet").to_numpy(float); y, Td, Em = Q["y"], Q["T"], Q["E"]; ok = use & np.isfinite(y); yy = np.nan_to_num(y); one = np.ones(len(yy)); sc, cut = np.full(len(yy), np.nan), np.full(len(yy), np.nan)
    for a0 in range(F.W0, F.END, N.Q):
        tr = np.flatnonzero(ok & (Td + DAY <= a0)); te = np.flatnonzero((Em >= a0) & (Em < min(a0 + N.Q, F.END))); q = np.quantile(Em[tr], .8); A, V_ = tr[Td[tr] + DAY <= q], tr[Em[tr] > q]; Xs = (X - X[tr].mean(0)) / X[tr].std(); sc[te], _ = fit(Joint, Xs, scale(XT, tr), yy - yy[tr].mean(), one, A, V_, tr, te, seeds=5); cut[te] = np.quantile(np.abs(PV), .8); print(d, pd.Timestamp(a0).date(), round(time.time() - T00), "s", flush=True)
    np.savez(f"{OUT}/s{d}.npz", score=sc, cut=cut); m = ok & np.isfinite(sc); big = np.abs(jump) >= 2; sp = lambda u, v: round(float(pd.Series(u).corr(pd.Series(v), method="spearman")), 3); yr3 = pd.to_datetime(Em).year.to_numpy(); print(json.dumps({"d": d, "IC all": sp(sc[m], yy[m]), "t": N.byday(np.where(m, np.clip(sc, -3, 3) * yy, np.nan), pub)[1], "jump": sp(sc[m & big], yy[m & big]), "years": [sp(sc[m & (yr3 == Y)], yy[m & (yr3 == Y)]) for Y in (2024, 2025, 2026)]})); print(f"EARLY FIT {d} DONE")


def evaluate():
    src = open(f"{here}/reference.py").read().split("def show(")[0]; keep = OUT; sys.argv = ["x", E, "/dev/null"]; exec(src, globals()); globals()["OUT"] = keep; R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ix = np.flatnonzero((p0 >= W0) & (p0 < END) & np.isfinite(s0) & R0.asset.isin(names).to_numpy()); B0m = base // MIN; VT = np.where(el, np.nan_to_num(np.array(VL[gi // 60], float)), 0); od = np.argsort(-VT, axis=1)[:, :20]; HM = np.zeros((T, nc), bool); np.put_along_axis(HM, od, True, axis=1); HM &= VT > 0; HP = np.zeros((T, 241)); hf = np.zeros(T)
    for t in range(T - 1):
        m = np.flatnonzero(HM[t]); m = m[np.isfinite(C[t, m]) & np.isfinite(C[t + 1, m])]
        if len(m): q = np.array(mid[gi[t]:gi[t] + 241, m], float) / C[t, m]; q[0] = 1; q[240] = C[t + 1, m] / C[t, m]; HP[t] = np.nanmean(pd.DataFrame(q).ffill().to_numpy(), axis=1) - 1; hf[t] = FU[t, m].mean()
    hsg = np.where(np.isfinite(HS), np.minimum(HS, .02), .0025)
    def price(m, c, r_=None):
        """HL mid at minute m; on 4h closes the archive or candle close; in holes the last 4h close moved by Binance (r_)."""
        t = m // 240; g = m % 240 == 0; v = np.where(g, C[np.minimum(t, T - 1), c], np.array([mid[i, j] for i, j in zip(m, c)], float)); return np.where(np.isfinite(v), v, C[np.minimum(t, T - 1), c] * (1 if r_ is None else r_))
    def book(legs):
        """legs: (coin, z, entry minute, exit minute, Binance move for holes). Average score of the running posts per coin, volatility scaling of the last 4h close, constant between events."""
        c_, z_, e_, x_, rr = (np.concatenate(v) for v in zip(*legs)); k = np.isfinite(z_) & (z_ != 0) & (x_ < (T - 1) * 240) & (e_ < x_); c_, z_, e_, x_, rr = c_[k].astype(int), z_[k], e_[k].astype(np.int64), x_[k].astype(np.int64), rr[k]; pnl, dayi, ev_t, ev_d = [], [], [], []; costs = 0.0
        for c in np.unique(c_):
            i = np.flatnonzero(c_ == c); e, x, z = e_[i], x_[i], z_[i]; lo, hi = e.min(), x.max(); tau = np.unique(np.r_[e, x, np.arange(lo // 240 + 1, hi // 240 + 1) * 240]); A = np.zeros(len(tau) + 1); M = np.zeros(len(tau) + 1); np.add.at(A, np.searchsorted(tau, e), z); np.add.at(A, np.searchsorted(tau, x), -z); np.add.at(M, np.searchsorted(tau, e), 1); np.add.at(M, np.searchsorted(tau, x), -1); A, M = np.cumsum(A)[:-1], np.cumsum(M)[:-1]; bar = np.minimum(tau // 240, T - 1); p = np.where(M > .5, A / np.maximum(M, 1), 0) * W[bar, c]; rmap = dict(zip(e, rr[i])); px = price(tau, np.full(len(tau), c), np.array([rmap.get(m, np.nan) for m in tau])); px = pd.Series(px).ffill().to_numpy(); ret = np.r_[px[1:] / px[:-1] - 1, 0]; ret = np.where(np.isfinite(ret), np.clip(ret, -.9, 3), 0); frac = np.r_[np.diff(tau), 0] / 240; g = p * ret - p * FU[np.minimum(bar, T - 2), c] * frac; prev = np.r_[0, p[:-1] * (1 + ret[:-1])]; aq, bq = (np.array([m_[j, c] for j in tau], float) for m_ in (ask, bid)); h_ = (aq / bq - 1) / 2; h_ = np.where(np.isfinite(h_), np.minimum(h_, .02), hsg[bar, c]); cst = np.abs(p - prev) * (4.5e-4 + h_); costs += cst.sum(); pnl += [g[:-1], -cst]; dayi += [(tau[1:] - 1) // 1440, tau // 1440]; ev_t.append(tau); ev_d.append(np.diff(np.r_[0, p]))
        et, edx = np.concatenate(ev_t), np.concatenate(ev_d); G_ = np.unique(np.r_[et, np.arange(et.min() // 240, et.max() // 240 + 1) * 240]); dn = np.bincount(np.searchsorted(G_, et), edx, len(G_)); Nn = np.cumsum(dn); bar = np.minimum(G_ // 240, T - 2); in0 = G_ - bar * 240; nx = np.r_[G_[1:], G_[-1]]; in1 = np.minimum(nx - bar * 240, 240); hr = (1 + HP[bar, in1]) / (1 + HP[bar, np.minimum(in0, 240)]) - 1; pnl += [-Nn * hr + Nn * hf[bar] * (in1 - in0) / 240, -5e-4 * np.abs(dn)]; dayi += [np.maximum(nx - 1, 0) // 1440, G_ // 1440]; dd = np.concatenate(dayi) + D0 - ds[0]; v = np.concatenate(pnl); k = (dd >= 0) & (dd < len(ds)); return np.bincount(dd[k], v[k], len(ds)), costs
    cw = np.load(f"{E}/entry/compact_wf.npz"); top = lambda s, c: np.where(np.abs(np.nan_to_num(s)) >= np.nan_to_num(c, nan=9e9), np.clip(np.nan_to_num(s), -3, 3), 0); ca_ = np.array([col[x] for x in R0.asset.to_numpy()[ix]]); Tm = ((-(-(p0[ix] + 180 * 10**9) // H4) * H4) // MIN) - B0m; zT = top(cw["score"][ix], cw["cut"][ix]); nn = np.full(len(ix), np.nan); V, out = {}, {}; late = (ca_, zT, Tm + 1, Tm + 1440, nn); V["present: next 4h close"], c0 = book([late]); chk = book([(ca_, zT, Tm, Tm + 1440, nn)])[0]; print("filled at the close itself (as in earlier tests): Sharpe", sh(chk)); Z = {}
    for d in DS: q, s_ = np.load(f"{OUT}/y{d}.npz"), np.load(f"{OUT}/s{d}.npz"); em, td = q["E"][ix] // MIN - B0m, q["T"][ix] // MIN - B0m; ze = top(s_["score"][ix], s_["cut"][ix]); Z[d] = (em, td, ze, q["ratio"][ix]); V[f"{d} min after the post"], _ = book([(ca_, ze, em + 1, td + 1440, q["ratio"][ix])])
    for d in DS: em, td, ze, ra = Z[d]; V[f"two steps: {d} min, then 4h model"], _ = book([(ca_, ze, em + 1, Tm + 1, ra), late])
    b = V["present: next 4h close"]; yrs = (2024, 2025, 2026)
    for k, v in V.items(): out[k] = o = {"sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), "years": [sh(v[yr == Y]) for Y in yrs], "vs present t": None if v is b else round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2), "corr": round(float(np.corrcoef(v, b)[0, 1]), 2), "without best 5 days": sh(np.where(np.isin(np.arange(len(v)), np.argsort(v)[-5:]), 0, v))}; print(f"  {k:36s}", o, flush=True)
    print("posts traded:", {"present": int((zT != 0).sum()), **{d: int((Z[d][2] != 0).sum()) for d in DS}}); w = np.abs
    for d in DS:
        em, td, ze, ra = Z[d]; k = np.flatnonzero((ze != 0) & (em + 1 < td)); p1 = price(em[k] + 1, ca_[k], ra[k]); p2 = price(td[k], ca_[k]); t = (em[k] + 1) // 240; h_ = (1 + HP[t, 240]) / (1 + HP[t, (em[k] + 1) % 240]) - 1; e1 = np.sign(ze[k]) * ((p2 / p1 - 1) - h_) * 1e4; p3 = C[np.minimum(td[k] // 240 + 6, T - 1), ca_[k]]; ok = np.isfinite(e1); g = pd.Series(np.clip(e1, -3000, 3000)[ok]).groupby(em[k][ok] // 1440).mean(); same = float((np.sign(ze) == np.sign(zT))[(ze != 0) & (zT != 0)].mean()); out[f"until the close, {d}"] = [round(float(np.mean(np.clip(e1, -3000, 3000)[ok])), 1), round(N.I4.nwt(g.to_numpy(), 3), 2)]; print(f"  {d} min: earned from entry to the 4h close {out[f'until the close, {d}'][0]:+.1f} bps a trade before costs (t {out[f'until the close, {d}'][1]}), {np.mean((td - em)[k]) / 60:.1f} hours | also traded by the present model {float((zT[ze != 0] != 0).mean()):.2f}, same direction {same:.2f}")
    j, o = out["15 min after the post"], out["present: next 4h close"]; better = j["vs present t"] >= 1.65; good = j["sharpe"] >= o["sharpe"] and sum(x >= y for x, y in zip(j["years"], o["years"])) >= 2; out["verdict"] = "BETTER" if better else "AS GOOD" if good else "WORSE"; print("judged (15 minutes):", out["verdict"]); json.dump(out, open(f"{OUT}/early.json", "w"), indent=1, default=str); print("EARLY EVAL DONE")


{"prep": prep, "fit": lambda: fit_(int(ARG[0])), "eval": evaluate}[MODE]()
