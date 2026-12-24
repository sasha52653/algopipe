"""exit_combo_protocol.json. Usage: exit_combo.py data|prep|study|sweep|learn|final EMBED_DIR"""
import os, sys, json, time, io, glob, itertools
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); OUT = f"{E}/exitc"; K1 = os.path.expanduser("~/algopipe-research/events/klines1h"); os.makedirs(OUT, exist_ok=True); os.makedirs(K1, exist_ok=True); T00 = time.time()
import numpy as np, pandas as pd, pyarrow.parquet as pq
from bt.data.panel import asset_of
MIN = 60 * 10**9; HR = 60 * MIN; DAY = 24 * HR; H4 = 4 * HR; ts = lambda x: pd.Timestamp(x).value; G0, G1 = ts("2020-11-01"), ts("2026-12-01"); CS = ["high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]; HMAX = 72
SG = ["ema12", "ema24", "ema48", "mom4", "mom12", "giveback", "flow4", "flow12", "faded", "revbar", "climax", "crowded", "oiout", "oiagainst", "btc", "break12"]


def raw_():
    import newsmodel as N; return N.RAW


def data():
    import urllib.request, urllib.error, zipfile; from concurrent.futures import ThreadPoolExecutor
    RAW = raw_(); want = []
    for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet")):
        mo = os.path.basename(f)[:7]
        if "2020-11" <= mo <= "2022-12": want += [(i.split(":")[2], mo) for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist() if "BUSD" not in i and "_" not in i and not i.endswith("USDC")]
    miss = [w for w in want if not os.path.exists(f"{K1}/{w[0]}-{w[1]}.parquet")]; print("coin-months", len(want), "to download", len(miss), flush=True)
    def get(w):
        try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/monthly/klines/{w[0]}/1h/{w[0]}-1h-{w[1]}.zip", timeout=30).read()))
        except urllib.error.HTTPError as e: return 0 if e.code == 404 else -1
        except Exception: return -1
        x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 2, 3, 4, 5, 7, 9], low_memory=False); x.columns = ["time", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]; x = x[pd.to_numeric(x.time, errors="coerce").notna()].astype(float); x["time"] = x.time.astype("int64") * 10**6 + HR; x.to_parquet(f"{K1}/{w[0]}-{w[1]}.parquet"); return 1                   # stamped at the bar's end, as the store
    with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, miss)); again = [w for w, x in zip(miss, r) if x < 0]; r2 = list(ex.map(get, again))
    print("downloaded", sum(x == 1 for x in r + r2), "not there", sum(x == 0 for x in r + r2), "failed", sum(x < 0 for x in r2), round(time.time() - T00), "s\nDATA DONE")


def trades_():
    """Entries of both strategies in all years, from exit_model.py's own code -> npz."""
    s = open(f"{here}/exit_model.py").read(); k = "    def chk(zz, hold):"; assert s.count(k) == 1
    s = s.replace(k, "    zm, zj = np.where(in3, zMc, 0), np.where(in3, zJc, 0); zm[ix], zj[ix] = zM, zJ; np.savez(f'{E}/exitc/z.npz', market=zm, jump=zj, T=Q['T'], vol=vol, asset=R0.asset.to_numpy().astype(str), pub=R0['pub'].to_numpy(), hs=HS_, col=np.array(names_)); return\n" + k).replace("k = g[\"KEEP\"]; ", "k = g[\"KEEP\"]; q_ = g['np']; HS_ = q_.where(q_.isfinite(g['HS']), q_.minimum(g['HS'], .02), .0025); names_ = g['names']; ")
    argv = sys.argv; sys.argv = ["exit_model.py", "eval", E]; exec(compile(s, "exit_model.py", "exec"), {"__name__": "__main__", "__file__": f"{here}/exit_model.py"}); sys.argv = argv


def signals(P, hd, prem, oi, btc):
    """Hourly frames (time x coin): each signal as a number whose sign is the coin's direction; everything known at the hour's close. hd: hourly return of the hedge."""
    C, H, L, V, QV, TB = (P[k] for k in ("close", "high", "low", "volume", "quote_volume", "taker_buy_volume")); r = C.pct_change(fill_method=None).clip(-.9, 3); lr = np.log1p(r).sub(np.log1p(hd), axis=0); s1 = r.rolling(720, min_periods=168).std(); sl = lr.rolling(720, min_periods=168).std(); X = lr.fillna(0).cumsum().where(C.notna()); F = {"X": X, "s1": s1}
    for k in (12, 24, 48): F[f"ema{k}"] = (X - X.ewm(span=k, min_periods=k // 2).mean()) / (sl * k ** .5)
    for k in (4, 12): F[f"mom{k}"] = (X - X.shift(k)) / (sl * k ** .5); t = 2 * TB.rolling(k, min_periods=k).sum() / V.rolling(k, min_periods=k).sum().where(lambda z: z > 0) - 1; F[f"flow{k}"] = (t - t.rolling(168, min_periods=72).mean()) / t.rolling(168, min_periods=72).std()
    q7 = QV.rolling(168, min_periods=72).mean(); F["volr4"] = QV.rolling(4, min_periods=4).mean() / q7; F["volr1"] = QV / q7; F["ret1"] = lr / sl; F["mom3"] = (X - X.shift(3)) / (sl * 3 ** .5); F["prem"] = prem; F["oi12"] = np.log(oi / oi.shift(12)).replace([np.inf, -np.inf], np.nan)
    F["up12"] = C / H.shift(1).rolling(12, min_periods=12).max() - 1; F["dn12"] = C / L.shift(1).rolling(12, min_periods=12).min() - 1; b = btc.pct_change(fill_method=None); F["btc4"] = (btc / btc.shift(4) - 1) / (b.rolling(720, min_periods=168).std() * 2); return F


def panel():
    RAW = raw_(); Z = np.load(f"{OUT}/z.npz"); HL = set(Z["col"].tolist()); gr = np.arange(G0, G1 + HR, HR); o = []
    for f in sorted(glob.glob(f"{K1}/*.parquet")): x = pd.read_parquet(f); x["asset"] = asset_of("binance:perp:" + os.path.basename(f)[:-16], {}); o.append(x)
    for f in sorted(glob.glob(f"{RAW}/binance_from_1m/bars/1h/*.parquet")): x = pq.read_table(f, columns=["time", "instrument"] + CS).to_pandas(); x = x[~x.instrument.str.contains("BUSD|USDC$|_")]; x["asset"] = x.instrument.map({i: asset_of(i, {}) for i in x.instrument.unique()}); o.append(x[(x.time > ts("2023-01-01"))][["time"] + CS + ["asset"]])
    q = pd.concat(o).drop_duplicates(["time", "asset"], keep="last"); need = HL | set(Z["asset"][(Z["market"] != 0) | (Z["jump"] != 0)].tolist()) | {"BTC"}; q = q[q.asset.isin(need)]; P = {c: q.pivot(index="time", columns="asset", values=c).reindex(gr).astype(np.float32 if c != "close" else float) for c in CS}; C = P["close"]; cols = C.columns
    b4 = pd.concat([pq.read_table(f, columns=["time", "instrument", "close"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet"))]); b4 = b4[~b4.instrument.str.contains("BUSD|USDC$|_")]; b4["asset"] = b4.instrument.map({i: asset_of(i, {}) for i in b4.instrument.unique()}); b4 = b4.drop_duplicates(["time", "asset"], keep="last").pivot(index="time", columns="asset", values="close"); j = b4.index.intersection(C.index); cc = b4.columns.intersection(cols); d = (C.loc[j, cc] / b4.loc[j, cc] - 1).abs(); by = lambda a, b: d.loc[(d.index >= ts(a)) & (d.index < ts(b))].to_numpy(); print("hourly closes against the 4h store, share equal within 1 bp: 2021-22", round(float((by("2021-01-01", "2023-01-01")[np.isfinite(by("2021-01-01", "2023-01-01"))] < 1e-4).mean()), 4), "2023-26", round(float((by("2023-01-02", "2026-12-01")[np.isfinite(by("2023-01-02", "2026-12-01"))] < 1e-4).mean()), 4), "| one hour off would be", round(float((((C.shift(1).loc[j, cc] / b4.loc[j, cc] - 1).abs() < 1e-4).to_numpy()).mean()), 3), flush=True)
    hol = C.loc[j, cc].isna() & b4.loc[j, cc].notna(); C = C.copy(); C.loc[j, cc] = C.loc[j, cc].where(~hol, b4.loc[j, cc]); P["close"] = C
    qv7 = P["quote_volume"].rolling(168, min_periods=72).mean(); hl = [c for c in cols if c in HL]; r = C.pct_change(fill_method=None).clip(-.9, 3); rank = qv7[hl].iloc[::24].rank(axis=1, ascending=False) <= 20; mem = rank.reindex(gr).ffill().fillna(False).astype(bool); hd = r[hl].where(mem.shift(1, fill_value=False)).mean(axis=1).fillna(0)
    def side(pat, col, fr, shift):
        o = []
        for f in sorted(glob.glob(f"{RAW}/{pat}/*.parquet")):
            if os.path.basename(f)[:7] < "2020-09": continue
            z = pq.read_table(f, columns=["time", "instrument", col]).to_pandas(); z["asset"] = z.instrument.map({i: asset_of(i, {}) for i in z.instrument.unique() if not any(x in i for x in ("BUSD", "_")) and not i.endswith("USDC")}); z = z[z.asset.isin(cols)]; t = z.time if z.time.dtype == np.int64 else pd.to_datetime(z.time, utc=True).astype("datetime64[ns, UTC]").astype("int64"); z["time"] = -(-(t + shift) // HR) * HR; o.append(z[["time", "asset", col]])
        return pd.concat(o).drop_duplicates(["time", "asset"], keep="last").pivot(index="time", columns="asset", values=col).reindex(index=gr, columns=cols).ffill(limit=fr)
    pr = side("binance_archive/premium/4h", "close", 3, 0); pz = (pr - pr.rolling(720, min_periods=240).mean()) / pr.rolling(720, min_periods=240).std(); oi = side("binance_vision/positioning/-", "oi", 2, 5 * MIN); oi = oi.where(oi > 0); return Z, gr, P, hd, pz, pr, oi, C["BTC"]


def prep():
    trades_(); Z, gr, P, hd, pz, pr, oi, btc = panel(); C = P["close"]; cols = C.columns; F = signals(P, hd, pz, oi, btc); rg = np.random.default_rng(0); worst = 0.0
    for _ in range(12):                                                       # timing: recompute on data cut at a random hour
        t = int(rg.integers(9000, len(gr) - 10)); w = slice(max(t - 1700, 0), t + 1); full = signals({k: v.iloc[max(t - 1700, 0):t + 60] for k, v in P.items()}, hd.iloc[max(t - 1700, 0):t + 60], pz.iloc[max(t - 1700, 0):t + 60], oi.iloc[max(t - 1700, 0):t + 60], btc.iloc[max(t - 1700, 0):t + 60]); cut = signals({k: v.iloc[w] for k, v in P.items()}, hd.iloc[w], pz.iloc[w], oi.iloc[w], btc.iloc[w])
        for k in cut: a, b = cut[k].iloc[-1].to_numpy(float), full[k].iloc[t - max(t - 1700, 0)].to_numpy(float); assert (np.isnan(a) == np.isnan(b)).all(), k; worst = max(worst, float(np.nanmax(np.abs(a - b), initial=0)))
    print("signals on data cut at the hour, largest change", worst, "| hours", len(gr), "coins", len(cols), round(time.time() - T00), "s", flush=True); assert worst < 1e-9
    any_ = np.flatnonzero((Z["market"] != 0) | (Z["jump"] != 0)); T = Z["T"][any_]; c = cols.get_indexer(Z["asset"][any_]); t = (T - G0) // HR; ok = (c >= 0) & (t > 800) & (t + HMAX + 1 < len(gr)); cm = C.to_numpy(); ok[ok] &= np.isfinite(cm[t[ok], c[ok]]); any_, t, c, T = any_[ok], t[ok], c[ok], T[ok]; hs = np.arange(HMAX + 1); tt = t[:, None] + hs; cc = c[:, None]; Cf = C.ffill(limit=6).to_numpy(); HI = np.r_[np.cumprod(1 + hd.to_numpy())]; p = Cf[tt, cc]; p = pd.DataFrame(p).ffill(axis=1).to_numpy(); h_ = HI[tt] / HI[t][:, None]; unit = F["s1"].to_numpy()[t, c] * 24 ** .5; ok = np.isfinite(unit) & (unit > 0); g = {k: v.to_numpy(np.float32)[tt, cc if isinstance(v, pd.DataFrame) else 0].astype(np.float32) if isinstance(v, pd.DataFrame) else np.asarray(v, np.float32)[tt] for k, v in F.items() if k != "s1"}
    pb = (Z["pub"][any_] - G0) // HR; g["since_before"] = (g["X"] - F["X"].to_numpy(np.float32)[pb, c][:, None]); hsn = Z["hs"]; hcol = {x: i for i, x in enumerate(Z["col"].tolist())}; b0 = ts("2023-11-15"); half = np.full(len(t), 10e-4 - 4.5e-4); late = pd.to_datetime(T).year >= 2024
    for i in np.flatnonzero(late): k = min((T[i] - b0) // H4, len(hsn) - 1); half[i] = hsn[k, hcol[cols[c[i]]]] if cols[c[i]] in hcol else .0025
    del g["X"]; np.savez(f"{OUT}/paths.npz", row=any_[ok], t=t[ok], c=c[ok], unit=unit[ok], p=p[ok].astype(np.float32) / p[ok][:, :1].astype(np.float32), h=h_[ok].astype(np.float32), half=half[ok], market=Z["market"][any_][ok], jump=Z["jump"][any_][ok], pub=Z["pub"][any_][ok], **{"f_" + k: v[ok] for k, v in g.items()}); print("trades", int(ok.sum()), "market", int((Z["market"][any_][ok] != 0).sum()), "jump", int((Z["jump"][any_][ok] != 0).sum()), "finite", {k: round(float(np.isfinite(v[ok]).mean()), 3) for k, v in g.items()}, round(time.time() - T00), "s\nPREP DONE")


class Book_:
    """One strategy: its trades, signals and a fast book."""
    def __init__(s, nm):
        A = np.load(f"{OUT}/paths.npz"); k = np.flatnonzero(A[nm] != 0); s.nm, s.z = nm, A[nm][k]; s.d = np.sign(s.z)[:, None]; s.t, s.c, s.unit, s.half, s.pub, s.row = (A[x][k] for x in ("t", "c", "unit", "half", "pub", "row")); s.p, s.h = A["p"][k].astype(float), A["h"][k].astype(float); g = {x[2:]: A[x][k].astype(float) for x in A.files if x[:2] == "f_"}; d = s.d; s.u = d * ((s.p - 1) - (s.h - 1)) / s.unit[:, None]; s.ua = d * (s.p - 1) / s.unit[:, None]; n = lambda v: np.nan_to_num(v, nan=0.0); s.num = {x: d * n(g[x]) for x in ("ema12", "ema24", "ema48", "mom4", "mom12", "mom3", "flow4", "flow12", "ret1", "prem", "btc4")} | {"since_before": d * n(g["since_before"]) / s.unit[:, None], "volr4": np.log(np.clip(np.nan_to_num(g["volr4"], nan=1), 1e-2, 100)), "volr1": np.log(np.clip(np.nan_to_num(g["volr1"], nan=1), 1e-2, 100)), "oi12": n(g["oi12"])}
        a = s.num; s.S = {"ema12": a["ema12"] < 0, "ema24": a["ema24"] < 0, "ema48": a["ema48"] < 0, "mom4": a["mom4"] < -.5, "mom12": a["mom12"] < -.5, "giveback": a["since_before"] < 0, "flow4": a["flow4"] < -.5, "flow12": a["flow12"] < -.5, "faded": a["volr4"] < 0, "revbar": (a["volr1"] > np.log(3)) & (a["ret1"] < 0), "climax": a["mom3"] > 3, "crowded": a["prem"] > 1, "oiout": a["oi12"] < -.03, "oiagainst": (a["oi12"] > .03) & (s.u < 0), "btc": a["btc4"] < -2, "break12": np.where(d > 0, n(np.where(np.isfinite(g["dn12"]), g["dn12"], 0)) < 0, n(np.where(np.isfinite(g["up12"]), g["up12"], 0)) > 0)}
        s.votes = sum(v.astype(np.int8) for v in s.S.values()); s.day = (G0 + s.t * HR) // DAY; s.yr = pd.to_datetime(G0 + s.t * HR).year.to_numpy(); s.w0 = s.z * np.minimum(.01 / (s.unit / 6 ** .5), 2); s.r = np.diff(s.p, axis=1) / s.p[:, :-1] - np.diff(s.h, axis=1) / s.h[:, :-1]; s.D0 = ts("2021-01-01") // DAY; s.ND = G1 // DAY - s.D0; s.cell = {}
        for H in (24, 48, 72):
            key = ((s.t[:, None] + np.arange(H)) * 4096 + s.c[:, None]).ravel(); uq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); rr = np.zeros(len(uq)); rr[inv] = s.r[:, :H].ravel(); hf = np.zeros(len(uq)); hf[inv] = np.repeat(s.half, H); pv = np.searchsorted(uq, uq - 4096); pv = np.where((pv < len(uq)) & (uq[np.minimum(pv, len(uq) - 1)] == uq - 4096), pv, -1); nx = np.searchsorted(uq, uq + 4096); last = ~((nx < len(uq)) & (uq[np.minimum(nx, len(uq) - 1)] == uq + 4096)); hh = uq // 4096; s.cell[H] = (inv, len(uq), 1 / cnt[inv], rr, hf, pv, last, hh, np.clip(hh // 24 + G0 // DAY - s.D0, 0, s.ND - 1), hh.min(), hh.max())
        s.yd = pd.to_datetime((s.D0 + np.arange(s.ND)) * DAY).year.to_numpy()
    def book(s, w, H):
        """w: share of the trade held during each hour (trades x H) -> daily net."""
        inv, n, ic, rr, hf, pv, last, hh, dd, h0, h1 = s.cell[H]; pos = np.bincount(inv, (s.w0[:, None] * w[:, :H]).ravel() * ic, n); dl = np.abs(pos - np.where(pv >= 0, pos[pv], 0)); v = pos * rr - dl * (4.5e-4 + hf); cl = np.where(last, np.abs(pos), 0) * (4.5e-4 + hf); net = np.bincount(hh - h0, pos, h1 - h0 + 2); hc = 5e-4 * np.abs(np.diff(net, prepend=0)); o = np.bincount(dd, v - cl, s.ND); ho = np.clip((np.arange(len(net)) + h0) // 24 + G0 // DAY - s.D0, 0, s.ND - 1); return o - np.bincount(ho, hc, s.ND)
    def hold(s, x, H, half=False):
        """x: trades x hours, True when the rule wants out at that hour's close (hour 0 = entry) -> share held during each hour."""
        q = x[:, 1:H].copy(); out = np.c_[np.zeros(len(x), bool), np.maximum.accumulate(q, 1)]; return np.where(out, .5 if half else 0., 1.)


def mgmt(b):
    M = {}
    for lab, u in (("rel", b.u), ("abs", b.ua)):
        pk = np.maximum.accumulate(np.maximum(u, 0), 1)
        for a in (1, 1.5, 2, 3): M[f"stop {a} {lab}"] = u <= -a
        for a, k in ((.5, 1), (1, 1), (1, 1.5), (2, 1)): M[f"trail {k} after {a} {lab}"] = (pk >= a) & (pk - u >= k)
        M[f"break-even after 1 {lab}"] = (pk >= 1) & (u <= 0)
        for a in (2, 3): M[f"target {a} {lab}"] = u >= a
    return M


def rules(b):
    """Yields (kind, signal, name, limit, shares held)."""
    M = mgmt(b); hr = np.arange(HMAX + 1)[None, :]; S = b.S; u = b.u; pick_ = ["stop 2 rel", "stop 3 rel", "trail 1 after 1 rel", "trail 1.5 after 1 rel", "break-even after 1 rel", "target 3 rel"]
    for H in (24, 48, 72):
        if H > 24: yield "longer hold", "-", f"hold {H}h", H, np.ones((len(u), HMAX))
        for k, m in M.items(): yield "management alone", "-", f"{k}, {H}h", H, b.hold(m, H)
        for g, x in S.items():
            for h0 in (2, 6, 12): yield "signal alone", g, f"{g} from {h0}h, {H}h", H, b.hold(x & (hr >= h0), H)
            for a in (0, .5, 1): yield "signal when losing", g, f"{g} and down {a}, {H}h", H, b.hold(x & (u <= -a) & (hr >= 1), H)
            for a in (.5, 1, 2): yield "signal when winning", g, f"{g} and up {a}, {H}h", H, b.hold(x & (u >= a), H)
            for a, c in itertools.product((.5, 1), (.5, 1)): yield "signal when losing or winning", g, f"{g} and (down {a} or up {c}), {H}h", H, b.hold(x & ((u <= -a) | (u >= c)), H)
            for k in pick_: yield "management or signal", g, f"{k} or {g} from 6h, {H}h", H, b.hold(M[k] | (x & (hr >= 6)), H); yield "management confirmed by signal", g, f"{k} if {g}, {H}h", H, b.hold(M[k] & x, H)
            for lab, m in (("from 6h", hr >= 6), ("and down 0.5", u <= -.5), ("and up 1", u >= 1)): yield "half out on signal", g, f"half out on {g} {lab}, {H}h", H, b.hold(x & m, H, True)
            if H > 24:
                for lab, ok in (("", np.ones(len(u), bool)), (" if in profit", u[:, 24] > 0), (" if 0.5 up", u[:, 24] >= .5)): yield "stay past 24h while no signal", g, f"past 24h until {g}{lab}, {H}h", H, b.hold((hr >= 24) & (x | ~ok[:, None]), H)
                yield "stay past 24h while no signal", g, f"half past 24h until {g}, {H}h", H, np.where(np.arange(HMAX)[None, :] >= 24, .5, 1.)[:, :HMAX].repeat(len(u), 0)[:, :H] * b.hold((hr >= 24) & x, H)
        for g1, g2 in itertools.combinations(S, 2): yield "two signals", f"{g1}+{g2}", f"{g1} and {g2} from 4h, {H}h", H, b.hold(S[g1] & S[g2] & (hr >= 4), H)
        for k in range(3, 9):
            for h0 in (2, 6): yield "votes", "-", f"{k} signals from {h0}h, {H}h", H, b.hold((b.votes >= k) & (hr >= h0), H)


sharpe = lambda v: float(v.mean() / v.std() * 365 ** .5) if v.std() > 0 else 0.0
def nwt(v, L=3): v = np.asarray(v, float); e = v - v.mean(); s = (e * e).mean() + 2 * sum((1 - k / (L + 1)) * (e[k:] * e[:-k]).mean() for k in range(1, L + 1)); return float(v.mean() / (s / len(v)) ** .5)
YR = (2021, 2022, 2023, 2024, 2025, 2026)


def study():
    for nm in ("market", "jump"):
        b = Book_(nm); base = b.book(np.ones((len(b.z), HMAX)), 24); print(f"\n== news_{nm}: {len(b.z)} trades | 24h exit, Sharpe by year", {Y: round(sharpe(base[b.yd == Y]), 2) for Y in YR}); fw = lambda k, n: np.clip(b.d[:, 0] * ((b.p[:, k + n] / b.p[:, k] - 1) - (b.h[:, k + n] / b.h[:, k] - 1)) / b.unit, -4, 4)
        def cl(v, m):
            q = pd.DataFrame({"v": v[m], "k": (b.t[m] * 4096 + b.c[m]), "d": b.day[m]}).groupby("k").agg(v=("v", "mean"), d=("d", "first")); mu = q.v.mean(); e = (q.v - mu).groupby(q.d).sum(); return f"{mu:+.3f} ({mu / (np.sqrt((e ** 2).sum()) / len(q)):+.1f})" if len(q) > 60 else "few"
        print("  the NEXT 12 hours in the trade's direction, units (t), when the signal is against / not, after 6 and 12 hours, 2021-23 | 2024-26"); e_ = b.yr <= 2023
        for g in SG: print(f"    {g:10s}", " | ".join(f"{lab} {k}h: against {cl(fw(k, 12), b.S[g][:, k] & w)}, not {cl(fw(k, 12), ~b.S[g][:, k] & w)}, share {b.S[g][w, k].mean():.2f}" for lab, w in (("21-23", e_), ("24-26", ~e_)) for k in (6, 12)))
    print("STUDY DONE")


def sweep():
    from joblib import Parallel, delayed
    res = {}
    for nm in ("market", "jump"):
        b = Book_(nm); base = b.book(np.ones((len(b.z), HMAX)), 24); sc = np.ones(b.ND)
        for Y in YR: sc[b.yd == Y] = base[b.yd == Y].std()
        lab, V, out_ = [], [], []
        for kind, g, name, H, w in rules(b): lab.append((kind, g, name, H)); V.append(b.book(w, H) / sc); out_.append(float((w[:, :min(H, 24)].min(1) < 1).mean()))
        V = np.array(V); B = base / sc; n = len(V); yd = b.yd; m = np.isin(yd, YR); print(f"\n== news_{nm}: {n} rules, {round(time.time() - T00)} s | base Sharpe", round(sharpe(B[m]), 2), {Y: round(sharpe(B[yd == Y]), 2) for Y in YR}); shp = lambda A, w: A[:, w].mean(1) / A[:, w].std(1) * 365 ** .5; e_, l_ = yd <= 2023, yd >= 2024; s1, s2, s0 = shp(V, e_), shp(V, l_), shp(V, m); b1, b2 = sharpe(B[e_]), sharpe(B[l_]); T = pd.DataFrame(lab, columns=["kind", "signal", "name", "limit"]); T["s1"], T["s2"], T["all"], T["d1"], T["d2"] = s1, s2, s0, s1 - b1, s2 - b2; T["both"] = (T.d1 > 0) & (T.d2 > 0)
        print("  base by half", round(b1, 2), round(b2, 2), "| rank agreement of the rules' gains between the halves", round(float(T.d1.corr(T.d2, method="spearman")), 2), "| better in both halves", f"{int(T.both.sum())} of {n}"); f = lambda q: pd.DataFrame({"rules": q.size(), "gain 21-23": q.d1.mean().round(2), "gain 24-26": q.d2.mean().round(2), "better in both": q.both.mean().round(2)}); print(f(T.groupby(["kind", "limit"])).to_string()); print(f(T[~T.signal.isin(["-"]) & ~T.signal.str.contains(r"\+")].groupby("signal")).to_string()); print("  best 12 on all years:"); print(T.sort_values("all", ascending=False).head(12)[["name", "s1", "s2", "all"]].round(2).to_string(index=False)); left = np.zeros(b.ND); ch = {}
        for Y in YR: tr = m & (yd != Y); i = int(np.argmax(shp(V, tr))); left[yd == Y] = V[i][yd == Y]; ch[Y] = T.name[i]
        eq = lambda v, w: v / v[w].std(); pair = lambda v: nwt((eq(v, m) - eq(B, m))[m]); by = {Y: (round(sharpe(left[yd == Y]), 2), round(sharpe(B[yd == Y]), 2)) for Y in YR}; wins = sum(x > y for x, y in by.values()); halves = {}
        for lb, a, z_, bb in (("chosen on 2021-23, used in 2024-26", s1, l_, b2), ("chosen on 2024-26, used in 2021-23", s2, e_, b1)): i = int(np.argmax(a)); halves[lb] = (T.name[i], round(sharpe(V[i][z_]), 2), "base", round(bb, 2))
        D = eq(B, m)[m]; X = np.stack([v[m] / v[m].std() for v in V]) - D; mu = X.mean(1); st = X.std(1) / X.shape[1] ** .5; obs = (mu / st).max(); rg = np.random.default_rng(0); L = X.shape[1]; Xc = (X - mu[:, None]).astype(np.float32); boot = []
        for _ in range(300): s_ = rg.integers(0, L, L // 10 + 1); ix = (s_[:, None] + np.arange(10)).ravel()[:L] % L; boot.append(float((Xc[:, ix].mean(1) / st).max()))
        k = int(np.argmax(s0)); res[nm] = o = {"rules": n, "base": round(sharpe(B[m]), 2), "left-out Sharpe": round(sharpe(left[m]), 2), "left-out years (rule, base)": by, "paired t": round(pair(left), 2), "years better": wins, "chosen": ch, "halves": halves, "best on all years": T.name[k], "its Sharpe": round(float(s0[k]), 2), "its paired t": round(pair(V[k]), 2), "reality check p": round(float(np.mean(np.array(boot) >= obs)), 3)}; o["verdict"] = "candidate" if o["paired t"] >= 1.96 and wins >= 4 else "KEEP 24h"; print(json.dumps(o, indent=1), flush=True); T.to_parquet(f"{OUT}/table_{nm}.parquet")
    json.dump(res, open(f"{OUT}/sweep.json", "w"), indent=1, default=str); print("SWEEP DONE")


def learn():
    import lightgbm as lgb
    for nm in ("market", "jump"):
        b = Book_(nm); ages = np.arange(2, HMAX, 2); keys = list(b.num); N_ = len(b.z); hh = np.arange(1, HMAX); pk = np.maximum.accumulate(np.maximum(b.u, 0), 1); lo = np.minimum.accumulate(np.minimum(b.u, 0), 1); feat = lambda k: np.c_[tuple(b.num[x][:, k] for x in keys) + (b.u[:, k], pk[:, k], lo[:, k], pk[:, k] - b.u[:, k], np.full(N_, k), np.abs(b.z), b.unit, b.votes[:, k])].astype(np.float32); y = lambda k: np.clip(b.d[:, 0] * ((b.p[:, min(k + 12, HMAX)] / b.p[:, k] - 1) - (b.h[:, min(k + 12, HMAX)] / b.h[:, k] - 1)) / b.unit, -4, 4); FT = {k: feat(k) for k in hh}; tra = [k for k in ages if k <= 60]; Xa, Ya, Ia = np.concatenate([FT[k] for k in tra]), np.concatenate([y(k) for k in tra]), np.tile(np.arange(N_), len(tra)); pred = np.zeros((N_, HMAX + 1)); wt = 1 / pd.Series(b.t // 24 * 4096 + b.c).map(pd.Series(b.t // 24 * 4096 + b.c).value_counts()).to_numpy()
        for Y in YR:
            lo_, hi_ = (ts(f"{Y}-01-01") - 5 * DAY - G0) // HR, (ts(f"{Y + 1}-01-01") + 5 * DAY - G0) // HR; tr = (b.t < lo_) | (b.t >= hi_); te = np.flatnonzero(b.yr == Y); w = tr[Ia]; m = [lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 500, "feature_fraction": .6, "bagging_fraction": .6, "bagging_freq": 1, "lambda_l2": 20, "verbose": -1, "num_threads": 4, "seed": q}, lgb.Dataset(Xa[w], Ya[w], weight=wt[Ia][w]), 150) for q in range(3)]
            for k in hh: pred[te, k] = np.mean([x.predict(FT[k][te], num_threads=4) for x in m], 0)
        base = b.book(np.ones((N_, HMAX)), 24); ok = np.isin(b.yd, YR); sc = np.ones(b.ND)
        for Y in YR: sc[b.yd == Y] = base[b.yd == Y].std()
        B = base / sc; print(f"\n== news_{nm}: forecast of the next 12 hours inside trades, rank correlation by hours held (left-out years)", {int(k): round(float(pd.Series(pred[:, k]).corr(pd.Series(y(k)), method="spearman")), 3) for k in (2, 6, 12, 24, 36, 48)}, "| base", round(sharpe(B[ok]), 2))
        for lab, H, th in (("L24 (judged)", 24, 0), ("L72 (judged)", 72, 0), ("L24, forecast under -0.05", 24, -.05), ("L72, forecast under -0.05", 72, -.05), ("L72, forecast under 0.05", 72, .05)): w = b.hold(pred < th, H); v = b.book(w, H) / sc; print(f"  {lab:28s} hours held {w[:, :H].sum(1).mean():.1f} Sharpe {sharpe(v[ok]):.2f} paired t {nwt((v / v[ok].std() - B / B[ok].std())[ok]):+.2f} by year", {Y: (round(sharpe(v[b.yd == Y]), 2), round(sharpe(B[b.yd == Y]), 2)) for Y in YR}, flush=True)
    print("LEARN DONE")


if __name__ == "__main__": {"data": data, "prep": prep, "study": study, "sweep": sweep, "learn": learn}[MODE]()
