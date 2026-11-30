"""Extended rows for the improvement experiments.

Same base features and universe as bpanel (the current model), plus:
  funding     : trailing mean funding over 1d/3d/7d (annualised) and its change, + cross-sectional ranks
  age         : log days since the coin's Binance perp listed (HL-only coins: since first HL bar), + rank
  positioning : OI change 1d/3d/7d, OI change x price direction, OI/volume (relative), top-trader and global
                long/short ratios, their difference, taker ratio, + ranks   (separate pass, after download)
Targets: y6 / y18 / y42 (same construction as the current target at 24h / 72h / 7d), ynet18 (72h, net of funding paid),
         sq18 (1 if the max high over the next 72h exceeds 3 x sigma x sqrt(18) above the close), resx18 (evaluation).
"""
import gc, glob, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B

HERE = os.path.dirname(os.path.abspath(__file__))
ANN = 6 * 365
HS = (6, 18, 42)


def xr(F, names, P):
    for n in names:
        F["xr_" + n] = F[n].where(P.elig).rank(axis=1, pct=True) - 0.5


def funding_feats(P, Fd):
    Fw = pd.DataFrame(Fd, index=P.idx, columns=P.assets)
    b = P.bpd
    F = {f"fund_{n}": Fw.rolling(k, min_periods=k // 2).mean() * ANN for n, k in (("1d", b), ("3d", 3 * b), ("7d", 7 * b))}
    F["fund_chg"] = F["fund_1d"] - F["fund_7d"]
    xr(F, list(F), P)
    return F


def age_feats(P, first_dates):
    first = pd.Series({a: first_dates.get(a, pd.NaT) for a in P.assets})
    first = first.fillna(P.close.notna().idxmax())
    days = pd.DataFrame({a: (P.idx - first[a]).days for a in P.assets}, index=P.idx).astype(float)
    F = {"age": np.log1p(days.clip(lower=0))}
    xr(F, ["age"], P)
    return F


def positioning_feats(P, M):
    b = P.bpd
    lo = np.log(M["oi"].where(M["oi"] > 0))
    F = {f"oi_chg_{n}": lo.diff(k) for n, k in (("1d", b), ("3d", 3 * b), ("7d", 7 * b))}
    F["oi_x_px_3d"] = F["oi_chg_3d"] * np.sign(np.log(P.close).diff(3 * b))
    r = np.log(M["oi_value"].where(M["oi_value"] > 0) / P.adv.where(P.adv > 0))
    F["oi_to_vol"] = r.sub(r.where(P.elig).median(axis=1), axis=0)          # relative: OI and volume may come from different venues
    F["ls_top_pos"] = np.log(M["top_ls_pos"].where(M["top_ls_pos"] > 0))
    F["ls_glob_acct"] = np.log(M["ls_acct"].where(M["ls_acct"] > 0))
    F["top_vs_glob"] = F["ls_top_pos"] - F["ls_glob_acct"]
    F["taker_ratio_1d"] = np.log(M["taker_ratio_mean"].where(M["taker_ratio_mean"] > 0)).rolling(b, min_periods=b // 2).mean()
    xr(F, list(F), P)
    return F


def targets(P, Fd):
    out = {}
    for h in HS:
        tn, resx = N.targets2(P, h)
        out[f"y{h}"] = tn
        if h == 18:
            out["resx18"] = resx
    H = 18
    lc = np.log(P.close)
    fwd = lc.shift(-H) - lc
    fwd_a = P.a.rolling(H, min_periods=H).sum().shift(-H)
    res2 = (fwd - P.bf.mul(fwd[P.factor], axis=0) - P.ba.mul(fwd_a, axis=0)).where(P.elig)
    ffwd = pd.DataFrame(Fd, index=P.idx, columns=P.assets).fillna(0.0).rolling(H, min_periods=H).sum().shift(-H)
    z = (res2 - ffwd) / (P.sigma * np.sqrt(H))
    out["ynet18"] = pd.DataFrame(np.clip(N.bucket_demean(P, z), -4, 4), index=P.idx, columns=P.assets)
    hmax = P.high.shift(-H).rolling(H, min_periods=H).max()
    spike = hmax / P.close - 1
    lab = (spike >= 3 * P.sigma * np.sqrt(H)).astype(float).where(spike.notna() & P.elig)
    out["sq18"] = lab
    return out


def stack(P, F, T, t_from, t_to):
    m = P.elig.values.copy()
    m[~((P.idx >= t_from) & (P.idx < t_to))] = False
    ti, ai = np.nonzero(m)
    names = list(F)
    X = np.empty((len(ti), len(names)), dtype=np.float32)
    for j, k in enumerate(names):
        X[:, j] = F[k].values[ti, ai]
    X[~np.isfinite(X)] = np.nan
    out = dict(X=X, names=np.array(names), t=P.idx.as_unit("ns").asi8[ti], sym=np.array(P.assets, dtype=object)[ai],
               bucket=P.bucket.values[ti, ai].astype(np.float32))
    for k, v in T.items():
        out[k] = (v.values if hasattr(v, "values") else v)[ti, ai].astype(np.float32)
    return out


def binance_first_dates():
    out = {}
    for p in glob.glob(f"{B.BH}/klines/*.csv"):
        with open(p) as fh:
            fh.readline(); line = fh.readline()
        if line:
            out[os.path.basename(p)[:-4]] = pd.Timestamp(line.split(",")[0])
    return out


def load_metrics(P, src):
    """src: dict asset -> csv path. Returns wide frames aligned to P (exact bar-close match, no fill)."""
    cols = ("oi", "oi_value", "top_ls_pos", "ls_acct", "taker_ratio_mean")
    d = {c: {} for c in cols}
    for a in P.assets:
        p = src.get(a)
        if p and os.path.exists(p) and os.path.getsize(p) > 100:
            df = pd.read_csv(p, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
            df = df[~df.index.duplicated()].reindex(P.idx)
            for c in cols:
                d[c][a] = df[c]
    return {c: pd.DataFrame(v, index=P.idx).reindex(columns=P.assets) for c, v in d.items()}


def binance_rows(W, chunks, topn=100, extended=True, positioning=False, warm_days=45, fwd_days=10):
    first = binance_first_dates()
    parts = []
    for a, z in chunks:
        a, z = pd.Timestamp(a, tz="UTC"), pd.Timestamp(z, tz="UTC")
        P = N.extend(B.BPanel(W, a - pd.Timedelta(days=warm_days), z + pd.Timedelta(days=fwd_days), topn=topn))
        Fd = B.binance_funding(P)
        if positioning:
            M = load_metrics(P, {s: f"{B.BH}/metrics/{s}.csv" for s in P.assets})
            F = positioning_feats(P, M)
            T = {}
        else:
            F = B.portable_features(P, P.flow["volume"], P.flow["taker_buy_volume"], P.flow["count"])
            if extended:
                F.update(funding_feats(P, Fd)); F.update(age_feats(P, first))
                T = targets(P, Fd)
            else:
                tn, resx = N.targets2(P, 18); T = {"y18": tn, "resx18": resx}
        r = stack(P, F, T, a, z)
        print("chunk", a.date(), z.date(), "| rows", len(r["t"]), "| features", len(r["names"]), flush=True)
        parts.append(r)
        del P, F, T; gc.collect()
    keys = [k for k in parts[0] if k != "names"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["names"] = parts[0]["names"]
    return out


def hl_rows(positioning=False, t_end=None):
    import feats2 as FX
    P = N.extend(S.Panel("native", "4h", t_end=t_end))
    Fd, _ = N.load_funding(P)
    mp = {k: v["symbol"] for k, v in json.load(open(f"{HERE}/data/bnc/map.json")).items() if v}
    if positioning:
        M = load_metrics(P, {a: f"{HERE}/data/bnc/metrics/{a}.csv" for a in P.assets})
        F = positioning_feats(P, M); T = {}
    else:
        kl, _ = FX._load("klines", P)
        v, tb, cnt = (FX.wide(kl, c, P) for c in B.FLOW_SRC)
        F = B.portable_features(P, v, tb, cnt)
        bf = binance_first_dates()
        first = {a: bf.get(mp.get(a, ""), pd.NaT) for a in P.assets}
        F.update(funding_feats(P, Fd)); F.update(age_feats(P, first))
        T = targets(P, Fd)
    return stack(P, F, T, P.idx[0], P.idx[-1] + pd.Timedelta(hours=4)), P
