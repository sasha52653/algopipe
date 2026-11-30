"""New feature families from the Binance archive, aligned to the HL panel (all information <= bar close).

  flow : taker buy/sell imbalance, trade count and size, Binance volume share, HL-vs-Binance price gap
  oi   : open interest changes, OI relative to volume, top-trader and global long/short ratios
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BNC = os.path.join(HERE, "data", "bnc")


def _load(kind, P):
    m = {k: v for k, v in json.load(open(f"{BNC}/map.json")).items() if v}
    out = {}
    for n in m:
        p = f"{BNC}/{kind}/{n}.csv"
        if n in P.assets and os.path.exists(p) and os.path.getsize(p) > 100:
            df = pd.read_csv(p, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
            out[n] = df[~df.index.duplicated()].reindex(P.idx)          # exact bar-close alignment, no fill
    return out, m


def wide(d, col, P):
    return pd.DataFrame({n: d[n][col] for n in d}, index=P.idx).reindex(columns=P.assets)


def xrank(F, names, P):
    for n in names:
        F["xr_" + n] = F[n].where(P.elig).rank(axis=1, pct=True) - 0.5


def flow(P):
    b = P.bpd
    kl, m = _load("klines", P)
    v, tb, cnt, qv, cl = (wide(kl, c, P) for c in ("volume", "taker_buy_volume", "count", "quote_volume", "close"))
    F = {}
    for name, k in (("4h", 1), ("1d", b), ("3d", 3 * b), ("7d", 7 * b)):
        sv, st = v.rolling(k, min_periods=max(1, k // 2)).sum(), tb.rolling(k, min_periods=max(1, k // 2)).sum()
        F[f"tbi_{name}"] = (2 * st - sv) / sv
    F["tbi_chg"] = F["tbi_1d"] - F["tbi_7d"]
    F["cnt_z"] = np.log(cnt / cnt.rolling(7 * b, min_periods=3 * b).mean())
    sz = np.log(v / cnt)
    F["size_z"] = sz - sz.rolling(7 * b, min_periods=3 * b).mean()
    hlv = P.dv.rolling(b, min_periods=b // 2).sum()
    F["bnc_share"] = qv.rolling(b, min_periods=b // 2).sum() / (qv.rolling(b, min_periods=b // 2).sum() + hlv)
    scale = pd.Series({n: m[n]["scale"] for n in kl}).reindex(P.assets)
    gap = np.log(P.close) - np.log(cl.div(scale, axis=1))           # HL premium over Binance, at the same bar close
    F["gap"] = gap * 1e4
    F["gap_z"] = (gap - gap.rolling(7 * b, min_periods=3 * b).mean()) / gap.rolling(7 * b, min_periods=3 * b).std()
    names = list(F)
    xrank(F, names, P)
    cov = np.isfinite(F["tbi_1d"].values[P.elig.values]).mean()
    return F, dict(names_with_data=len(kl), eligible_coverage=round(float(cov), 3))


def oi(P):
    b = P.bpd
    mt, m = _load("metrics", P)
    o, ov, tpa, tpp, lsa, tkr = (wide(mt, c, P) for c in ("oi", "oi_value", "top_ls_acct", "top_ls_pos", "ls_acct", "taker_ratio_mean"))
    lo = np.log(o)
    F = {}
    for name, k in (("4h", 1), ("1d", b), ("3d", 3 * b), ("7d", 7 * b)):
        F[f"oi_chg_{name}"] = lo.diff(k)
    lp = np.log(P.close)
    for name, k in (("1d", b), ("3d", 3 * b)):
        F[f"oi_x_px_{name}"] = F[f"oi_chg_{name}"] * np.sign(lp.diff(k))   # new longs (+) vs new shorts / covering
    F["oi_to_vol"] = np.log(ov / (P.adv.where(P.adv > 0)))
    for c, x in (("top_pos", tpp), ("top_acct", tpa), ("glob_acct", lsa)):
        lx = np.log(x)
        F[f"ls_{c}"] = lx
        F[f"ls_{c}_chg3d"] = lx.diff(3 * b)
    F["top_vs_glob"] = np.log(tpp) - np.log(lsa)                      # smart vs crowd positioning
    F["taker_ratio_1d"] = np.log(tkr).rolling(b, min_periods=b // 2).mean()
    names = list(F)
    xrank(F, names, P)
    cov = np.isfinite(F["oi_chg_1d"].values[P.elig.values]).mean()
    return F, dict(names_with_data=len(mt), eligible_coverage=round(float(cov), 3))
