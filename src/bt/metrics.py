"""Metrics of a ledger. Returns, costs and funding are in percent per year of capital; maxdd and worst_day in percent.

Daily figures (worst_day, factor betas, alpha) use UTC calendar days of the bar close (T - 1 ns), so a 4h day holds
the bars closing 04:00 .. 24:00. The research code grouped consecutive blocks of bars from the window start instead;
the two differ only in daily metrics (see the phase-2 acceptance notes).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from .util import BAR_NS

DAY_NS = 86400 * 10**9
ALARMS = {"sharpe_above": 4.0, "one_instrument_share": 0.30, "one_month_share": 0.50}


def compute(bars: pd.DataFrame, bar: str, factor_ret: np.ndarray | None = None, alt_ret: np.ndarray | None = None) -> dict:
    """bars: measured ledger rows. factor_ret / alt_ret: per-bar factor returns aligned with bars (optional)."""
    bpd = DAY_NS // BAR_NS[bar]; ann = bpd * 365
    n = len(bars)
    if n < 2:
        return {"bars": n}
    yrs = n / ann
    nf = bars["net"].to_numpy(); g = bars["gross"].to_numpy()
    pct = lambda x: round(float(np.sum(x) / yrs * 100), 6)
    sd = nf.std()
    down = np.sqrt(np.mean(np.minimum(nf, 0) ** 2))
    eq = np.cumsum(nf); dd = float((np.maximum.accumulate(np.maximum(eq, 0.0)) - eq).max() * 100)   # from starting capital: a loss in the first bar counts
    day = (bars["time"].to_numpy() - 1) // DAY_NS
    d = pd.Series(nf).groupby(day).sum()
    net = float(nf.sum() / yrs * 100)
    out = {"bars": n, "years": round(yrs, 6), "net": round(net, 6), "gross": pct(g),
           "cost": pct(bars["fees"] + bars["slippage"]), "fees": pct(bars["fees"]), "slippage": pct(bars["slippage"]), "funding": pct(bars["funding"]),
           "sharpe": round(float(nf.mean() / sd * np.sqrt(ann)), 6) if sd > 0 else 0.0,
           "sortino": round(float(nf.mean() / down * np.sqrt(ann)), 6) if down > 0 else 0.0,
           "sharpe_daily": round(float(d.mean() / d.std() * np.sqrt(365)), 6) if d.std() > 0 else 0.0,
           # t-statistic of the mean daily net return (days with a measured bar, ddof 1): the evidence the window gives,
           # whatever its length and timeframe (sharpe_daily x sqrt(years))
           "tstat": round(float(d.mean() / d.std(ddof=1) * np.sqrt(len(d))), 6) if len(d) > 1 and d.std(ddof=1) > 0 else 0.0,
           "maxdd": round(dd, 6), "calmar": round(net / dd, 6) if dd > 0 else None, "worst_day": round(float(d.min() * 100), 6),
           "turn_day": round(float(bars["turnover"].mean() * bpd), 6),
           "fund_cov": round(float(np.nanmean(bars["funding_cov"])), 6) if np.isfinite(bars["funding_cov"]).any() else None,
           "gross_exposure": round(float(bars["gross_exposure"].mean()), 6)}
    if factor_ret is not None and alt_ret is not None:
        # alpha / alpha_t: the intercept of daily GROSS price returns on the factor and alt index (a market-exposure
        # regression): funding and costs are not in it, so a funding-carry edge shows as net and funding, not as alpha
        y = pd.Series(g).groupby(day).sum().to_numpy()
        fd, ad = pd.Series(factor_ret).groupby(day).sum().to_numpy(), pd.Series(alt_ret).groupby(day).sum().to_numpy()
        X = np.column_stack([np.ones(len(y)), fd, ad])
        # the alt index can be the factor itself (a universe of one, or of the factor alone): then beta_alt is not
        # identified and the regression is on the factor only, instead of splitting the beta between two equal columns
        if np.linalg.matrix_rank(X) < 3 or (np.std(ad) > 0 and np.std(fd) > 0 and abs(np.corrcoef(fd, ad)[0, 1]) > 0.9999):
            X = X[:, :2]
        k = X.shape[1]
        co, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ co
        se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X) * e.var(ddof=k))) if len(y) > k else np.full(k, np.nan)
        out.update({"alpha": round(float(co[0] * 365 * 100), 6), "alpha_t": round(float(co[0] / se[0]), 6) if se[0] > 0 else None,
                    "beta_btc": round(float(co[1]), 6), "beta_alt": round(float(co[2]), 6) if k == 3 else None})
    return out


def by_month(bars: pd.DataFrame) -> pd.Series:
    """Net P&L (fraction of capital) per calendar month of the bar close."""
    t = pd.to_datetime(bars["time"].to_numpy() - 1, unit="ns", utc=True)
    return bars["net"].groupby(t.strftime("%Y-%m")).sum()


def concentration(by_instrument: pd.DataFrame, bars: pd.DataFrame) -> dict:
    """Shares of the measured net P&L made by the best instrument and by the best calendar month (None when the window
    did not make money). Pass rules can bound them, e.g. net > 0 and top_instrument_share <= 0.3."""
    total = float(bars["net"].sum()) if len(bars) else 0.0
    if total <= 0:
        return {"top_instrument_share": None, "top_month_share": None, "top_tenth_share": None}
    ti = float(by_instrument["net"].max()) / total if len(by_instrument) else None
    return {"top_instrument_share": None if ti is None else round(ti, 6), "top_month_share": round(float(by_month(bars).max()) / total, 6),
            "top_tenth_share": round(top_span_share(bars, 0.1, total), 6)}


def top_span_share(bars: pd.DataFrame, frac: float, total: float) -> float:
    """The largest share of the window's net P&L made in any run of consecutive days that is `frac` of the window's
    length (at least one day): a bound that scales with the window, unlike a calendar month (a 6-month holdout has six
    months, a 2-month one two). From UTC days, every calendar day counted, days without bars as zero."""
    day = 86400 * 10**9
    d = (bars["time"].to_numpy() - 1) // day
    s = pd.Series(bars["net"].to_numpy(), index=d).groupby(level=0).sum()
    s = s.reindex(np.arange(d.min(), d.max() + 1), fill_value=0.0)
    k = max(1, int(round(frac * len(s))))
    return float(s.rolling(k, min_periods=1).sum().max()) / total


def alarms(metrics: dict, by_instrument: pd.DataFrame, bars: pd.DataFrame, th: dict = ALARMS) -> list[str]:
    out = []
    ge = bars["gross_exposure"].to_numpy() if "gross_exposure" in bars else np.array([])
    if len(ge) and not (ge > 0).any():
        out.append("no positions in the measured window (empty universe or no signal?)")
    elif len(ge) and (ge == 0).mean() > 0.5:
        out.append(f"book empty on {(ge == 0).mean():.0%} of the measured bars")
    if metrics.get("sharpe", 0) > th["sharpe_above"]:
        out.append(f"sharpe {metrics['sharpe']} above {th['sharpe_above']}")
    if "funding_cov" in bars and len(ge):                       # held positions in months where the funding table has no rates
        held = bars[(bars["gross_exposure"] > 0) & np.isfinite(bars["funding_cov"])]
        if len(held):
            cov = held["funding_cov"].groupby(pd.to_datetime(held["time"] - 1, unit="ns").dt.strftime("%Y-%m").to_numpy()).mean()
            low = cov[cov < 0.9]
            if len(low):
                out.append("funding data missing for " + ", ".join(f"{m} ({c:.0%} covered)" for m, c in low.items()) + ": positions held then carry no funding in the P&L")
    total = float(bars["net"].sum())
    if total > 0 and len(by_instrument):
        top = by_instrument.sort_values("net", ascending=False).iloc[0]
        if top["net"] / total > th["one_instrument_share"]:
            out.append(f"{top['instrument']} made {top['net'] / total:.0%} of the profit")
    if total > 0:
        m = by_month(bars)
        if m.max() / total > th["one_month_share"]:
            out.append(f"{m.idxmax()} made {m.max() / total:.0%} of the profit")
    return out
