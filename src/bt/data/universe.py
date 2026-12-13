"""Universe membership per bar, from data up to that bar only.

spec keys: min_adv_usd, adv_days (7), min_history_days, min_active_share, active_days (7), top_n_by_adv, exclude, include,
           min_dollar_volume_24h (sum of the last day's bars, from the first bar on), min_age_days / max_age_days
           (listing age in [min, max), from the instrument's first bar in the snapshot; unknown age is never in range).
A check whose key is absent is not applied; an instrument must always have a price at the bar, and must have traded
in the last day (some volume over the last day's bars): the stores keep flat, zero-volume bars after a delisting, and a
price nobody traded is not one a book can trade at (a position already held keeps its price and is valued on it).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from ..util import BAR_NS

DAY_NS = 86400 * 10**9


def adv_usd(panel, days: int = 7) -> np.ndarray:
    """Trailing average daily dollar volume: mean of (volume x close) over `days`, times bars per day."""
    bpd = DAY_NS // BAR_NS[panel.bar]; n = days * bpd
    dv = pd.DataFrame(panel["volume"] * panel["close"])
    return (dv.rolling(n, min_periods=n).mean() * bpd).to_numpy()


def eligible(panel, spec: dict) -> np.ndarray:
    bpd = DAY_NS // BAR_NS[panel.bar]
    close, vol = pd.DataFrame(panel["close"]), pd.DataFrame(panel["volume"])
    adv = pd.DataFrame(adv_usd(panel, spec.get("adv_days", 7)))
    ok = close.notna()
    if "seen" in getattr(panel, "fields", {}):                                 # a carried close values a held position; a new one needs a bar the venue reported
        ok &= pd.DataFrame(panel["seen"]) > 0
    ok &= vol.fillna(0.0).rolling(bpd, min_periods=1).sum() > 0                # traded in the last day
    if "min_adv_usd" in spec:
        ok &= adv >= spec["min_adv_usd"]
    if "min_history_days" in spec:
        ok &= close.notna().cumsum() >= spec["min_history_days"] * bpd
    if "min_active_share" in spec:
        na = spec.get("active_days", 7) * bpd
        active = (vol > 0).astype(float).where(close.notna()).rolling(na, min_periods=na).mean()
        ok &= active >= spec["min_active_share"]
    if "min_dollar_volume_24h" in spec:
        ok &= (vol * close).rolling(bpd, min_periods=1).sum() >= spec["min_dollar_volume_24h"]
    if "min_age_days" in spec or "max_age_days" in spec:
        ft = panel.meta.get("first_time") if hasattr(panel, "meta") else None
        age = np.full(panel.shape, np.nan)
        if ft is not None:
            k = ft >= 0; age[:, k] = (panel.times[:, None] - ft[None, k]) / 86400e9
        inr = np.isfinite(age)
        if "min_age_days" in spec:
            inr &= age >= spec["min_age_days"]
        if "max_age_days" in spec:
            inr &= age < spec["max_age_days"]
        ok &= pd.DataFrame(inr)
    names = list(panel.instruments)
    for x in spec.get("exclude", []):
        if x in names:
            ok.iloc[:, names.index(x)] = False
    if spec.get("include"):
        keep = [n in set(spec["include"]) for n in names]
        ok.loc[:, [not k for k in keep]] = False
    if spec.get("top_n_by_adv"):
        ok &= adv.where(ok).rank(axis=1, ascending=False) <= spec["top_n_by_adv"]
    return ok.to_numpy(dtype=bool)
