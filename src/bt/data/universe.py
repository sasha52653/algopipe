"""Universe membership per bar, from data up to that bar only.

spec keys: min_adv_usd, adv_days (7), min_history_days, min_active_share, active_days (7), top_n_by_adv, exclude, include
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
    ok = adv >= spec.get("min_adv_usd", 0.0)
    ok &= close.notna().cumsum() >= spec.get("min_history_days", 0) * bpd
    na = spec.get("active_days", 7) * bpd
    active = (vol > 0).astype(float).where(close.notna()).rolling(na, min_periods=na).mean()
    ok &= active >= spec.get("min_active_share", 0.0)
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
