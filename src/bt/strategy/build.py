"""Strategy files (schema strategy/1), phase-2 subset: external signal, post steps, top_bottom and bucket_neutral books.
Phase 3 adds expression, model and plugin signals, the other portfolio types and risk rules."""
from __future__ import annotations
import json, warnings
import numpy as np, pandas as pd
from ..data import scores as SC
from ..data import universe as U
from ..features import Context
from . import portfolio as PF

PHASE2_SIGNALS = {"external"}
PHASE2_BOOKS = {"top_bottom", "bucket_neutral"}


class InvalidSpec(ValueError):
    pass


def load(path_or_obj) -> dict:
    s = json.load(open(path_or_obj)) if isinstance(path_or_obj, str) else path_or_obj
    from ..schemas import validate
    validate(s, "strategy")
    if s["signal"]["type"] not in PHASE2_SIGNALS:
        raise InvalidSpec(f"signal type {s['signal']['type']!r} is not available yet (phase 3)")
    if s["portfolio"]["type"] not in PHASE2_BOOKS:
        raise InvalidSpec(f"portfolio type {s['portfolio']['type']!r} is not available yet (phase 3)")
    if s.get("risk"):
        raise InvalidSpec("risk rules are not available yet (phase 3 / event engine)")
    return s


def _post(x: np.ndarray, steps: list, cx: Context) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # all-NaN rows (no universe yet) stay NaN
        return _post_steps(x, steps, cx)


def _post_steps(x: np.ndarray, steps: list, cx: Context) -> np.ndarray:
    for st in steps:
        op = st["op"]
        if op == "demean_within":
            by = cx.get(st["by"], **st.get("params", {}))
            out = np.full(x.shape, np.nan)
            for k in np.unique(by[np.isfinite(by)]):
                m = (by == k) & np.isfinite(x)
                with np.errstate(invalid="ignore"):
                    mu = np.nanmean(np.where(m, x, np.nan), axis=1, keepdims=True)
                out = np.where(m, x - mu, out)
            x = out
        elif op == "demean":
            with np.errstate(invalid="ignore"):
                x = x - np.nanmean(x, axis=1, keepdims=True)
        elif op == "rank":
            x = pd.DataFrame(x).rank(axis=1, pct=True).to_numpy() - 0.5
        elif op == "zscore":
            with np.errstate(invalid="ignore"):
                x = (x - np.nanmean(x, axis=1, keepdims=True)) / np.nanstd(x, axis=1, keepdims=True)
        elif op == "clip":
            x = np.clip(x, st["lo"], st["hi"])
        else:
            raise InvalidSpec(f"unknown post step {op!r}")
    return x


def universe_mask(spec: dict, panel) -> np.ndarray:
    u = {k: v for k, v in spec["universe"].items() if k not in ("venue", "kind")}
    return U.eligible(panel, u)


def decisions(spec: dict, cx: Context, store) -> np.ndarray:
    """Wt: weights of the sub-book decided at each bar close (n_times, n_instruments)."""
    sig = spec["signal"]
    x = SC.wide(SC.get(store, sig["scores_id"]), cx.panel.times, cx.panel.instruments)
    x = np.where(cx.universe, x, np.nan)                     # no opinion outside the universe
    x = _post(x, sig.get("post", []), cx)
    pf = dict(spec["portfolio"]); kind = pf.pop("type")
    if kind == "top_bottom":
        return PF.top_bottom(x, **pf)
    bk = pf.get("buckets", {"feature": "vol_bucket", "params": {"n": 5}})
    expo = {"btc": cx.get("beta_btc2"), "alt": cx.get("beta_alt2")}
    return PF.bucket_neutral(x, cx.get(bk["feature"], **bk.get("params", {})), cx.get("sigma"), expo, **pf)
