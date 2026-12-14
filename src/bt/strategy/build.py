"""Strategy files (schema strategy/1): signal -> post steps -> portfolio -> risk rules -> sub-book weights Wt.

Signals:    expression (formula over features), model (stored LightGBM bundle), external (stored scores), none
Portfolios: top_bottom, bucket_neutral, basket, pair, fixed_weights
Risk:       max_weight, max_gross act on each sub-book here; stop, take_profit, trailing_stop, vol_target, kill_switch depend on the path of
            positions and run in the event engine (bt.engine.event), which bt run picks automatically
"""
from __future__ import annotations
import json, warnings
import numpy as np, pandas as pd
from ..data import scores as SC
from ..data import universe as U
from ..features import Context
from . import portfolio as PF, expr as E

SIGNALS = {"expression", "model", "external", "none"}
BOOKS = {"top_bottom", "bucket_neutral", "basket", "pair", "fixed_weights"}
VECTOR_RISK = {"max_weight", "max_gross"}
EXITS = ("stop", "take_profit", "trailing_stop")
PATH_RISK = {*EXITS, "vol_target", "kill_switch"}


class InvalidSpec(ValueError):
    pass


PORTFOLIO_KEYS = {"top_bottom": {"n_long", "n_short", "gross", "weight", "min_names", "keep"},
                  "bucket_neutral": {"share_per_side", "weight", "neutral_to", "gross", "min_names", "min_per_bucket", "min_held", "buckets"},
                  "basket": {"side", "gross", "weight", "exclude_after_rise", "hedge", "when"},
                  "pair": {"join", "main_side", "partner_side", "size", "when", "by_sign"},
                  "fixed_weights": {"weights"}}
REQUIRED = {"pair": ("join",), "fixed_weights": ("weights",)}
RISK_KEYS = {"max_weight": ("per_instrument",), "max_gross": ("gross",), "vol_target": ("annual_vol",), "kill_switch": ("drawdown_pct",)}


def load(path_or_obj) -> dict:
    s = json.load(open(path_or_obj)) if isinstance(path_or_obj, str) else path_or_obj
    from ..schemas import validate
    validate(s, "strategy")
    sig, pf = s["signal"]["type"], s["portfolio"]["type"]
    if sig not in SIGNALS:
        raise InvalidSpec(f"signal type {sig!r} is not available yet")
    if pf in ("top_bottom", "bucket_neutral") and sig == "none":
        raise InvalidSpec(f"portfolio {pf} needs a signal")
    extra = sorted(set(s["portfolio"]) - PORTFOLIO_KEYS.get(pf, set()) - {"type", "hold_bars"})
    if extra:                                                   # a builder would drop it silently (**_)
        raise InvalidSpec(f"portfolio {pf} has no {', '.join(extra)} (it takes: {', '.join(sorted(PORTFOLIO_KEYS.get(pf, set()) | {'hold_bars'}))})")
    for k in REQUIRED.get(pf, ()):
        if k not in s["portfolio"]:
            raise InvalidSpec(f"portfolio {pf} needs {k}")
    for r in s.get("risk") or []:
        for k in RISK_KEYS.get(r.get("rule"), ()):
            if k not in r:
                raise InvalidSpec(f"risk rule {r['rule']} needs {k}")
    if pf in ("basket", "pair") and (pf == "pair" or s["portfolio"].get("hedge") is not None) and any(
            r.get("rule") in EXITS and int(r.get("cooloff_bars", 0) or 0) > 0 for r in s.get("risk") or []):
        raise InvalidSpec(f"a {'pair' if pf == 'pair' else 'hedged basket'} cannot use a stop with cooloff_bars: a banned member would "
                          "leave its hedge or partner leg unbalanced (use a stop without a cool-off, or no hedge)")
    from ..engine.event import parse_rules
    try:
        parse_rules(s.get("risk"), int(s["portfolio"].get("hold_bars", 1)))
    except (ValueError, KeyError) as e:
        raise InvalidSpec(str(e)) from None
    if any(r["rule"] in EXITS for r in s.get("risk", [])) and int(s["portfolio"].get("hold_bars", 1)) < 2:
        raise InvalidSpec("a stop, take_profit or trailing_stop rule acts on lots, and with hold_bars 1 every lot is replaced at the next close before a stop can act; "
                          "use hold_bars >= 2 (a basket can use exclude_after_rise instead)")
    for st in s["signal"].get("post", []):
        if st["op"] not in ("demean_within", "demean", "rank", "zscore", "clip", "minus_funding"):
            raise InvalidSpec(f"post step {st['op']!r} is not available yet")
        for k in {"clip": ("lo", "hi"), "demean_within": ("by",)}.get(st["op"], ()):
            if k not in st:
                raise InvalidSpec(f"post step {st['op']} needs {k}")
        if st["op"] == "demean_within" and (not isinstance(st["by"], str) or not isinstance(st.get("params", {}), dict)):
            raise InvalidSpec('post step demean_within takes "by": "<feature name>" and optional "params": {...}, '
                              'e.g. {"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}')
    want_w = {"top_bottom": "equal", "bucket_neutral": "inverse_vol", "basket": "equal"}.get(pf)
    if want_w and s["portfolio"].get("weight", want_w) != want_w:
        raise InvalidSpec(f"portfolio {pf}: only weight {want_w!r} in this version")
    if int(s.get("schedule", {}).get("every_bars", 1)) != 1:
        raise InvalidSpec("schedule.every_bars is not available in this version (a sub-book is decided at every bar close; use hold_bars)")
    if sum(r["rule"] in ("vol_target",) for r in s.get("risk", [])) > 1 or sum(r["rule"] == "kill_switch" for r in s.get("risk", [])) > 1:
        raise InvalidSpec("at most one vol_target and one kill_switch rule")
    bpd = 6 if s["bar"] == "4h" else {"1m": 1440, "5m": 288, "15m": 96, "1h": 24, "1d": 1}[s["bar"]]
    for f in (s["signal"].get("expr"), s["portfolio"].get("when")):
        if f:
            try:
                E.parse(f, bpd)
            except E.ExprError as e:
                raise InvalidSpec(str(e)) from None
    return s


def _post(x: np.ndarray, steps: list, cx: Context) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # all-NaN rows (no universe yet) stay NaN
        return _post_steps(x, steps, cx)


def _post_steps(x: np.ndarray, steps: list, cx: Context) -> np.ndarray:
    for st in steps:
        op = st["op"]
        if op in ("demean_within", "demean", "zscore", "rank"):   # as in the formula language: an infinite value is unknown
            x = np.where(np.isfinite(x), x, np.nan)
        if op == "demean_within":
            x = E.demean_groups(x, cx.get(st["by"], **st.get("params", {})))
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
        elif op == "minus_funding":
            # the funding a long would pay over the hold, as the trailing mean funding per bar x bars, in the units of a
            # vol-scaled label (/ sigma x sqrt(bars)): a long that pays a lot ranks lower, a short that pays a lot (deeply
            # negative funding) ranks higher, so it is less likely to be shorted
            if "funding" not in cx.panel.fields:
                raise InvalidSpec("post step minus_funding needs funding in the data")
            h = int(st.get("bars", 18)); n = max(1, int(round(float(st.get("lookback_days", 3)) * cx.bpd)))
            f = pd.DataFrame(np.nan_to_num(np.asarray(cx.panel["funding"], float))).rolling(n, min_periods=n).mean().to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                x = x - float(st.get("weight", 1.0)) * f * h / (np.asarray(cx.get("sigma"), float) * np.sqrt(h))
        else:
            raise InvalidSpec(f"post step {op!r} is not available yet")
    return x


def universe_mask(spec: dict, panel) -> np.ndarray:
    """Eligible main-venue instruments per bar (partner columns added by a join are never in the universe)."""
    u = {k: v for k, v in spec["universe"].items() if k not in ("venue", "kind", "sample")}
    main = panel.meta.get("main") if hasattr(panel, "meta") else None
    if main is not None and not main.all():                  # rank (top_n_by_adv) among the main venue's columns only
        m = np.zeros(panel.shape, bool)
        m[:, np.flatnonzero(main)] = U.eligible(panel.main_view(), u)
    else:
        m = U.eligible(panel, u)
    smp = spec["universe"].get("sample")
    if smp:                                                   # robustness: a fixed random share of the instruments
        import hashlib
        keep = np.array([int(hashlib.sha256(f"{smp['seed']}:{i}".encode()).hexdigest()[:8], 16) / 2**32 < smp["share"] for i in panel.instruments])
        m = m & keep[None, :]
    return m


def signal_of(spec: dict, cx: Context, store, override=None) -> np.ndarray | None:
    sig = spec["signal"]; t = sig["type"]
    if t == "none":
        return None
    if override is not None:
        x = override
    elif t == "external":
        x = SC.wide(SC.get(store, sig["scores_id"]), cx.panel.times, cx.panel.instruments)
    elif t == "expression":
        x = np.asarray(E.evaluate(E.parse(sig["expr"], cx.bpd), cx), float)
        x = np.broadcast_to(x, cx.panel.shape).copy() if x.ndim == 0 else x
    elif t == "model":
        if "model_id" not in sig:
            raise InvalidSpec("a model_spec signal is trained by bt validate (walk-forward refits); bt run needs a model_id")
        from .. import models
        x = models.predict(store, sig["model_id"], cx)
    x = np.where(cx.universe, x, np.nan)                     # no opinion outside the universe
    return _post(x, sig.get("post", []), cx)


def path_rules(spec: dict) -> bool:
    return any(r["rule"] in PATH_RISK for r in spec.get("risk", []))


def decisions(spec: dict, cx: Context, store, full=None, signal=None, with_rebook: bool = False):
    """Wt: weights of the sub-book decided at each bar close, (n_times, n_instruments of `full`).
    Features, signals and conditions are computed on cx.panel, the main-venue columns; `full` (default cx.panel)
    may hold partner columns from a join, which only pair books trade.
    with_rebook: also return rebook(t, banned) -> the row for bar t without the banned (full column, side) pairs, for
    stop cool-offs. A top_bottom book takes the next-ranked names (the research convention: longs first, then shorts
    among names not already long); other books drop the banned positions."""
    full = full if full is not None else cx.panel
    x = signal_of(spec, cx, store, override=signal)
    Wt = _decisions(spec, cx, x, full)
    if not with_rebook:
        return Wt
    rebook = None
    pf0 = spec["portfolio"]
    if pf0["type"] == "basket" and pf0.get("hedge") and any(r.get("rule") in EXITS and int(r.get("cooloff_bars", 0) or 0) > 0 for r in spec.get("risk") or []):
        raise ValueError("a hedged basket cannot use a stop with cooloff_bars: banned members would leave the hedge unbalanced "
                         "(use a stop without a cool-off, or no hedge)")
    if spec["portfolio"]["type"] == "top_bottom":
        pf = spec["portfolio"]; nl, ns = int(pf.get("n_long", 5)), int(pf.get("n_short", 5)); gross = float(pf.get("gross", 1.0))
        need = max(int(pf.get("min_names", 15)), nl + ns)
        to_full = np.asarray(cx.panel.meta["full_index"]) if full is not cx.panel else np.arange(len(cx.panel.instruments))
        to_main = {int(j): k for k, j in enumerate(to_full)}

        def rebook(t, banned):
            ids = np.nonzero(np.isfinite(x[t]))[0]
            out = np.zeros(len(full.instruments))
            if len(ids) < need:
                return out
            o = ids[np.argsort(x[t, ids], kind="stable")]
            bl = {to_main[i] for i, s in banned if s > 0 and i in to_main}; bs = {to_main[i] for i, s in banned if s < 0 and i in to_main}
            longs = [i for i in o[::-1] if i not in bl][:nl] if nl else []
            shorts = [i for i in o if i not in bs and i not in longs][:ns] if ns else []
            row = np.zeros(len(cx.panel.instruments))
            side = gross / 2 if (nl and ns) else gross            # as portfolio.top_bottom: a one-sided book puts the whole gross on its side
            row[longs] = side / max(nl, 1); row[shorts] = -side / max(ns, 1)
            out[to_full] = PF.apply_risk(row[None, :], spec.get("risk"))[0]
            return out
    return Wt, rebook


def _decisions(spec: dict, cx: Context, x, full) -> np.ndarray:
    pf = dict(spec["portfolio"]); kind = pf.pop("type")
    pn = cx.panel
    if kind == "top_bottom":
        Wt = PF.top_bottom(x, **pf)
    elif kind == "bucket_neutral":
        bk = pf.get("buckets", {"feature": "vol_bucket", "params": {"n": 5}})
        expo = {"btc": cx.get("beta_btc2"), "alt": cx.get("beta_alt2")}
        Wt = PF.bucket_neutral(x, cx.get(bk["feature"], **bk.get("params", {})), cx.get("sigma"), expo, **pf)
    elif kind == "basket":
        mem = cx.universe.copy()
        if pf.get("when"):
            mem &= E.truth(E.evaluate(E.parse(pf["when"], cx.bpd), cx))
        if x is not None:                                     # an expression signal on a basket is its membership condition
            if spec["signal"].get("type") != "expression":
                raise ValueError("a basket's signal is its membership condition (a formula); a model or external score has no "
                                 "true/false: use top_bottom or bucket_neutral with it, or a formula in portfolio.when")
            mem &= E.truth(x)
        from ..data.universe import adv_usd
        hu = cx.universe
        if (pf.get("hedge") or {}).get("universe"):          # majors are ranked in their own universe, not the basket's
            hu = universe_mask({"universe": pf["hedge"]["universe"]}, pn)
        h = pf.pop("hedge", None)                              # {} is the default hedge (1x the factor), as family_id reads it
        hedge = None if h is None else {"instrument": "factor", **{k: v for k, v in h.items() if k != "universe"}}
        Wt = PF.basket(mem, pn["close"], factor_index=cx.fi, adv=adv_usd(pn, 7), universe=hu, hedge=hedge, **pf)
    elif kind == "pair":
        join = pf["join"]
        act = cx.universe.copy()
        if pf.get("when"):
            act &= E.truth(E.evaluate(E.parse(pf["when"], cx.bpd), cx))
        ix = {c: j for j, c in enumerate(full.instruments)}
        act_full = np.zeros(full.shape, bool); act_full[:, [ix[c] for c in pn.instruments]] = act
        sign = None
        if pf.get("by_sign"):                                 # the formula's sign sets each asset's direction
            if x is None:
                raise ValueError("pair by_sign needs an expression signal: its sign sets the direction of each asset's two legs")
            sign = np.zeros(full.shape); sign[:, [ix[c] for c in pn.instruments]] = np.sign(np.nan_to_num(x))
            act_full &= sign != 0
        return PF.apply_risk(PF.pair(act_full, full.meta["joins"][join], full.instruments, pf.get("main_side", -1.0),
                                     pf.get("partner_side", 1.0), pf.get("size", 1.0), len(spec["universe"].get("include", [])) or None,
                                     sign=sign), spec.get("risk"))
    elif kind == "fixed_weights":
        Wt = PF.fixed_weights(pf["weights"], pn.instruments, len(pn.times), np.isfinite(pn["close"]))
    Wt = PF.apply_risk(Wt, spec.get("risk"))
    if full is pn:
        return Wt
    out = np.zeros(full.shape); out[:, pn.meta["full_index"]] = Wt
    return out
