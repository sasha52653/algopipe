"""Theses: an economic mechanism stated first, then tested as an event study.

A thesis says who is forced or biased into trading, who pays, why the effect is not arbitraged away, and which bars
are "events" (a formula in the strategy language). It pre-registers a direction, a primary horizon and one to four side
predictions (a control that should show a weaker effect, a dose that should scale it, a subset where it should hold or
vanish, stability across years). The event study then runs mechanically:

  - events: bars where the formula is true for a universe member, at most one per coin per `cooldown` bars;
  - entry `delay` bars after the event bar's close, exit `h` bars later; simple returns (a short loses the full rise);
  - market-adjusted against the equal-weight universe over the same bars, signed by the direction;
  - net of the traded side's funding, a round trip for the coin and half a round trip for the hedge (a book of
    overlapping events nets much of its hedge trading);
  - t-statistics clustered by period (one day, or the horizon when longer), so overlapping events are not counted
    as independent; the median, the 5th percentile and how much of the result comes from the five best coins.

The verdict is mechanical too: the primary net mean has the predicted sign with t >= t_required (which rises with the
number of theses already tested in the campaign), at least half of the side predictions hold, and the tail check
passes (median of the same sign, still positive without the five best coins, those coins under half of the total)."""
from __future__ import annotations
import math, warnings
import numpy as np, pandas as pd
from bt.util import BAR_NS, to_ns
from bt.features import Context
from bt.strategy import expr as E
from bt.strategy.build import universe_mask

DAY_NS = 86400 * 10**9
CLASSES = {
    "forced_flow": "liquidations and margin calls, deleveraging, index or ETF rebalancing, vesting and token unlocks, treasury or miner selling",
    "behavioural": "retail crowding, lottery preference, attention and listing hype, anchoring to round numbers or highs, disposition effect",
    "structural": "funding and basis mechanics, cross-venue gaps, settlement and funding times, market-maker inventory, thin books",
    "information": "informed flow ahead of news, insiders before unlocks, slow diffusion from leaders to followers",
    "risk_premium": "compensation for crash risk, for providing liquidity in stress, for holding unpopular carry",
}
KINDS = {"control", "dose", "subset", "stable"}
EXPECT = {"control": {"weaker", "none"}, "dose": {"higher", "lower"}, "subset": {"holds", "absent"}, "stable": {"years"}}
MIN_EVENTS, MIN_CLUSTERS, SUB_MIN = 30, 20, 12
TOP_COINS, TOP_SHARE_MAX = 5, 0.5


class ThesisError(ValueError):
    pass


DERIVED: dict = {}                                                             # named formulas d_<name>() (the data desk's), set by the council


def _x(s: str) -> str:
    if DERIVED and "d_" in s:
        from .data_requests import expand
        return expand(s, DERIVED)
    return s


def t_required(n_tested: int) -> float:
    """The primary t a thesis needs, given how many theses the campaign tested before it: 2.0 at the start, 2.5 after
    10, 2.8 after 30, 3.0 after 50 (a multiple-testing bar that rises slowly)."""
    return round(2.0 + 0.5 * math.log2(1 + max(0, n_tested) / 10), 2)


# ---------------------------------------------------------------------------------------------------------------- format
def check(th: dict, bars: dict, max_predictions: int = 4) -> dict:
    """Validate a thesis object; returns it with defaults filled. bars: {bar: {"max_horizon": n}} the campaign offers;
    max_predictions: 4 from the author (the skeptic may add a fifth)."""
    if not isinstance(th, dict):
        raise ThesisError("the thesis must be a JSON object")
    t = dict(th)
    for k in ("name", "mechanism", "losers", "persistence", "class", "bar", "universe", "event", "direction", "horizon", "predictions"):
        if t.get(k) in (None, "", []):
            raise ThesisError(f"missing '{k}'")
    if t["class"] not in CLASSES:
        raise ThesisError(f"class must be one of {sorted(CLASSES)}")
    if t["bar"] not in bars:
        raise ThesisError(f"bar must be one of {sorted(bars)}")
    if t["direction"] not in ("up", "down"):
        raise ThesisError("direction must be 'up' (the coin outperforms the market after the event) or 'down'")
    mx = int(bars[t["bar"]].get("max_horizon", 60))
    t["horizon"] = _int(t["horizon"], "horizon", 1, mx)
    hs = sorted({_int(h, "horizons", 1, mx) for h in (t.get("horizons") or [])} | {t["horizon"]})
    t["horizons"] = hs[:6] if t["horizon"] in hs[:6] else sorted(hs[:5] + [t["horizon"]])
    t["delay"] = _int(t.get("delay", 1), "delay", 0, 6)
    t["cooldown"] = _int(t.get("cooldown", t["horizon"]), "cooldown", 1, 10 * mx)
    if not isinstance(t["universe"], dict):
        raise ThesisError("universe must be an object of filters, as in a strategy")
    bpd = DAY_NS // BAR_NS[t["bar"]]
    _formula(t["event"], bpd, "event")
    ps = t["predictions"]
    if not isinstance(ps, list) or not 1 <= len(ps) <= max_predictions:
        raise ThesisError(f"predictions: a list of 1 to {max_predictions} side predictions")
    out = []
    for i, p in enumerate(ps, 1):
        if not isinstance(p, dict) or p.get("kind") not in KINDS:
            raise ThesisError(f"prediction {i}: kind must be one of {sorted(KINDS)}")
        k = p["kind"]; ex = p.get("expect") or next(iter(EXPECT[k]))
        if ex not in EXPECT[k]:
            raise ThesisError(f"prediction {i}: a {k} prediction expects one of {sorted(EXPECT[k])}")
        need = {"control": "event", "dose": "by", "subset": "when"}.get(k)
        if need:
            if not p.get(need):
                raise ThesisError(f"prediction {i}: a {k} prediction needs '{need}' (a formula)")
            _formula(p[need], bpd, f"prediction {i} {need}")
        out.append({**p, "expect": ex})
    t["predictions"] = out
    t.setdefault("schema", "thesis/1")
    return t


def _int(v, name, lo, hi) -> int:
    try:
        x = int(v)
    except (TypeError, ValueError):
        raise ThesisError(f"{name} must be a whole number of bars") from None
    if not lo <= x <= hi:
        raise ThesisError(f"{name} must be between {lo} and {hi} bars")
    return x


def _formula(s, bpd, what):
    if not isinstance(s, str):
        raise ThesisError(f"{what} must be a formula (a string)")
    try:
        E.parse(_x(s), bpd)
    except Exception as e:                                                    # noqa: BLE001
        raise ThesisError(f"{what}: {e}") from None


# ---------------------------------------------------------------------------------------------------------------- engine
class Study:
    """The event study of theses on one panel (one timeframe and data set): contexts and returns are built once per
    universe and reused across theses."""

    def __init__(self, panel, factor: str, cost_rt: float):
        """cost_rt: a round trip's cost (fees and slippage, both sides) as a fraction of notional."""
        self.pn = panel.main_view(); self.cost = float(cost_rt)
        self.factor = factor; self._cx = {}
        self.close = self.pn["close"]
        f = self.pn.fields.get("funding")
        self.cumf = np.nancumsum(np.nan_to_num(f), axis=0) if f is not None else None
        self.bar_ns = BAR_NS[self.pn.bar]

    def cx(self, universe: dict) -> Context:
        key = repr(sorted(universe.items()))
        if key not in self._cx:
            self._cx[key] = Context(self.pn, universe_mask({"universe": universe}, self.pn), self.factor)
        return self._cx[key]

    def values(self, formula: str, cx: Context) -> np.ndarray:
        return np.asarray(E.evaluate(E.parse(_x(formula), cx.bpd), cx), dtype=float)

    def events(self, formula: str, cx: Context, frm: str, to: str, cooldown: int, delay: int, h_max: int):
        """Event (bar, coin) pairs inside [frm, to): exits (entry + h_max) also before `to`, so a development study never
        reads a later window. At most one event per coin per cooldown bars."""
        hit = E.truth(self.values(formula, cx)) & cx.universe
        t = self.pn.times; n = len(t)
        lo = int(np.searchsorted(t, to_ns(frm), side="left")); hi = int(np.searchsorted(t, to_ns(to), side="left"))
        last = hi - 1 - delay - h_max                                         # the last event bar whose exit is inside the window
        hit[:lo] = False
        hit[max(lo, last + 1):] = False
        ii, jj = [], []
        for j in np.flatnonzero(hit.any(axis=0)):
            nxt = -1
            for i in np.flatnonzero(hit[:, j]):
                if i >= nxt:
                    ii.append(i); jj.append(j); nxt = i + cooldown
        o = np.lexsort((jj, ii)) if ii else np.array([], int)
        return np.asarray(ii, int)[o], np.asarray(jj, int)[o]

    def returns(self, ii, jj, cx: Context, delay: int, h: int, sign: float) -> dict:
        """Per event: gross (market-adjusted, signed), funding earned by the side, and net (plus funding, minus a round
        trip for the coin and half one for the hedge) returns."""
        c = self.close; e = ii + delay; x = e + h
        r = c[x, jj] / c[e, jj] - 1
        with np.errstate(all="ignore"):
            allr = c[h:] / c[:-h] - 1                                          # every coin, entry at row e -> exit e + h
        allr = np.where(cx.universe[:-h], allr, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                   # a bar with no universe member: NaN, dropped
            mkt = np.nanmean(allr[e], axis=1) if len(e) else np.array([])
        g = sign * (r - mkt)
        fund = (self.cumf[x, jj] - self.cumf[e, jj]) if self.cumf is not None else 0.0
        earned = -sign * np.asarray(fund, float) if self.cumf is not None else np.zeros_like(g)   # positive rate: longs pay
        return {"gross": g, "net": g + earned - 1.5 * self.cost, "fund": earned}

    def clusters(self, ii, delay, h) -> np.ndarray:
        span = max(DAY_NS, h * self.bar_ns)
        return (self.pn.times[ii + delay] // span).astype(np.int64)

    def run(self, th: dict, frm: str, to: str, n_tested: int = 0) -> dict:
        """The thesis's event study on [frm, to) and its verdict."""
        cx = self.cx(th["universe"]); sign = 1.0 if th["direction"] == "up" else -1.0
        d, H, hmax = th["delay"], th["horizon"], max(th["horizons"])
        ii, jj = self.events(th["event"], cx, frm, to, th["cooldown"], d, hmax)
        res = {"window": {"from": frm, "to": to}, "events": int(len(ii)), "coins": int(len(set(jj.tolist()))), "horizons": {}}
        main = None
        for h in th["horizons"]:
            rr = self.returns(ii, jj, cx, d, h, sign); cl = self.clusters(ii, d, h)
            s = stats(rr["net"], cl, jj)
            s["gross_mean"] = _r(np.mean(rr["gross"])) if len(ii) else None
            s["funding_mean"] = _r(np.mean(rr["fund"])) if len(ii) else None
            res["horizons"][str(h)] = s
            if h == H:
                main = (rr, cl)
        rr, cl = main
        P = res["horizons"][str(H)]
        res["primary"] = dict(P, horizon=H)
        res["predictions"] = [self.prediction(p, th, cx, ii, jj, rr["net"], cl, frm, to, sign, P) for p in th["predictions"]]
        res["verdict"] = verdict(res, n_tested)
        return res

    def prediction(self, p, th, cx, ii, jj, net, cl, frm, to, sign, P) -> dict:
        k, ex = p["kind"], p["expect"]; out = {"kind": k, "expect": ex}
        m0 = P.get("mean") or 0.0
        if k == "control":
            i2, j2 = self.events(p["event"], cx, frm, to, th["cooldown"], th["delay"], max(th["horizons"]))
            r2 = self.returns(i2, j2, cx, th["delay"], th["horizon"], sign)["net"]
            s = stats(r2, self.clusters(i2, th["delay"], th["horizon"]), j2)
            out.update(events=s["n"], mean=s["mean"], t=s["t"])
            if s["n"] < SUB_MIN:
                out.update(holds=None, note="too few control events")
            elif ex == "weaker":
                out["holds"] = bool(m0 > 0 and s["mean"] < 0.5 * m0)
            else:
                out["holds"] = bool(abs(s["t"]) < 1.5 and s["mean"] < 0.5 * max(m0, 0))
        elif k == "dose":
            v = self.values(p["by"], cx)[ii, jj]; ok = np.isfinite(v)
            if ok.sum() < 3 * SUB_MIN:
                return dict(out, holds=None, note="too few events with the dose variable")
            q1, q2 = np.nanquantile(v[ok], [1 / 3, 2 / 3])
            lo, hi = ok & (v <= q1), ok & (v >= q2)
            a, b = stats(net[lo], cl[lo], jj[lo]), stats(net[hi], cl[hi], jj[hi])
            dt = (b["mean"] - a["mean"]) / math.sqrt(max(b["se"] ** 2 + a["se"] ** 2, 1e-18))
            out.update(low_mean=a["mean"], high_mean=b["mean"], diff_t=_r(dt))
            out["holds"] = bool(dt >= 1.0 if ex == "higher" else dt <= -1.0)
        elif k == "subset":
            w = E.truth(self.values(p["when"], cx))[ii, jj]
            s = stats(net[w], cl[w], jj[w])
            out.update(events=s["n"], mean=s["mean"], t=s["t"])
            if s["n"] < SUB_MIN:
                out.update(holds=None, note="too few events in the subset")
            elif ex == "holds":
                out["holds"] = bool(s["mean"] > 0 and s["t"] >= 1.0)
            else:
                out["holds"] = bool(s["t"] < 1.0 and s["mean"] < 0.5 * max(m0, 0))
        else:                                                                   # stable across years
            yr = pd.to_datetime(self.pn.times[ii + th["delay"]], unit="ns", utc=True).year.to_numpy()
            fin = np.isfinite(net)
            ys = {int(y): _r(float(np.mean(net[fin & (yr == y)]))) for y in np.unique(yr) if (fin & (yr == y)).sum() >= 10}
            out["years"] = ys
            if len(ys) < 2:
                out.update(holds=None, note="fewer than two years with 10 events")
            else:
                out["holds"] = bool(sum(v > 0 for v in ys.values()) >= math.ceil(2 * len(ys) / 3))
        return out


def stats(x: np.ndarray, cl: np.ndarray, coins: np.ndarray) -> dict:
    """Mean, cluster-robust t, median, 5th percentile, hit rate; the five best coins' share of the total and the mean
    without them."""
    x = np.asarray(x, float); ok = np.isfinite(x); x, cl, coins = x[ok], cl[ok], coins[ok]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": 0.0, "t": 0.0, "se": float("inf"), "median": None, "p5": None, "hit": None, "clusters": 0,
                "top5_share": None, "mean_ex_top5": None}
    m = float(x.mean())
    g = pd.Series(x - m).groupby(cl).sum().to_numpy(); G = len(g)
    se = math.sqrt((g ** 2).sum() * G / max(G - 1, 1)) / n if G > 1 else float("inf")
    t = m / se if se > 0 and math.isfinite(se) else 0.0
    by = pd.Series(x).groupby(coins).sum().sort_values(ascending=m < 0)
    top = by.iloc[:TOP_COINS]; tot = by.sum()
    share = float(top.sum() / tot) if tot != 0 and np.sign(tot) == np.sign(top.sum()) else None
    rest = ~np.isin(coins, top.index.to_numpy())
    return {"n": n, "mean": _r(m), "t": _r(t), "se": se, "median": _r(float(np.median(x))), "p5": _r(float(np.quantile(x, 0.05))),
            "hit": _r(float((x > 0).mean())), "clusters": G, "top5_share": _r(share) if share is not None else None,
            "mean_ex_top5": _r(float(x[rest].mean())) if rest.sum() else None}


def _r(v, k=5):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


SOURCES = {"hl_flow": ("liq", "open_flow", "close_flow"), "positioning": ("ls_ratio", "ls_chg", "taker_ls"),
           "unlocks": ("unlock_days", "unlock_since", "unlock_size"), "asset_ctx": ("oi_chg", "oi_turn", "spread", "spread_chg", "prem"),
           "cross_venue": ("fund_gap", "px_gap")}


def sources(th: dict) -> list[str]:
    """The data sources beyond prices, volume and funding a thesis's formulas read ("base" when none): its t bar counts
    the theses tested before it on the same source, so a new dataset starts at the bottom of the bar."""
    import json as _j, re as _re
    txt = _x(_j.dumps({k: th.get(k) for k in ("event", "predictions")}))
    out = [s for s, fs in SOURCES.items() if any(_re.search(rf"\b{f}\(", txt) for f in fs)]
    out += sorted({"ext:" + m for m in _re.findall(r"ext\(name='([a-z0-9_]+)'", txt)})
    return out or ["base"]


def near_miss(v: dict, P: dict) -> bool:
    """Failed development only on the rising t bar, with t >= 2: it goes to its one confirmation like a pass."""
    return (not v["pass"] and len(v["reasons"]) == 1 and v["reasons"][0].startswith("primary net mean")
            and (P.get("mean") or 0) > 0 and (P.get("t") or 0) >= 2.0)


def verdict(res: dict, n_tested: int) -> dict:
    P = res["primary"]; tr = t_required(n_tested); why = []
    if P["n"] < MIN_EVENTS or P["clusters"] < MIN_CLUSTERS:
        why.append(f"too few events ({P['n']} events in {P['clusters']} periods; at least {MIN_EVENTS} in {MIN_CLUSTERS})")
    if not (P["mean"] > 0 and P["t"] >= tr):
        why.append(f"primary net mean {P['mean'] * 100:+.2f}% with t {P['t']:.2f} (needs > 0 with t >= {tr})")
    if P["median"] is None or P["median"] <= 0:
        why.append("the median event loses (the mean rides on a few large events)")
    if P["mean_ex_top5"] is None or P["mean_ex_top5"] <= 0:
        why.append("not positive without the five best coins")
    if P["top5_share"] is not None and P["top5_share"] > TOP_SHARE_MAX:
        why.append(f"the five best coins carry {P['top5_share']:.0%} of the total (limit {TOP_SHARE_MAX:.0%})")
    held = [p.get("holds") for p in res["predictions"]]
    tested = [h for h in held if h is not None]
    if not tested or sum(tested) < math.ceil(len(tested) / 2):
        why.append(f"side predictions: {sum(tested)} of {len(tested)} testable hold (needs at least half)" if tested else
                   "no side prediction could be tested")
    v = {"pass": not why, "t_required": tr, "reasons": why, "predictions_held": f"{sum(tested)}/{len(tested)}"}
    v["near_miss"] = near_miss(v, P)
    return v


def summary(res: dict) -> str:
    """One line for prompts (development results only)."""
    P = res["primary"]; v = res["verdict"]
    fmt = lambda x: "n/a" if x is None else f"{x * 100:+.2f}%"
    hz = ", ".join(f"{h}: {fmt(s['mean'])} t {s['t']:.1f}" for h, s in res["horizons"].items())
    pr = "; ".join(f"{p['kind']}({p['expect']}) " + ("untestable" if p.get("holds") is None else "held" if p["holds"] else "failed")
                   for p in res["predictions"])
    return (f"{res['events']} events on {res['coins']} coins; primary h={P['horizon']}: net mean {fmt(P['mean'])} t {P['t']:.2f} "
            f"(before costs and funding {fmt(P.get('gross_mean'))}) "
            f"(needed {v['t_required']}), median {fmt(P['median'])}, 5th pct {fmt(P['p5'])}, top-5 coins share "
            f"{'n/a' if P['top5_share'] is None else format(P['top5_share'], '.0%')}, without them {fmt(P['mean_ex_top5'])}, funding {fmt(P.get('funding_mean'))}"
            f" | by horizon {hz} | predictions: {pr} | " + ("PASSED development" if v["pass"] else
                                                          ("NEAR MISS (only the t bar), sent to confirmation: " if v.get("near_miss") else "failed: ") + "; ".join(v["reasons"])))
