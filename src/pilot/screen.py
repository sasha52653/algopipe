"""The screen: every single input, at every lookback and holding horizon, measured the same way on development before
the council proposes anything - minutes of compute instead of a model call per idea.

For each candidate formula (a feature at one lookback) the cross-sectional book of loop.ic_profile is measured at each
holding horizon: long the top and short the bottom fifth by the formula, costs included. Across all candidates and
horizons the t-statistics are held to a false-discovery rate (Benjamini-Hochberg), so of the listed survivors about
that share are expected to be noise. For each survivor: the direction (which end outperforms), the best horizon, the
return before and after costs, and in how many development years the direction held.

The screen is development data: the council sees it as raw material. A survivor is not a strategy (no universe
choice, sizing or risk control) and survivors overlap; the council composes strategies from them, and the book wants
ones that are different ideas."""
from __future__ import annotations
import math
import numpy as np, pandas as pd
from bt.strategy import expr as E
from bt.util import BAR_NS, to_ns

LOOKBACKS = {"4h": (1, 3, 6, 18, 42, 84), "1d": (1, 3, 7, 14, 30, 60), "1h": (1, 4, 12, 24, 72)}
HORIZONS = {"4h": (1, 3, 6, 12, 18, 42, 84), "1d": (1, 2, 3, 5, 10, 20), "1h": (1, 4, 12, 24, 72)}
WITH_BARS = ("mom", "res", "cloc", "tbi", "funding_ann", "oi_chg", "prem", "spread", "taker_ls", "open_flow", "close_flow",
             "ls_chg", "fund_gap")
PLAIN = ("volr()", "vsurge()", "pvcorr()", "range()", "beta()", "logadv_rel()", "logsig()", "cnt_z()", "size_z()", "tbi_chg()", "oi_turn()",
         "spread_chg()", "px_gap()", "ls_ratio(kind='accounts')", "ls_ratio(kind='top_positions')", "ls_ratio(kind='top_accounts')",
         "unlock_size(days=14)", "unlock_size(days=30)", "listing_age_days()")
EXTRA = ("liq(bars={L}, side='long')", "liq(bars={L}, side='short')", "ls_chg(bars={L}, kind='top_positions')")
UNIVERSE = {"min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 60}


def candidates(bar: str) -> list[str]:
    L = LOOKBACKS[bar]
    return ([f"{f}(bars={k})" for f in WITH_BARS for k in L] + list(PLAIN) + [x.format(L=k) for x in EXTRA for k in L])


def extra(bar: str, templates) -> list[str]:
    """A campaign's own candidates (config screen.extra): formulas, each with {L} expanded over the bar's lookbacks."""
    out = []
    for t in templates or []:
        out += [t.replace("{L}", str(k)) for k in LOOKBACKS[bar]] if "{L}" in t else [t]
    return out


def p_two_sided(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2))


def bh(ps: list[float], q: float) -> list[bool]:
    """Benjamini-Hochberg: which of the p-values are discoveries at false-discovery rate q."""
    n = len(ps); order = sorted(range(n), key=lambda i: ps[i]); k = 0
    for rank, i in enumerate(order, 1):
        if ps[i] <= q * rank / n:
            k = rank
    keep = [False] * n
    for i in order[:k]:
        keep[i] = True
    return keep


def run(cx, close: np.ndarray, times: np.ndarray, frm: str, to: str, bar: str, cost: float, q: float = 0.1, formulas=None,
        log=lambda m: None, funding=None) -> dict:
    """The screen on one development panel. cx: a feature Context (its universe is the screen's universe)."""
    from .loop import ic_profile
    rows = (times >= to_ns(frm)) & (times < to_ns(to)); bpy = 365 * 86400 * 10**9 / BAR_NS[bar]
    yr = pd.to_datetime(times - 1, utc=True).year.to_numpy()
    years = [int(y) for y in np.unique(yr[rows]) if (rows & (yr == y)).sum() >= 90 * 86400 * 10**9 // BAR_NS[bar]]
    res, skipped = [], {}
    keep_keys = set(cx.cache)                                                 # features cached before the screen stay; each candidate's go

    def forget():
        for k in [k for k in cx.cache if k not in keep_keys]:
            del cx.cache[k]
    for f in (formulas or candidates(bar)):
        forget()
        try:
            x = np.asarray(E.evaluate(E.parse(f, cx.bpd), cx), float)
        except Exception as e:                                                # noqa: BLE001 - an input this data does not have
            skipped[f] = f"{type(e).__name__}: {str(e)[:80]}"; continue
        if np.isfinite(np.where(cx.universe & rows[:, None], x, np.nan)).mean() < 0.02:
            skipped[f] = "almost no values"; continue
        prof = ic_profile(x, close, cx.universe, rows, horizons=HORIZONS[bar], cost=cost, bars_per_year=bpy, funding=funding)
        for h, (ic, t0, gross, cst, net, churn, tn, tl) in prof.items():
            ts = tn if gross > 0 else tl                                      # the t of the better side's book AFTER its costs
            if ts is None:
                continue
            # one-sided: is that book's net return above zero? (two-sided would "discover" every book that reliably loses its costs)
            res.append({"formula": f, "h": int(h), "ic": ic, "t": ts if gross > 0 else -ts, "gross": gross, "cost": cst, "net_abs": round(abs(gross) - cst, 1), "churn": churn,
                        "p": 0.5 * math.erfc(ts / math.sqrt(2))})
        log(f"screen {bar}: {f}")
    forget()
    keep = bh([r["p"] for r in res], q) if res else []
    best = {}
    for r, k in zip(res, keep):
        r["discovery"] = bool(k)
        if k and r["net_abs"] > 0 and (r["formula"] not in best or r["net_abs"] > best[r["formula"]]["net_abs"]):
            best[r["formula"]] = r
    out = []
    for f, r in best.items():
        sign = 1 if r["gross"] > 0 else -1; held = 0; of = 0
        x = np.asarray(E.evaluate(E.parse(f, cx.bpd), cx), float)
        for y in years:
            p = ic_profile(x, close, cx.universe, rows & (yr == y), horizons=(r["h"],), cost=cost, bars_per_year=bpy, funding=funding)
            if r["h"] in p:
                of += 1; held += int(np.sign(p[r["h"]][2]) == sign)
        forget()
        out.append({"formula": f, "direction": "high values outperform" if sign > 0 else "low values outperform", "h": r["h"], "ic": r["ic"], "t": r["t"],
                    "gross": abs(r["gross"]), "cost": r["cost"], "net": r["net_abs"], "churn": r["churn"], "years_held": held, "years": of})
    out.sort(key=lambda r: -r["net"])
    return {"bar": bar, "from": frm, "to": to, "universe": dict(UNIVERSE), "q": q, "tests": len(res), "candidates": len({r["formula"] for r in res}),
            "discoveries": int(sum(keep)), "survivors": out, "skipped": skipped, "funding": funding is not None,
            "all": res}


def text(sc: dict, top: int = 25) -> str:
    """The screen for the council's prompts."""
    b = sc["bar"]; s = sc["survivors"]
    head = (f"THE SCREEN on {b} (development {sc['from'][:10]} to {sc['to'][:10]}): {sc['candidates']} single inputs x holding horizons = {sc['tests']} tests "
            f"of a book long the top and short the bottom fifth by the input, trading costs and funding payments included; held to a {sc['q']:.0%} false-discovery rate, "
            f"{len(s)} inputs pay after costs at their best horizon" + (f" (the best {top} listed)" if len(s) > top else "") + ". "
            "Raw material, not strategies: survivors overlap, about one in ten is noise, and nothing here chose a universe, sizes or risk limits.")
    if not s:
        return head + "\n(no input passed)"
    L = [head]
    for r in s[:top]:
        L.append(f"- {r['formula']}: {r['direction']}, hold {r['h']} bars: {r['gross']:.0f}%/yr before costs, {r['net']:.0f} after "
                 f"(t {abs(r['t']):.1f}, replaced {r['churn']:.0%} per hold), direction held in {r['years_held']} of {r['years']} years")
    return "\n".join(L)
