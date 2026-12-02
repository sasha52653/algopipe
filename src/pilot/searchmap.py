"""The search map: what each direction of the search (timeframe, kind of strategy, inputs) has produced in a campaign,
from what the council may see (development results, validation passed / not passed, successes). The research lead
steers by it."""
from __future__ import annotations
import numpy as np
from kb.describe import features_of

GROUPS = {"price trend / reversal": {"mom", "res", "ret", "lret", "cloc", "resid_lret2"},
          "order flow": {"tbi", "tbi_chg", "cnt_z", "size_z", "vsurge", "pvcorr"},
          "funding": {"funding_ann", "funding_sum"},
          "volatility": {"volr", "range", "logsig", "sigma", "vol_bucket"},
          "size, liquidity, age": {"logadv", "logadv_rel", "dollar_volume", "listing_age_days"},
          "beta, market state": {"beta", "beta_factor", "beta_alt2", "beta_btc2", "mkt", "alt", "mkt_volr", "disp"}}


def kind(s: dict) -> str:
    if ((s or {}).get("signal") or {}).get("type") == "model":
        return "learned model"
    return "timing basket" if ((s or {}).get("portfolio") or {}).get("type") == "basket" else "cross-sectional"


def groups(s: dict) -> list[str]:
    f = features_of(s)
    return [g for g, names in GROUPS.items() if f & names] or ["other"]


def _cell(rs: list[dict]) -> dict:
    sh = [r["dev"]["sharpe"] for r in rs if r.get("dev")]
    since = 0
    for r in reversed(rs):
        if r.get("gate"):
            break
        since += 1
    return {"n": len(rs), "dev": sum(bool(r.get("gate")) for r in rs), "val": sum(r.get("validation") == "passed" for r in rs),
            "hold": sum(bool(r.get("holdout")) for r in rs), "succ": sum(bool(r.get("success")) for r in rs),
            "best": max(sh) if sh else None, "med": float(np.median(sh)) if sh else None, "since": since}


def _fmt(c: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.2f}"
    return (f"{c['n']} tried, {c['dev']} passed development, {c['val']} passed validation, {c['succ']} succeeded"
            f" | dev Sharpe best {f(c['best'])}, median {f(c['med'])}" + (f" | {c['since']} tried since the last development pass" if c["n"] else ""))


def text(rows: list[dict], bars: list[str], kinds_on: dict, prior: dict) -> str:
    """rows: the campaign's proposals; bars: the timeframes on offer; kinds_on: {bar: kinds offered}; prior: {bar: strategies
    earlier campaigns tried on that timeframe's development period}."""
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strategy")]
    bad = len([r for r in rows if r.get("status") != "ok"])
    L = [f"{len(ok)} valid strategies so far ({bad} invalid). Validation results are passed / not passed only; holdout results are never shown, only successes."]
    L.append("By timeframe (earlier campaigns' strategies on its development period in brackets: a crowded timeframe has had its obvious ideas tried):")
    for b in bars:
        rs = [r for r in ok if r["strategy"].get("bar") == b]
        L.append(f"- {b} [{prior.get(b, 0)} earlier]: " + (_fmt(_cell(rs)) if rs else "not tried yet"))
    L.append("By timeframe and kind of strategy:")
    for b in bars:
        for k in kinds_on.get(b, ()):
            rs = [r for r in ok if r["strategy"].get("bar") == b and kind(r["strategy"]) == k]
            L.append(f"- {b} {k}: " + (_fmt(_cell(rs)) if rs else "not tried yet"))
    L.append("By inputs used (a strategy counts under every group it uses):")
    for g in list(GROUPS) + ["other"]:
        rs = [r for r in ok if g in groups(r["strategy"])]
        if not rs and g == "other":
            continue
        per = ", ".join(f"{b} {sum(r['strategy'].get('bar') == b for r in rs)}/{sum(r['strategy'].get('bar') == b and bool(r.get('gate')) for r in rs)}"
                        for b in bars if any(r["strategy"].get("bar") == b for r in rs))
        L.append(f"- {g}: " + (_fmt(_cell(rs)) + f" (tried/passed development by timeframe: {per})" if rs else "not tried yet"))
    return "\n".join(L)
