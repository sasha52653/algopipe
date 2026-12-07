"""The book: the campaign's strategies judged together.

A single strategy with a real but modest edge (Sharpe near 1) cannot prove itself on a short validation window; a book
of several such strategies that are not the same idea can. The rule is fixed before validation is read:

  members   the strategies that passed development (gate, walk-forward folds, the check on the other exchange) and
            were sent to validation - whatever their own validation said, so validation never selects the members;
            taken in order of development t, each joining only if its development daily returns correlate below
            max_corr with every member already in
  weights   equal risk: inverse to each member's development daily volatility, summing to 1
  returns   the weighted sum of the members' daily net returns (each member trades as its own book: no netting of
            positions between members, so costs are counted in full)
  verdict   on the validation window, once per membership: net > 0, t >= min_t, and no member earning more than
            max_member_share of the book's profit

Development figures of the book are shown to the council (they are development data); validation figures go to
book.json, which no prompt reads: the council learns only "passed" or "not passed"."""
from __future__ import annotations
import math
import numpy as np, pandas as pd

DEFAULT = {"max_corr": 0.5, "min_overlap_days": 120, "min_t": 1.0, "max_member_share": 0.5, "min_members": 3}


def spec_of(cfg: dict) -> dict:
    return {**DEFAULT, **(cfg.get("book") or {})}


def select(cands: list[dict], daily: pd.DataFrame, spec: dict) -> list[dict]:
    """cands: [{"n", "t"}] (development t). Returns the members [{"n", "t", "weight", "vol"}], weights summing to 1."""
    mem = []
    for c in sorted(cands, key=lambda c: (-c["t"], c["n"])):
        k = str(c["n"])
        if k not in daily.columns or daily[k].dropna().std() in (0, None) or not np.isfinite(daily[k].dropna().std()):
            continue
        ok = True
        for m in mem:
            both = daily[[k, str(m["n"])]].dropna()
            if len(both) >= spec["min_overlap_days"] and abs(both.corr().iloc[0, 1]) >= spec["max_corr"]:
                ok = False; break
        if ok:
            mem.append({"n": c["n"], "t": c["t"], "vol": float(daily[k].dropna().std())})
    tot = sum(1 / m["vol"] for m in mem)
    for m in mem:
        m["weight"] = round((1 / m["vol"]) / tot, 4)
    return mem


def combine(daily: pd.DataFrame, members: list[dict]) -> pd.Series:
    """The book's daily return: the members' returns at their weights; a member with no return that day (not yet
    trading) contributes nothing."""
    if not members:
        return pd.Series(dtype=float)
    cols = [str(m["n"]) for m in members]
    d = daily[cols].dropna(how="all")
    return (d.fillna(0.0) * [m["weight"] for m in members]).sum(axis=1)


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 20 or x.std() == 0:
        return {"days": int(len(x)), "net": None, "sharpe": None, "t": None, "maxdd": None}
    eq = x.cumsum(); dd = float((eq.cummax() - eq).max())
    return {"days": int(len(x)), "net": round(float(x.mean() * 365 * 100), 1), "sharpe": round(float(x.mean() / x.std() * math.sqrt(365)), 2),
            "t": round(float(x.mean() / x.std() * math.sqrt(len(x))), 2), "maxdd": round(dd * 100, 1),
            "by_year": {str(y): round(float(v.sum() * 100), 1) for y, v in x.groupby(_dates(x.index).year)}}


def _dates(idx) -> pd.DatetimeIndex:
    """Daily returns are indexed by day number since 1970 (pilot.loop.daily) or by date."""
    return pd.to_datetime(idx, unit="D") if pd.api.types.is_integer_dtype(idx) else pd.to_datetime(idx)


def member_shares(daily: pd.DataFrame, members: list[dict]) -> dict:
    """Each member's share of the book's total profit (of the sum of positive contributions when the total is not positive)."""
    con = {m["n"]: float(daily[str(m["n"])].dropna().sum() * m["weight"]) for m in members if str(m["n"]) in daily.columns}
    tot = sum(con.values())
    base = tot if tot > 0 else sum(v for v in con.values() if v > 0) or 1.0
    return {n: round(v / base, 3) for n, v in con.items()}


def verdict(val_daily: pd.DataFrame, members: list[dict], spec: dict) -> dict:
    """The validation judgement of the book."""
    st = stats(combine(val_daily, members)); sh = member_shares(val_daily, members); why = []
    if len(members) < spec["min_members"]:
        why.append(f"{len(members)} members (at least {spec['min_members']})")
    if st["net"] is None or st["net"] <= 0 or st["t"] < spec["min_t"]:
        why.append(f"net {st['net']}%/yr with t {st['t']} (needs > 0 with t >= {spec['min_t']})")
    if sh and max(sh.values()) > spec["max_member_share"]:
        why.append(f"one member earns {max(sh.values()):.0%} of the profit (limit {spec['max_member_share']:.0%})")
    return {"pass": not why, "reasons": why, "stats": st, "member_shares": sh}


def dev_text(members: list[dict], st: dict, spec: dict, rows: dict) -> str:
    """The book on development, for the council."""
    if not members:
        return ("THE BOOK (development): no members yet. The campaign's goal is a book of strategies that are different ideas: "
                f"each strategy that passes development joins if its daily returns correlate below {spec['max_corr']} with every member; "
                "the book is judged as a whole on validation.")
    L = [f"THE BOOK (development figures): {len(members)} members at equal risk; net {st['net']}%/yr, Sharpe {st['sharpe']}, t {st['t']}, "
         f"worst drawdown {st['maxdd']}%" + (f"; by year {' '.join(f'{y[2:]}:{v:+.0f}' for y, v in (st.get('by_year') or {}).items())}" if st.get("by_year") else "")]
    for m in members:
        r = rows.get(m["n"]) or {}
        L.append(f"- #{m['n']} [{(r.get('strategy') or {}).get('bar')}] {(r.get('strategy') or {}).get('name', '')}: weight {m['weight']:.2f}, development t {m['t']:.2f}")
    L.append(f"A new strategy joins the book when it passes development and its daily returns correlate below {spec['max_corr']} with every member: "
             "a different source of return adds more than a better version of a member. The book is judged as a whole on validation.")
    return "\n".join(L)
