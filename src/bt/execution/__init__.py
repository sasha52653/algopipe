"""Execution specs (schema execution/1): fill model, fee table, funding, margin.

Fill types
  taker_flat    fills at the close of bar T + delay_bars; cost per unit of traded weight = taker fee + slippage_bps
  taker_impact  as taker_flat, plus a market-impact cost that grows with order size relative to the instrument's
                average daily dollar volume (needs capital_usd): curve {"type": "sqrt", "spread_bps", "coef"} gives
                spread + coef x daily sigma x sqrt(order_usd / adv_usd); curve {"type": "table", "points": [[share of
                adv, bps], ...]} interpolates a fitted table (flat beyond its ends)
  maker         limit orders at the decision close -/+ offset_sigma x sigma, filled during the next bar only if it
                trades through the limit by through_bps; unfilled orders are re-posted; fallback_after_bars unfilled
                bars (null: never) turn the order into a taker trade. Event engine only.
All costs scale with cost_multiplier. Margin (event engine): leverage caps gross at leverage x equity; equity at or
below maintenance x gross liquidates the book at liquidation_cost_bps."""
from __future__ import annotations
import json
import numpy as np


def load(path_or_obj) -> dict:
    s = json.load(open(path_or_obj)) if isinstance(path_or_obj, str) else path_or_obj
    from ..schemas import validate
    validate(s, "execution")
    f = s["fill"]; t = f["type"]
    if t == "taker_impact":
        if "capital_usd" not in s:
            raise ValueError("fill taker_impact needs capital_usd (order sizes in dollars)")
        c = f.get("curve") or {}
        if c.get("type") not in ("sqrt", "table"):
            raise ValueError("fill taker_impact needs curve {'type': 'sqrt', 'spread_bps', 'coef'} or {'type': 'table', 'points'}")
        if c["type"] == "table" and (len(c.get("points", [])) < 2 or any(len(p) != 2 for p in c["points"])):
            raise ValueError("an impact table needs at least two [share_of_adv, bps] points")
    if t == "maker":
        fb = f.get("fallback_after_bars")
        if fb is not None and fb < 1:
            raise ValueError("fallback_after_bars must be at least 1, or null for no fallback")
        for k, row in s.get("fees", {}).items():
            if "maker_bps" not in row:
                raise ValueError(f"fill maker needs maker_bps in the fee row {k!r}")
    if s.get("constraints"):
        raise ValueError("execution constraints (min_order_usd, lot_rounding, respect_oi_caps, max_participation) are not available in version 1")
    m = s.get("margin")
    if m is not None:
        if not isinstance(m.get("maintenance", 0.05), (int, float)):
            raise ValueError("margin maintenance must be a fraction of gross exposure in version 1 (no venue table in the store yet)")
        if not 0 <= m.get("maintenance", 0.05) < 1:
            raise ValueError("margin maintenance is a fraction of gross exposure, between 0 and 1")
        if "leverage" in m and not m["leverage"] > 0:
            raise ValueError("margin leverage must be positive")
    return s


def delay_bars(spec: dict) -> int:
    return int(spec["fill"].get("delay_bars", 0))


def needs_event(spec: dict) -> bool:
    """Maker fills and margin depend on the path of positions."""
    return spec["fill"]["type"] == "maker" or spec.get("margin") is not None


def _rows(spec, instruments):
    fees = spec.get("fees", {}); out = []
    for ins in instruments:
        venue_kind = ":".join(ins.split(":")[:2])
        row = fees.get(venue_kind) or fees.get("default")
        if row is None:
            raise ValueError(f"execution spec has no fee row for {venue_kind!r} and no default")
        out.append(row)
    return out


def cost_rates(spec: dict, instruments) -> tuple[np.ndarray, np.ndarray]:
    """(taker fee, slippage) per instrument, as fractions of traded notional."""
    m = float(spec.get("cost_multiplier", 1.0)); slip = float(spec["fill"].get("slippage_bps", 0.0))
    fee = np.array([r["taker_bps"] for r in _rows(spec, instruments)], float)
    return fee * m * 1e-4, np.full(len(instruments), slip * m * 1e-4)


def maker_rates(spec: dict, instruments) -> np.ndarray:
    m = float(spec.get("cost_multiplier", 1.0))
    return np.array([r.get("maker_bps", 0.0) for r in _rows(spec, instruments)], float) * m * 1e-4


def impact_model(spec: dict, adv_usd: np.ndarray, sigma: np.ndarray, bpd: int):
    """impact(t, abs_qty) -> impact cost (fraction of capital) of taker trades of abs_qty (weights) at close t; t may be
    an int (one row) or an index array matching abs_qty's rows. None unless the fill type is taker_impact.
    A missing or zero ADV counts as an order of the whole day's volume."""
    if spec["fill"]["type"] != "taker_impact":
        return None
    c = spec["fill"]["curve"]; cap = float(spec["capital_usd"]); m = float(spec.get("cost_multiplier", 1.0))
    adv = np.where(np.isfinite(adv_usd) & (adv_usd > 0), adv_usd, np.nan)
    sd = sigma * np.sqrt(bpd)

    def impact(t, a):
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(np.isfinite(adv[t]), a * cap / adv[t], 1.0)
        if c["type"] == "sqrt":
            bps = float(c.get("spread_bps", 0.0)) + 1e4 * float(c["coef"]) * np.nan_to_num(sd[t]) * np.sqrt(share)
        else:
            x, y = np.array(c["points"], float).T
            bps = np.interp(share, x, y)
        return np.where(a > 0, a * bps * 1e-4 * m, 0.0)
    return impact


def funding_enabled(spec: dict) -> bool:
    return bool(spec.get("funding", {}).get("enabled", True))
