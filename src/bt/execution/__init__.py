"""Execution specs (schema execution/1), phase-2 subset: flat taker costs with an optional fill delay.
Cost per unit of traded weight = (taker fee + slippage) x cost_multiplier, looked up per '<venue>:<kind>' prefix."""
from __future__ import annotations
import json
import numpy as np


def load(path_or_obj) -> dict:
    s = json.load(open(path_or_obj)) if isinstance(path_or_obj, str) else path_or_obj
    from ..schemas import validate
    validate(s, "execution")
    if s["fill"]["type"] != "taker_flat":
        raise ValueError(f"fill type {s['fill']['type']!r} is not available yet (event engine, phase 5)")
    return s


def delay_bars(spec: dict) -> int:
    return int(spec["fill"].get("delay_bars", 0))


def cost_rates(spec: dict, instruments) -> tuple[np.ndarray, np.ndarray]:
    """(fee, slippage) per instrument, as fractions of traded notional."""
    fees = spec.get("fees", {}); m = float(spec.get("cost_multiplier", 1.0)); slip = float(spec["fill"].get("slippage_bps", 0.0))
    fee = np.empty(len(instruments))
    for j, ins in enumerate(instruments):
        venue_kind = ":".join(ins.split(":")[:2])
        row = fees.get(venue_kind) or fees.get("default")
        if row is None:
            raise ValueError(f"execution spec has no fee row for {venue_kind!r} and no default")
        fee[j] = row["taker_bps"]
    return fee * m * 1e-4, np.full(len(instruments), slip * m * 1e-4)


def funding_enabled(spec: dict) -> bool:
    return bool(spec.get("funding", {}).get("enabled", True))
