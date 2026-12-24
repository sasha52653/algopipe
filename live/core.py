"""Pure rules of the live executor: no network, no clock, no files. Everything here is covered by tests/unit/test_live.py."""
from __future__ import annotations
import math


def check_decision(weights: dict, code: str, cfg: dict) -> str | None:
    """Why this decision must not be traded, or None."""
    w = list(weights.values())
    if cfg.get("code") and code != cfg["code"]:
        return f"the strategy's code changed ({code}, expected {cfg['code']})"
    if any(not math.isfinite(x) for x in w):
        return "a weight is not a number"
    if len(w) < cfg["min_names"]:
        return f"only {len(w)} coins"
    if sum(map(abs, w)) > cfg["sane_gross"]:
        return f"total size {sum(map(abs, w)):.2f} above {cfg['sane_gross']}"
    if max(map(abs, w)) > cfg["sane_weight"]:
        return f"one coin at {max(map(abs, w)):.2f}, above {cfg['sane_weight']}"
    if abs(sum(w)) > cfg["sane_net"]:
        return f"long and short differ by {sum(w):+.2f}"
    return None


def round_px(px: float, sz_decimals: int) -> float:
    """Hyperliquid perps: 5 significant figures and at most 6 - szDecimals decimals."""
    return round(float(f"{px:.5g}"), 6 - sz_decimals)


def plan(weights: dict, pos: dict, equity: float, mids: dict, meta: dict, cfg: dict) -> tuple[list, list]:
    """Orders that bring the account to the target weights -> (orders, notes). meta: coin -> (szDecimals, is delisted).
    Changes under 60% of the exchange's minimum order wait until they have grown; from there up to the minimum they are sent at the minimum."""
    gross = sum(map(abs, weights.values())); k = min(1.0, cfg["max_gross"] / gross) if gross > 0 else 0.0
    lo = cfg["min_order"]; orders, notes = [], []
    if k < 1 and weights:
        notes.append(f"scaled from {gross:.2f} to {cfg['max_gross']:.2f} times the capital")
    for c in sorted(set(weights) | set(pos)):
        cur = pos.get(c, 0.0); px = mids.get(c); w = weights.get(c, 0.0) * k
        if cur == 0 and w == 0:
            continue
        if px is None or c not in meta or meta[c][1]:
            notes.append(f"{c}: no market"); continue
        dec = meta[c][0]
        if w == 0:
            orders.append({"coin": c, "buy": cur < 0, "sz": round(abs(cur), dec), "reduce": True, "usd": abs(cur) * px}); continue
        d = w * equity / px - cur; usd = abs(d) * px
        if usd < .6 * lo:
            continue
        sz = round(abs(d), dec)
        if sz * px < lo:
            sz = math.ceil(lo / px * 10 ** dec) / 10 ** dec
        reduce = cur != 0 and (d > 0) != (cur > 0) and w * cur > 0
        if reduce:
            sz = min(sz, round(abs(cur), dec))
        if sz > 0:
            orders.append({"coin": c, "buy": d > 0, "sz": sz, "reduce": reduce, "usd": sz * px})
    orders.sort(key=lambda o: (not o["reduce"], -o["usd"]))
    return orders, notes


def walk(levels: list, buy: bool, sz: float, limit: float) -> tuple[float, float]:
    """Fill an immediate-or-cancel order against [bids, asks] -> (filled size, average price)."""
    got = cost = 0.0
    for lv in levels[1] if buy else levels[0]:
        px, q = float(lv["px"]), float(lv["sz"])
        if (px > limit) if buy else (px < limit):
            break
        take = min(q, sz - got); got += take; cost += take * px
        if got >= sz - 1e-12:
            break
    return got, (cost / got if got else 0.0)


def breach(equity: float, day_start: float, start: float, cfg: dict) -> str | None:
    """Loss limits -> the reason to close everything, or None."""
    if equity <= start * (1 - cfg["total_loss"]):
        return f"account at {equity / start - 1:+.1%} since the start (limit -{cfg['total_loss']:.0%})"
    if equity <= day_start * (1 - cfg["day_loss"]):
        return f"account at {equity / day_start - 1:+.1%} today (limit -{cfg['day_loss']:.0%})"
    return None
