"""The machine screen: every input the data holds, in every simple form, tested blindly - the tree's anomaly feed.

The council's own screen (pilot.screen) measures about a hundred hand-picked single inputs. This one enumerates:

  singles      every screen input and every campaign formula (config screen.extra), plus the inputs the screen leaves out
  transforms   each single as its level, its change over a lookback (delta) and its place in its own history (ts_rank)
  conditions   the strongest singles again within a state: the upper and lower half of the coins by liquidity, volatility,
               leverage, funding, age and beta, and in rising and falling markets

each at every holding horizon, as the same book as the screen (long the top fifth, short the bottom fifth, costs and
funding included), with one false-discovery control over all tests of the timeframe. No model is called.

What survives is NOT a finding: thousands of blind tests on a short history leave flukes that look like effects. The
survivors go to the council as questions ("why would this pay?"); one enters the tree only as a claim with a mechanism
whose other predictions hold (origin "data", a higher bar). Run with: python -m pilot anomalies --config ... [--bar 1h]"""
from __future__ import annotations
import json, os, time
import numpy as np
from . import screen as SC

MORE = ("unlock_days()", "unlock_since()", "sigma()", "beta_alt2()", "sum(resid_lret2(), {L})", "funding_ann(bars={L}) - funding_ann(bars=180)")
CROSS = ("logadv_rel()", "logsig()", "oi_turn()", "funding_ann(bars={D})", "listing_age_days()", "beta()", "spread(bars={D})", "mom(bars={W})")
MARKET = ("mkt(bars={D}) > 0", "mkt(bars={D}) < 0", "mkt(bars={W}) > 0", "mkt(bars={W}) < 0", "alt(bars={D}) > 0", "alt(bars={D}) < 0", "mkt_volr() > 1", "mkt_volr() < 1")
DEFAULT = {"q": 0.1, "top_singles": 24, "top": 40, "transforms": True, "conditions": True}


def bars_per_day(bar: str) -> int:
    from bt.util import BAR_NS
    return int(86400 * 10**9 // BAR_NS[bar])


def singles(bar: str, extra=None) -> list[str]:
    L = SC.LOOKBACKS[bar]; out = SC.candidates(bar) + SC.extra(bar, extra)
    for t in MORE:
        out += [t.replace("{L}", str(k)) for k in L] if "{L}" in t else [t]
    return list(dict.fromkeys(out))


def transforms(base: list[str], bar: str) -> list[str]:
    """Each input's change over a mid lookback and its place in its own 30-day history."""
    k = SC.LOOKBACKS[bar][2]; w = 30 * bars_per_day(bar)
    out = []
    for f in base:
        out += [f"delta({f}, {k})", f"ts_rank({f}, {w})"]
    return out


def conditions(tops: list[str], bar: str) -> list[str]:
    d = bars_per_day(bar); sub = lambda t: t.replace("{D}", str(d)).replace("{W}", str(7 * d))
    out = []
    for f in tops:
        for c in CROSS:
            out += [f"where(rank({sub(c)}) > 0.5, {f}, 0/0)", f"where(rank({sub(c)}) < 0.5, {f}, 0/0)"]
        out += [f"where({sub(m)}, {f}, 0/0)" for m in MARKET]
    return out


def combine(parts: list[dict], q: float, top: int) -> dict:
    """One false-discovery control over every test of the parts (screen results); the survivors that are discoveries under it."""
    tests = [(i, r) for i, sc in enumerate(parts) for r in sc["all"]]
    keep = SC.bh([r["p"] for _, r in tests], q) if tests else []
    found = {(i, r["formula"], r["h"]) for (i, r), k in zip(tests, keep) if k}
    out = []
    for i, sc in enumerate(parts):
        out += [dict(s, stage=sc.get("stage")) for s in sc["survivors"] if (i, s["formula"], s["h"]) in found]
    out.sort(key=lambda s: -abs(s["t"]))
    return {"tests": len(tests), "candidates": sum(sc["candidates"] for sc in parts), "discoveries": int(sum(keep)), "survivors": out[:top],
            "survivors_all": len(out), "skipped": {k: v for sc in parts for k, v in sc["skipped"].items()}}


def run(P, bar: str, spec: dict | None = None, log=lambda m: None) -> dict:
    """The machine screen of one timeframe on its development data -> anomalies_<bar>.json in the tree's folder."""
    from bt import execution as EX
    from .loop import dev_window
    cfg = P.cfg; spec = {**DEFAULT, **(spec or {})}
    path = os.path.join(os.path.expanduser(cfg["tree"]["path"]), f"anomalies_{bar}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scs = cfg.get("screen") or {}
    P.use(bar)
    cx = P.sess.context(P.dk, {"universe": {**SC.UNIVERSE, **(scs.get("universe") or {})}})
    mv = cx.panel; w = dev_window(P.tcfg)
    fee, slip = EX.cost_rates(P.ex, list(mv.instruments)); cost = float(np.median(fee + slip)) if len(fee) else 0.0
    fund = mv["funding"] if "funding" in mv.fields else None
    t0 = time.time(); n = {"i": 0}

    def tick(m):
        n["i"] += 1
        if n["i"] % 50 == 0:
            log(f"anomalies {bar}: {n['i']} formulas, {time.time() - t0:.0f}s")
    base = singles(bar, scs.get("extra"))
    first = base + (transforms(base, bar) if spec["transforms"] else [])
    a = SC.run(cx, mv["close"], mv.times, w["from"], w["to"], bar, cost, float(spec["q"]), formulas=first, log=tick, funding=fund)
    a["stage"] = "input"
    parts = [a]
    if spec["conditions"]:
        best = {}
        for r in a["all"]:
            if r["net_abs"] > 0 and abs(r["t"]) > abs(best.get(r["formula"], 0.0)):
                best[r["formula"]] = r["t"]
        tops = [f for f, _ in sorted(best.items(), key=lambda kv: -abs(kv[1]))[:int(spec["top_singles"])]]
        b = SC.run(cx, mv["close"], mv.times, w["from"], w["to"], bar, cost, float(spec["q"]), formulas=conditions(tops, bar), log=tick, funding=fund)
        b["stage"] = "conditioned"; parts.append(b)
    out = combine(parts, float(spec["q"]), int(spec["top"]))
    out.update(bar=bar, **{"from": w["from"], "to": w["to"]}, q=float(spec["q"]), seconds=round(time.time() - t0), time=time.strftime("%Y-%m-%d %H:%M"))
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, default=float, indent=1)
    os.replace(path + ".tmp", path)
    log(f"anomalies {bar}: {out['candidates']} formulas, {out['tests']} tests, {out['discoveries']} discoveries, {out['survivors_all']} pay after costs ({out['seconds']}s)")
    return out


def load(tree_dir: str, bars) -> list[dict]:
    """The survivors of every timeframe's machine screen, strongest first (empty when it has not been run)."""
    out = []
    for b in bars:
        p = os.path.join(os.path.expanduser(tree_dir), f"anomalies_{b}.json")
        if os.path.exists(p):
            out += [dict(s, bar=b) for s in json.load(open(p)).get("survivors", [])]
    return sorted(out, key=lambda s: -abs(s["t"]))
