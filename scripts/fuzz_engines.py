"""Randomized checks of the two engines.

  python3 scripts/fuzz_engines.py [--cases 3000] [--seed 0]

Each case draws random prices (with listings, delistings and missing funding), random sub-books, hold and delay, and:
  A  equal    with taker fills and no path rules the event engine and the vectorized engine give the same ledger
  B  books    for a random mix of rules (stops with cool-off, intrabar stops, vol target, kill switch, maker fills with
              fallback, margin) the ledger must add up from its own fills: positions = running sum of fills; gross =
              positions x returns + the move from each maker fill's price to the close (+ intrabar stop exits); fees
              and slippage = those of the fills; funding = positions after the bar's maker fills x rates; the
              per-instrument table sums to the bars
  C  causal   replacing all inputs after a random bar leaves every row, position and fill up to that bar unchanged
  D  limits   no position after a liquidation; gross never above leverage x equity when a leverage cap is set
  E  rules    with taker fills, the same random mix of rules gives the same bars, stop count, liquidation bar and
              kill-switch trips as scripts/reference_engine.py, a separate plain-loop simulator of the documented rules
Some cases also give opening prices with gaps (intrabar stops exit at the open when a bar gaps through the level), a
size-dependent impact cost on taker trades (checked in A, B and E), and a rebook function that replaces banned names
after a stop's cool-off (checked in E, both engines calling the same function).
Exit 0 if no case fails; failures print the seed of the case so it can be replayed."""
import argparse, json, sys
import numpy as np, pandas as pd
from bt.engine.vector import simulate
from bt.engine.event import simulate_event, parse_rules
from bt.engine.checks import poison, first_difference
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_engine as REF

COLS = ["gross", "fees", "slippage", "funding", "net", "gross_exposure", "net_exposure", "turnover"]
BAR = 4 * 3600 * 10**9


def world(rng):
    T = int(rng.integers(60, 220)); N = int(rng.integers(3, 9))
    r = rng.normal(0, rng.uniform(0.005, 0.05), (T, N)); close = 100 * np.exp(np.cumsum(r, axis=0))
    spread = np.abs(rng.normal(0, 0.01, (T, N)))
    high = close * (1 + spread); low = close * (1 - np.abs(rng.normal(0, 0.01, (T, N))))
    for j in range(N):                                         # listings and delistings
        if rng.uniform() < 0.25:
            k = int(rng.integers(1, T // 3)); close[:k, j] = high[:k, j] = low[:k, j] = np.nan
        if rng.uniform() < 0.2:
            k = int(rng.integers(2 * T // 3, T)); close[k:, j] = high[k:, j] = low[k:, j] = np.nan
    ret = pd.DataFrame(close).pct_change(fill_method=None).to_numpy()
    fund = rng.normal(0, 3e-4, (T, N)); fund[rng.uniform(size=(T, N)) < 0.05] = np.nan
    if rng.uniform() < 0.15:
        fund = None
    sigma = pd.DataFrame(np.log(close)).diff().rolling(12, min_periods=4).std().to_numpy()
    Wt = np.where(rng.uniform(size=(T, N)) < rng.uniform(0.1, 0.8), rng.normal(0, 0.3, (T, N)), 0.0)
    Wt[~np.isfinite(close)] = 0.0                               # sub-books only name instruments with a price, as strategies do
    Wt[rng.uniform(size=T) < 0.15] = 0.0
    Wt = Wt * float(rng.choice([1.0, 1.0, 3.0, 8.0]))           # some heavily leveraged books, so margin rules get exercised
    hold = int(rng.integers(1, 7)); delay = int(rng.integers(0, 3))
    start = int(rng.integers(hold + delay + 2, T // 2)); end = int(rng.integers(start + 5, T + 1))
    times = (np.arange(T) * BAR).astype(np.int64); ins = [f"x:perp:I{j}" for j in range(N)]
    fee = rng.uniform(0, 1e-3, N); slip = rng.uniform(0, 1e-3, N)
    open_ = None
    if rng.uniform() < 0.5:                                    # opens near the previous close, some bars gapping well beyond the range
        prev = np.vstack([close[:1], close[:-1]])
        open_ = prev * (1 + rng.normal(0, 0.003, (T, N))) * np.where(rng.uniform(size=(T, N)) < 0.08, 1 + rng.normal(0, 0.08, (T, N)), 1.0)
        open_[~np.isfinite(close)] = np.nan
        high = np.fmax(high, open_); low = np.fmin(low, open_)
    impact = None
    if rng.uniform() < 0.3:                                    # cost grows with order size; t may be one bar or every bar
        rate = rng.uniform(0, 2e-3, (T, N))
        impact = lambda t, a, rate=rate: a * rate[t] * (1 + 5 * a)
    rebook = None
    if rng.uniform() < 0.4:                                    # banned names replaced by the first free instrument with a price
        def rebook(t, banned, Wt=Wt, close=close):
            row = Wt[t].copy()
            for i, s_ in sorted(banned):
                if np.sign(row[i]) == s_:
                    free = [j for j in range(len(row)) if row[j] == 0.0 and np.isfinite(close[t, j]) and (j, np.sign(row[i])) not in banned]
                    if free:
                        row[free[0]] = row[i]
                    row[i] = 0.0
            return row
    return dict(T=T, N=N, close=close, high=high, low=low, ret=ret, fund=fund, sigma=sigma, Wt=Wt, hold=hold, delay=delay, start=start, end=end, times=times,
                ins=ins, fee=fee, slip=slip, open=open_, impact=impact, rebook=rebook)


def rules_of(rng, hold):
    risk = []; ex = {"type": "taker_flat"}; margin = None
    if hold >= 2 and rng.uniform() < 0.6:
        s = {"rule": "stop", "side": str(rng.choice(["long", "short", "both"])), "check": str(rng.choice(["close", "intrabar"]))}
        if rng.uniform() < 0.5:
            s["sigma"] = float(rng.uniform(0.5, 3))
        else:
            s["pct"] = float(rng.uniform(0.01, 0.15))
        if rng.uniform() < 0.5:
            s["cooloff_bars"] = int(rng.integers(1, 12))
        risk.append(s)
    if rng.uniform() < 0.3:
        risk.append({"rule": "vol_target", "annual_vol": float(rng.uniform(0.1, 1.0)), "lookback_days": float(rng.uniform(2, 8)), "max_scale": float(rng.uniform(1, 3))})
    if rng.uniform() < 0.3:
        k = {"rule": "kill_switch", "drawdown_pct": float(rng.uniform(0.02, 0.4))}
        if rng.uniform() < 0.6:
            k["resume_after_bars"] = int(rng.integers(1, 20))
        risk.append(k)
    if rng.uniform() < 0.5:
        ex = {"type": "maker", "offset_sigma": float(rng.uniform(0, 1.5)), "through_bps": float(rng.uniform(0, 30)), "fallback_after_bars": [None, 1, 2, 3][int(rng.integers(0, 4))]}
    if rng.uniform() < 0.3:
        margin = {"maintenance": float(rng.uniform(0.01, 0.5)), "liquidation_cost_bps": float(rng.uniform(0, 100))}
        if rng.uniform() < 0.5:
            margin["leverage"] = float(rng.uniform(0.3, 3))
    return risk, ex, margin


def run_event(w, risk, ex, margin, arrays=None, use_impact=True):
    a = arrays or {"close": w["close"], "high": w["high"], "low": w["low"], "ret": w["ret"], "funding": w["fund"], "sigma": w["sigma"], "Wt": w["Wt"], "open": w["open"]}
    mf = np.full(w["N"], 2e-4)
    return simulate_event(a["Wt"], w["hold"], w["times"], w["ins"], a["close"], a["high"], a["low"], a["ret"], a["funding"], a["sigma"], w["fee"], w["slip"],
                          w["start"], w["end"], w["delay"], rules=parse_rules(risk, w["hold"]), execution=ex, maker_fee=mf, margin=margin,
                          open_=a.get("open"), impact=w["impact"] if use_impact else None, rebook=w["rebook"])


def run_event_plain(w, use_impact=True):
    return run_event(w, [], {"type": "taker_flat"}, None, use_impact=use_impact)


def books(w, led, x, risk, ex, margin):
    """The ledger rebuilt from its own fills."""
    T, N = w["T"], w["N"]; col = {n: j for j, n in enumerate(w["ins"])}; idx = lambda t: (np.asarray(t) // BAR).astype(int)
    f = led.fills; ft = idx(f["time"]); fj = f["instrument"].map(col).to_numpy(); mk = (f["kind"] == "maker").to_numpy()
    Qf = np.zeros((T, N)); np.add.at(Qf, (ft, fj), f["qty"].to_numpy())              # all fills by bar
    Qm = np.zeros((T, N)); np.add.at(Qm, (ft[mk], fj[mk]), f["qty"].to_numpy()[mk])  # maker fills by bar
    before = np.vstack([np.zeros((1, N)), np.cumsum(Qf, axis=0)[:-1]])               # held coming into each bar
    p = led.positions; P = np.zeros((T, N)); P[idx(p["time"]), p["instrument"].map(col).to_numpy()] = p["weight"].to_numpy()
    b = led.bars; rows = idx(b["time"]); errs = []
    if np.abs(P[rows] - before[rows]).max() > 1e-9:
        errs.append(f"positions differ from the running sum of fills by {np.abs(P[rows] - before[rows]).max():.3g}")
    r = np.nan_to_num(w["ret"]); c = w["close"]
    gross = (before * r).sum(1)
    edge = np.zeros(T); qty = f["qty"].to_numpy(); px = f["price"].to_numpy()
    np.add.at(edge, ft[mk], qty[mk] * (c[ft[mk], fj[mk]] / px[mk] - 1))
    gross = gross + edge
    ev = x["events"]; st = ev[ev["kind"] == "stop"]
    st = st[st["held"].notna()]                                                       # intrabar exits: the held share leaves at the stop price, not the close
    if len(st):
        et = idx(st["time"]); ej = st["instrument"].map(col).to_numpy(); prev = c[et - 1, ej]; now = c[et, ej]
        adj = np.where(np.isfinite(prev) & np.isfinite(now) & (prev > 0), st["held"].to_numpy() * (st["price"].to_numpy() - now) / prev, 0.0)
        np.add.at(gross, et, adj)
    if np.abs(gross[rows] - b["gross"].to_numpy()).max() > 1e-9:
        errs.append(f"gross differs from positions x returns + fill edges by {np.abs(gross[rows] - b['gross'].to_numpy()).max():.3g}")
    fee_t = np.zeros(T + 1); slip_t = np.zeros(T + 1)
    np.add.at(fee_t, ft[~mk] + 1, f["fee"].to_numpy()[~mk]); np.add.at(fee_t, ft[mk], f["fee"].to_numpy()[mk]); np.add.at(slip_t, ft[~mk] + 1, f["slippage"].to_numpy()[~mk])
    liq = x["liquidated_at"]
    first = rows[0]
    ok = rows > first                                                                 # the first row may carry nothing owed from before the run
    if np.abs(-fee_t[rows][ok] - b["fees"].to_numpy()[ok]).max(initial=0) > 1e-9:
        errs.append("fees differ from the fills' fees")
    if np.abs(-slip_t[rows][ok] - b["slippage"].to_numpy()[ok]).max(initial=0) > 1e-9:
        errs.append(f"slippage differs from the fills' slippage by {np.abs(-slip_t[rows][ok] - b['slippage'].to_numpy()[ok]).max():.3g}")
    if w["fund"] is not None:
        fu = -((before + Qm) * np.nan_to_num(w["fund"])).sum(1)
        if np.abs(fu[rows] - b["funding"].to_numpy()).max() > 1e-9:
            errs.append("funding differs from positions x rates")
    m = b[b["phase"] == "measure"]; bi = led.by_instrument
    tot = m["gross"].sum() + m["fees"].sum() + m["slippage"].sum() + m["funding"].sum()
    if abs(bi["net"].sum() - tot) > 1e-9:
        errs.append(f"per-instrument table sums to {bi['net'].sum():.6g}, bars to {tot:.6g}")
    if abs((b["gross"] + b["fees"] + b["slippage"] + b["funding"] - b["net"]).abs().max()) > 1e-12:
        errs.append("net is not gross + fees + slippage + funding")
    after = np.cumsum(Qf, axis=0)
    if liq is not None:
        k = int(liq // BAR)
        if np.abs(after[k:w["end"]]).max(initial=0) > 1e-9:
            errs.append("a position exists after the liquidation")
    if margin and margin.get("leverage") is not None and ex["type"] == "taker_flat":
        eq = 1 + np.cumsum(np.where(np.isin(np.arange(T), rows), 0.0, 0.0))
        net = np.zeros(T); net[rows] = b["net"].to_numpy(); eq = 1 + np.cumsum(net)
        g = np.abs(after).sum(1)
        bad = [t for t in rows if g[t] > margin["leverage"] * max(eq[t], 0) + 1e-9]
        if bad:
            errs.append(f"gross above leverage x equity at bar {bad[0]}")
    return errs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", type=int, default=3000); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    fails = []; n = {"equal": 0, "books": 0, "rules": 0, "causal": 0}
    seen = {"stop": 0, "vol_target": 0, "kill_switch": 0, "maker": 0, "margin": 0, "liquidations": 0, "stops_fired": 0, "kills": 0, "open_prices": 0, "impact": 0,
            "rebook": 0, "gap_exits": 0, "rebooked_bars": 0}
    for k in range(a.cases):
        seed = a.seed * 1_000_000 + k; rng = np.random.default_rng(seed); w = world(rng)
        try:
            v = simulate(w["Wt"], w["hold"], w["times"], w["ins"], w["close"], w["ret"], w["fund"], w["fee"], w["slip"], w["start"], w["end"], w["delay"], impact=w["impact"])
            e, _ = run_event_plain(w)
            d = float(np.nanmax(np.abs(v.bars[COLS].to_numpy() - e.bars[COLS].to_numpy())))
            cv, ce = v.bars["funding_cov"].to_numpy(), e.bars["funding_cov"].to_numpy()
            if d > 1e-10 or list(v.bars["time"]) != list(e.bars["time"]) or list(v.bars["phase"]) != list(e.bars["phase"]) or not np.allclose(cv, ce, equal_nan=True, atol=1e-9):
                fails.append({"seed": seed, "check": "equal", "detail": f"max difference {d:.3g}"})
            n["equal"] += 1
            risk, ex, margin = rules_of(rng, w["hold"])
            led, x = run_event(w, risk, ex, margin)
            for r_ in risk:
                seen[r_["rule"]] += 1
            seen["maker"] += ex["type"] == "maker"; seen["margin"] += margin is not None; seen["liquidations"] += x["liquidated_at"] is not None
            seen["stops_fired"] += int((x["events"]["kind"] == "stop").sum()); seen["kills"] += x["kill_switch_trips"]
            seen["open_prices"] += w["open"] is not None; seen["impact"] += w["impact"] is not None; seen["rebook"] += w["rebook"] is not None
            stp = x["events"][(x["events"]["kind"] == "stop") & x["events"]["held"].notna()]
            if w["open"] is not None and len(stp):
                ti = (stp["time"].to_numpy() // BAR).astype(int); ij = stp["instrument"].map({n_: j for j, n_ in enumerate(w["ins"])}).to_numpy()
                seen["gap_exits"] += int(np.isclose(stp["price"].to_numpy(), w["open"][ti, ij]).sum())
            if w["rebook"] is not None and any(r_["rule"] == "stop" and r_.get("cooloff_bars") for r_ in risk):
                seen["rebooked_bars"] += int(len(x["events"]) > 0)
            for msg in books(w, led, x, risk, ex, margin):
                fails.append({"seed": seed, "check": "books", "detail": msg, "rules": [r_["rule"] for r_ in risk], "fill": ex["type"], "margin": margin is not None})
            n["books"] += 1
            led_t, x_t = run_event(w, risk, {"type": "taker_flat"}, margin)
            ref, info = REF.simulate(w["Wt"], w["hold"], w["close"], w["high"], w["low"], w["ret"], w["fund"], w["sigma"], w["fee"], w["slip"], w["start"], w["end"], w["delay"], risk, margin,
                                     open_=w["open"], impact=w["impact"], rebook=w["rebook"])
            rr = (led_t.bars["time"].to_numpy() // BAR).astype(int)
            dd = max(float(np.abs(ref[c_][rr] - led_t.bars[c_].to_numpy()).max()) for c_ in ("gross", "fees", "slippage", "funding"))
            liq_e = None if x_t["liquidated_at"] is None else int(x_t["liquidated_at"] // BAR)
            if dd > 1e-9 or info["stops"] != x_t["stops"] or info["liquidated"] != liq_e or info["kills"] != x_t["kill_switch_trips"]:
                fails.append({"seed": seed, "check": "rules", "detail": f"max bar difference {dd:.3g}; stops {info['stops']} vs {x_t['stops']}; liquidation {info['liquidated']} vs {liq_e}; kills {info['kills']} vs {x_t['kill_switch_trips']}",
                              "rules": [r_ for r_ in risk], "margin": margin, "hold": w["hold"], "delay": w["delay"]})
            n["rules"] += 1
            if k % 3 == 0:
                cut = int(rng.integers(w["start"], w["end"] - 1))
                A = {"close": w["close"], "high": w["high"], "low": w["low"], "ret": w["ret"], "funding": w["fund"], "sigma": w["sigma"], "Wt": w["Wt"], "open": w["open"]}
                Z = poison(A, cut, rng); Z["close"][~np.isfinite(w["close"])] = np.nan
                for kk in ("high", "low", "open"):
                    if Z[kk] is not None:
                        Z[kk][~np.isfinite(w["close"])] = np.nan
                Z["ret"] = pd.DataFrame(Z["close"]).pct_change(fill_method=None).to_numpy()
                led2, _ = run_event(w, risk, ex, margin, arrays=Z)
                df = first_difference(led, led2, int(w["times"][cut]))
                if df:
                    fails.append({"seed": seed, "check": "causal", "detail": df, "rules": [r_["rule"] for r_ in risk], "fill": ex["type"], "cut": cut})
                n["causal"] += 1
        except Exception as exc:                                                      # noqa: BLE001  (a crash is a failure of the case)
            fails.append({"seed": seed, "check": "crash", "detail": f"{type(exc).__name__}: {exc}"})
    by = {}
    for f_ in fails:
        by[f_["check"]] = by.get(f_["check"], 0) + 1
    print(json.dumps({"cases": a.cases, "checked": n, "rules_drawn": {k_: int(v_) for k_, v_ in seen.items()}, "failures": len(fails), "by_check": by, "first": fails[:8]}, default=str))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
