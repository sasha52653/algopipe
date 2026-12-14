"""A slow, plain reference simulator for the path-dependent rules, written separately from bt.engine.event (it imports
nothing from bt) and structured differently: lots are dictionaries, everything is a Python loop over instruments.
Taker fills only. Used by scripts/fuzz_engines.py to check stops, cool-offs, intrabar stops, vol target, kill switch,
margin, liquidation, leverage caps and delay on thousands of random cases.

Rules, in the order they apply at the close of bar t (from the design document):
  1. P&L of the bar on the positions held, the costs owed for the previous close's trades, funding on the positions
  2. intrabar stops on lots opened before t (also those expiring at t): the bar's low (longs) or high (shorts) against
     the entry; exit at the stop level (or the previous close if that is already through it), on the stopped lot's
     share of the held position (positions / lot totals: below 1 under a leverage cap); then the equity peak
  3. margin: equity (1 + cumulative net) <= maintenance x gross still held after the intrabar stops (or equity <= 0 when
     flat) -> everything is closed now at the liquidation cost and
     nothing trades afterwards
  4. lots whose holding period ends at t leave; then stops on the close for lots opened before t: adverse move from the
     entry price >= sigma x volatility at entry x sqrt(horizon), or >= pct. A stop with a cool-off bans that instrument
     and side from sub-books decided at t+1 .. t+cooloff
  5. kill switch: drawdown of cumulative net from its peak >= limit -> flat; the strategy decides again
     resume_after_bars later (flat for that many bars) with the peak reset, or never
  6. the sub-book decided at t (banned names dropped, scaled by the vol target) is opened delay_bars later as lots of
     weight / hold_bars, each held hold_bars bars
  7. positions are traded to the sum of the open lots (scaled down to leverage x equity if capped) at this close
"""
import math
import numpy as np, pandas as pd


def vol_scale(Wt, hold, ret, fund, annual_vol, lookback_days, max_scale, bpd=6):
    T, N = Wt.shape
    held = np.zeros((T, N))
    for t in range(T):                                   # the unscaled staggered book: mean of the last `hold` sub-books
        for s in range(max(0, t - hold + 1), t + 1):
            held[t] += Wt[s] / hold
    pnl = [math.nan] * T
    for t in range(1, T):
        if np.abs(held[t - 1]).sum() > 0:
            x = 0.0
            for j in range(N):
                r = ret[t, j] if np.isfinite(ret[t, j]) else 0.0
                f = fund[t, j] if fund is not None and np.isfinite(fund[t, j]) else 0.0
                x += held[t - 1, j] * (r - f)
            pnl[t] = x
    lb = max(int(round(lookback_days * bpd)), 4); need = max(lb // 2, 2); out = np.ones(T)
    for t in range(T):
        w = [v for v in pnl[max(0, t - lb + 1):t + 1] if not math.isnan(v)]
        if len(w) >= need:
            sd = float(np.std(w, ddof=1))
            if sd > 0:
                out[t] = min(max(annual_vol / (sd * math.sqrt(365 * bpd)), 0.0), max_scale)
    return out


def simulate(Wt, hold, close, high, low, ret, fund, sigma, fee, slip, start, end, delay=0, risk=(), margin=None, bpd=6,
             open_=None, impact=None, rebook=None):
    """open_: opening prices (an intrabar stop that gaps through exits at the open; without it, at the previous close).
    impact(t, abs_qty) -> extra slippage of the trades at close t. rebook(t, banned) -> the sub-book for t without the
    banned (instrument, side) pairs (default: banned names are dropped)."""
    T, N = Wt.shape
    stops = [r for r in risk if r["rule"] == "stop"]
    vt = next((r for r in risk if r["rule"] == "vol_target"), None); ks = next((r for r in risk if r["rule"] == "kill_switch"), None)
    scale = vol_scale(Wt, hold, ret, fund, vt["annual_vol"], vt.get("lookback_days", 60), vt.get("max_scale", 2.0), bpd) if vt else np.ones(T)
    first = max(0, start - hold - delay - 1)
    pos = [0.0] * N; lots = []; owed_fee = 0.0; owed_slip = 0.0; bans = []; queue = {}
    cum = 0.0; peak = 0.0; dead = False; killed_until = -1
    out = {k: np.zeros(T) for k in ("gross", "fees", "slippage", "funding")}; n_stop = 0; liquidated = None; kills = 0
    for t in range(first, end):
        g = 0.0; fu = 0.0
        for j in range(N):
            if pos[j] != 0.0:
                if np.isfinite(ret[t, j]):
                    g += pos[j] * ret[t, j]
                if fund is not None and np.isfinite(fund[t, j]):
                    fu -= pos[j] * fund[t, j]
        out["gross"][t] = g; out["fees"][t] = -owed_fee; out["slippage"][t] = -owed_slip; out["funding"][t] = fu
        cum += g - owed_fee - owed_slip + fu; owed_fee = owed_slip = 0.0
        extra = [0.0] * N; flatten = False

        def run_stops(check, lots):
            nonlocal cum, n_stop
            rs = [r for r in stops if r.get("check", "close") == check]
            if not rs:
                return lots
            total = [0.0] * N
            for l in lots:
                total[l["j"]] += l["w"]
            for rule in rs:
                keep = []
                for l in lots:
                    side_ok = rule.get("side", "both") in ("both", "long" if l["w"] > 0 else "short")
                    hit = False
                    if side_ok and l["opened"] < t and np.isfinite(l["entry"]):
                        lim = rule["pct"] if "pct" in rule else rule["sigma"] * l["sigma"] * math.sqrt(rule.get("horizon_bars", hold))
                        j = l["j"]
                        px = close[t, j] if check == "close" else (low[t, j] if l["w"] > 0 else high[t, j])
                        if np.isfinite(px) and np.isfinite(lim):
                            move = (px / l["entry"] - 1) * (-1 if l["w"] > 0 else 1)
                            hit = move >= lim
                        if hit:
                            n_stop += 1 if t >= start else 0
                            if check == "intrabar":
                                level = l["entry"] * (1 - lim) if l["w"] > 0 else l["entry"] * (1 + lim)
                                prev = close[t - 1, j]
                                gap = open_[t, j] if open_ is not None and np.isfinite(open_[t, j]) else prev
                                exit_px = level if not np.isfinite(gap) else (min(level, gap) if l["w"] > 0 else max(level, gap))
                                held = l["w"] * pos[j] / total[j] if abs(total[j]) > 1e-9 else 0.0
                                cut[j] += held
                                if np.isfinite(prev) and prev > 0 and np.isfinite(close[t, j]):
                                    adj = held * (exit_px - close[t, j]) / prev
                                    out["gross"][t] += adj; cum += adj
                            if rule.get("cooloff_bars"):
                                bans.append((j, 1 if l["w"] > 0 else -1, t, t + rule["cooloff_bars"]))
                    if not hit:
                        keep.append(l)
                lots = keep
            return lots

        # 2 intrabar stops, then the peak
        cut = [0.0] * len(pos)                                     # the part of the position the stops exited during the bar
        lots = run_stops("intrabar", lots)
        peak = max(peak, cum)
        # 3 margin
        if margin is not None and not dead:
            left = [p - c for p, c in zip(pos, cut)]                # still held at the close
            gross_now = sum(abs(p) for p in left)
            if (gross_now > 0 and 1.0 + cum <= margin.get("maintenance", 0.05) * gross_now) or (gross_now == 0 and 1.0 + cum <= 0):
                dead = True; liquidated = t; lots = []; flatten = True
                extra = [margin.get("liquidation_cost_bps", 50.0) * 1e-4 * abs(p) for p in left]
        # 4 expiry, stops on the close
        lots = [l for l in lots if l["until"] > t]
        lots = run_stops("close", lots)
        # 5 kill switch
        if ks is not None and not dead:
            if killed_until == t:
                peak = cum
            if killed_until <= t and peak - cum >= ks["drawdown_pct"]:
                killed_until = t + ks["resume_after_bars"] if ks.get("resume_after_bars") else end
                lots = []; queue = {}; flatten = True; kills += 1
        # 6 the sub-book decided now, opened after the delay
        active = (not dead) and killed_until <= t
        if active:
            row = [float(Wt[t, j]) for j in range(N)]
            banned = {(j, float(side)) for (j, side, f, until) in bans if f < t <= until}
            if banned and rebook is not None:
                row = [float(x) for x in rebook(t, banned)]
            else:
                for (j, side) in banned:
                    if row[j] != 0.0 and (1 if row[j] > 0 else -1) == side:
                        row[j] = 0.0
            row = [x * scale[t] for x in row]
            if any(x != 0.0 for x in row):
                q = queue.setdefault(t + delay, [0.0] * N)
                for j in range(N):
                    q[j] += row[j]
        if t in queue:
            row = queue.pop(t)
            if active:
                for j in range(N):
                    if row[j] != 0.0:
                        lots.append({"j": j, "w": row[j] / hold, "opened": t, "until": t + hold, "entry": close[t, j], "sigma": sigma[t, j]})
        # 7 trade to the lots' total
        target = [0.0] * N
        for l in lots:
            target[l["j"]] += l["w"]
        target = [0.0 if abs(x) <= 1e-9 else x for x in target]
        if margin is not None and margin.get("leverage") is not None:
            cap = margin["leverage"] * max(1.0 + cum, 0.0); gt = sum(abs(x) for x in target)
            if gt > cap:
                target = [x * cap / gt for x in target]
        traded = [0.0] * N
        for j in range(N):
            d = target[j] - pos[j]
            redo = max(abs(cut[j]) + abs(target[j] - (pos[j] - cut[j])) - abs(d), 0.0)      # a share stopped inside the bar and bought back at the close: both legs
            redo = redo if redo > 1e-9 else 0.0
            if abs(d) > 1e-9:
                owed_fee += fee[j] * abs(d); owed_slip += slip[j] * abs(d); pos[j] = target[j]; traded[j] = abs(d)
            elif target[j] == 0.0 and abs(pos[j]) <= 1e-9:
                pos[j] = 0.0
            if redo:
                owed_fee += fee[j] * redo; owed_slip += slip[j] * redo; traded[j] += redo
            owed_slip += extra[j]
        if impact is not None and any(traded):
            owed_slip += float(np.sum(impact(t, np.array(traded))))
    return out, {"stops": n_stop, "liquidated": liquidated, "kills": kills, "first": first}
