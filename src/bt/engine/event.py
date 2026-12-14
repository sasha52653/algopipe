"""Event engine: a bar-by-bar loop over lots, for rules that depend on the path of positions.

Lots are the targets. Every sub-book decided at a bar close opens one lot per instrument with weight Wt / hold_bars,
an entry price, the instrument's volatility at entry and an expiry. Positions are what execution actually holds: with
taker fills they equal the targets after each close; with maker fills they lag.

Order of operations at each bar close T (the design's timing rules):
  1. P&L for (T - bar, T]: positions held over the bar x return; maker orders posted at the previous close that the
     bar traded through, which earn the move from their limit price to the close; costs of the previous close's trades
  2. funding settled in (T - bar, T] on the positions after that bar's maker fills (positive rate: longs pay)
  3. intrabar stops on every lot held over the bar and opened before T (also those expiring at T): the bar's low
     (longs) or high (shorts) against entry; exit at the stop level, or the open if the bar gapped through it. The
     stopped lot's share of the held position is re-priced from the close to the exit. Then the equity peak.
  4. margin: equity (1 + cumulative net) at or below maintenance x gross -> everything closed at this close with the
     liquidation cost, and the run stays flat
  5. lots that reach their expiry close; then stops on the close for the remaining lots opened before T. A stop's
     threshold: adverse move from entry >= k x sigma_at_entry x sqrt(horizon) (or a fixed fraction). A stopped
     (instrument, side) can be banned from new sub-books for cooloff_bars (from the next bar on).
     The same machinery runs two more exit rules, with the same threshold forms and checks:
       take_profit    a favourable move from entry of the threshold closes the lot; intrabar: the bar's high (longs) or
                      low (shorts), exit at the target, or at the open if the bar opened beyond it
       trailing_stop  an adverse move of the threshold from the best price since entry (highs for longs, lows for shorts,
                      up to the previous bar: the level is known before the bar starts); exit as a stop
     Inside one bar the order of the high and the low is not known: when a lot's loss exit and its target are both
     reached in the same bar, the loss exit is taken (and of two loss exits, the one reached first from the entry side)
  6. kill switch: drawdown from the equity peak at or beyond drawdown_pct -> flat; with resume_after_bars N the
     strategy decides again N bars later (flat for N bars), the peak reset to the equity then; with 0, never
  7. the strategy's sub-book for T (bans respected; vol target scale), opened now or after delay_bars
  8. execution moves positions toward the lots' total: taker at the close (cost booked in the next row, as in the
     vectorized engine), or maker limit orders for the next bar with an optional taker fallback. Stops, liquidations
     and the kill switch always trade as taker.

With taker fills and no path-dependent rules it gives the vectorized engine's ledger (tests: 1e-12 per bar).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np, pandas as pd
from .vector import Ledger, overlap

EXIT_RULES = ("stop", "take_profit", "trailing_stop")     # rules that close a lot before its holding period ends
PATH_RULES = {*EXIT_RULES, "vol_target", "kill_switch"}
TINY = 1e-9                                   # differences below this are not traded (floating noise of the lot sums)


@dataclass(frozen=True)
class Lot:
    instrument: str; weight: float; opened: int; entry_price: float; expires: int | None; tag: str


@dataclass
class BookState:
    """State owned by the engine (and saved by the paper module): open lots, bans, positions, equity."""
    lots: tuple = ()
    banned: dict = field(default_factory=dict)            # (instrument, side) -> last banned bar time (ns)
    positions: dict = field(default_factory=dict)         # instrument -> weight actually held
    equity: float = 1.0

    def weights(self) -> dict:
        out = {}
        for l in self.lots:
            out[l.instrument] = out.get(l.instrument, 0.0) + l.weight
        return out

    def to_dict(self) -> dict:
        return {"lots": [asdict(l) for l in self.lots], "banned": [[k[0], k[1], v] for k, v in sorted(self.banned.items())],
                "positions": dict(sorted(self.positions.items())), "equity": self.equity}


@dataclass
class Rules:
    stops: list = field(default_factory=list)
    vol_target: dict | None = None
    kill_switch: dict | None = None
    caps: list = field(default_factory=list)          # max_weight / max_gross, re-applied after the vol target scales a sub-book


def parse_rules(risk: list | None, hold_bars: int) -> Rules:
    """The path-dependent risk rules of a strategy spec (fractions: pct 0.1 = 10%, drawdown_pct 0.2, annual_vol 0.2)."""
    r = Rules()

    def whole(x, key, default, lo):
        v = x.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or v < lo:
            raise ValueError(f"{x['rule']} {key} must be a whole number >= {lo}, got {v!r}")
        return int(v)
    for x in risk or []:
        if x["rule"] in EXIT_RULES:
            nm = x["rule"]
            if ("sigma" in x) == ("pct" in x):
                raise ValueError(f"a {nm} rule needs exactly one of sigma or pct")
            if "pct" in x and not 0 < x["pct"] <= (1 if nm != "take_profit" else 10):
                raise ValueError(f"{nm} pct is a fraction of the {'best price since entry' if nm == 'trailing_stop' else 'entry price'} (0.1 = 10%), got {x['pct']}")
            if "sigma" in x and not x["sigma"] > 0:
                raise ValueError(f"{nm} sigma must be positive")
            if x.get("check", "close") not in ("close", "intrabar"):
                raise ValueError(f"{nm} check must be close or intrabar, got {x.get('check')!r}")
            r.stops.append({"kind": nm, "side": x.get("side", "both"), "sigma": x.get("sigma"), "pct": x.get("pct"), "horizon": whole(x, "horizon_bars", hold_bars, 1),
                            "cooloff": whole(x, "cooloff_bars", 0, 0), "check": x.get("check", "close")})
        elif x["rule"] == "vol_target":
            if not 0 < x["annual_vol"] <= 5:
                raise ValueError(f"vol_target annual_vol is a fraction per year (0.2 = 20%), got {x['annual_vol']}")
            if not float(x.get("lookback_days", 60)) > 0 or not float(x.get("max_scale", 2.0)) > 0:
                raise ValueError("vol_target lookback_days and max_scale must be positive")
            r.vol_target = {"annual_vol": float(x["annual_vol"]), "lookback_days": float(x.get("lookback_days", 60)), "max_scale": float(x.get("max_scale", 2.0))}
        elif x["rule"] in ("max_weight", "max_gross"):
            r.caps.append(dict(x))
        elif x["rule"] == "kill_switch":
            if not 0 < x["drawdown_pct"] <= 1:
                raise ValueError(f"kill_switch drawdown_pct is a fraction of starting capital (0.2 = 20%), got {x['drawdown_pct']}")
            r.kill_switch = {"drawdown": float(x["drawdown_pct"]), "resume": whole(x, "resume_after_bars", 0, 0)}
    return r


def vol_scale(Wt: np.ndarray, hold: int, ret: np.ndarray, funding: np.ndarray | None, vt: dict, bpd: int) -> np.ndarray:
    """Scale of the sub-book decided at each bar: target volatility / realized volatility of the unscaled book (no
    stops, no costs) over lookback_days up to that bar, capped at max_scale; 1 until half the lookback is available.
    It depends only on the decisions and prices, so the measured results do not depend on where the run starts."""
    W = overlap(Wt, hold); T = len(W)
    pnl = np.zeros(T); pnl[1:] = (W[:-1] * np.nan_to_num(ret[1:])).sum(1)
    if funding is not None:
        pnl[1:] -= (W[:-1] * np.nan_to_num(funding[1:])).sum(1)
    held = np.zeros(T, bool); held[1:] = np.abs(W[:-1]).sum(1) > 0
    lb = max(int(round(vt["lookback_days"] * bpd)), 4)
    sd = pd.Series(np.where(held, pnl, np.nan)).rolling(lb, min_periods=max(lb // 2, 2)).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = np.where(np.isfinite(sd) & (sd > 0), vt["annual_vol"] / (sd * np.sqrt(365 * bpd)), 1.0)
    return np.clip(sc, 0.0, vt["max_scale"])


def _no_fallback(t, d, want, age, bars):
    return np.zeros(len(want), bool)


def simulate_event(Wt: np.ndarray, hold: int, times: np.ndarray, instruments, close: np.ndarray, high: np.ndarray, low: np.ndarray,
                   ret: np.ndarray, funding: np.ndarray | None, sigma: np.ndarray, fee: np.ndarray, slip: np.ndarray, start: int, end: int,
                   delay: int = 0, rules: Rules | None = None, rebook=None, execution: dict | None = None, maker_fee: np.ndarray | None = None,
                   impact=None, margin: dict | None = None, open_: np.ndarray | None = None, lots_from: int | None = None,
                   trade_from: int | None = None, bpd: int = 6, fallback=None, close_missing: bool = True, rebalance: bool = False) -> tuple[Ledger, dict]:
    """Wt: sub-book weights decided at each bar (n_times, n_instruments). start: first measured bar; end: one past the
    last. Lots are opened from start - hold - delay - 1 (lots_from) and trading starts there too (trade_from), the
    vectorized engine's convention; the research maker simulation started its lots H-1 bars before trading.
    rebook(t, banned) -> the sub-book row for bar t without the banned (instrument index, side) pairs.
    impact(t, abs_qty) -> slippage (fraction of capital) of taker trades at close t, added to the flat slippage.
    fallback(t, d, want, age, bars) -> instruments whose maker order (size d) turns into a taker trade at close t;
    age counts the bars it has gone unfilled. It may read bars (close, high, low, sigma) only up to row t, which the
    poison test checks. Default: age >= fallback_after_bars.
    close_missing: a maker order on an instrument with no price at t (its history has ended: gaps inside a history
    are filled by the panel) is traded as taker at the last price, so a delisted position cannot stay in the book for
    ever. The research maker simulation left such positions in place (False reproduces it).
    Returns (ledger, extras)."""
    rules = rules or Rules(); T, N = Wt.shape
    d0 = max(0, start - hold - delay - 1) if lots_from is None else max(0, lots_from)
    tr0 = d0 if trade_from is None else max(d0, trade_from)
    ex = execution or {"type": "taker_flat"}; maker = ex["type"] == "maker"
    c_off = float(ex.get("offset_sigma", 0.25)); eps = float(ex.get("through_bps", 5.0)) * 1e-4
    if fallback is None:
        fb = ex.get("fallback_after_bars")
        fallback = (lambda t, d, want, age, bars: want & (age >= fb)) if fb is not None else _no_fallback
    mfee = np.zeros(N) if maker_fee is None else maker_fee
    bars_view = {"close": close, "high": high, "low": low, "sigma": sigma}
    r = np.nan_to_num(ret)
    F = np.nan_to_num(funding) if funding is not None else None
    known = np.isfinite(funding) if funding is not None else None
    scale = vol_scale(Wt, hold, ret, funding, rules.vol_target, bpd) if rules.vol_target else None
    side_of = {"long": (1.0,), "short": (-1.0,), "both": (1.0, -1.0)}
    liq_bps = float((margin or {}).get("liquidation_cost_bps", 50.0)) * 1e-4
    maint = float((margin or {}).get("maintenance", 0.05)); lev = (margin or {}).get("leverage")

    # open lots as parallel arrays
    Li = np.zeros(0, np.int64); Lw = np.zeros(0); Lo = np.zeros(0, np.int64); Lp = np.zeros(0); Le = np.zeros(0, np.int64)
    Ls = np.zeros(0); Lg = np.zeros(0)
    Lb = np.zeros(0)                                                    # each lot's best price since entry (a trailing stop's reference)

    def take(m):
        nonlocal Lb
        Lb = Lb[m]
        return Li[m], Lw[m], Lo[m], Lp[m], Le[m], Ls[m], Lg[m]

    q = np.zeros(N); age = np.zeros(N); posted = None
    pend_fee = np.zeros(N); pend_slip = np.zeros(N); pend_turn = 0.0
    bans: dict = {}; queue: dict = {}
    G, FE, SL, FU, GX, NX, TU, CV = (np.zeros(T) for _ in range(8))
    Q = np.zeros((T, N)); DT = np.zeros((T, N)); DM = np.zeros((T, N)); PXM = np.zeros((T, N)); CF = np.zeros((T, N)); CS = np.zeros((T, N))
    g_i = np.zeros(N); c_i = np.zeros(N); f_i = np.zeros(N)
    events = []; orders = []; decided = []
    eq = 0.0; peak = 0.0; flat_from = None; killed_until = -1; n_capped = 0
    st = {"req": 0.0, "maker": 0.0, "taker": 0.0, "stops": 0, "stops_measured": 0, "kills": 0}

    trailing = any(sr["kind"] == "trailing_stop" for sr in rules.stops)
    for t in range(d0, end):
        # 1-2. the bar (t-1, t] ---------------------------------------------------------------------------------------
        Q[t] = q
        g = q * r[t]
        fee_t = pend_fee; slip_t = pend_slip; turn_t = pend_turn
        if rebalance:                                                   # a weight is a fixed notional: the bar's move is traded back (as taker), as in the vector engine
            back = np.abs(g); fee_t = fee_t + fee * back; slip_t = slip_t + slip * back; turn_t = turn_t + back.sum()
        if posted is not None:
            pb, ps, dpost, post, ok0 = posted
            ok = ok0 & np.isfinite(low[t]) & np.isfinite(high[t]) & np.isfinite(close[t])
            buy = post & ok & (dpost > 0) & (low[t] <= pb * (1 - eps))
            sell = post & ok & (dpost < 0) & (high[t] >= ps * (1 + eps))
            fill = buy | sell; px = np.where(buy, pb, ps)
            dm = np.where(fill, dpost, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                g = g + np.where(fill, dm * (close[t] / np.where(fill, px, 1.0) - 1), 0.0)
            fm = mfee * np.abs(dm); fee_t = fee_t + fm
            age = np.where(post & ~fill, age + 1, 0.0)
            q = q + dm; turn_t += np.abs(dm).sum()
            DM[t] = dm; PXM[t] = np.where(fill, px, 0.0)
            if t >= start:
                st["maker"] += np.abs(dm).sum()
            posted = None
        fu = -q * F[t] if F is not None else np.zeros(N)
        G[t] = g.sum(); FE[t] = -fee_t.sum(); SL[t] = -slip_t.sum(); FU[t] = fu.sum(); TU[t] = turn_t
        gq = np.abs(Q[t]).sum(); GX[t] = gq; NX[t] = Q[t].sum()
        if known is not None:
            gf = np.abs(q).sum()
            CV[t] = (np.abs(q) * known[t]).sum() / gf if gf > 0 else np.nan
        if t >= start:
            g_i += g; c_i += fee_t + slip_t; f_i += fu
        pend_fee = np.zeros(N); pend_slip = np.zeros(N); pend_turn = 0.0
        eq += G[t] + FE[t] + SL[t] + FU[t]
        force = False; urgent = np.zeros(N, bool); extra = np.zeros(N)

        def stops(check, Li, Lw, Lo, Lp, Le, Ls, Lg):
            """Stop rules of one kind (intrabar: during the bar, before the close; close: at the close) on the lots
            opened before t. An intrabar exit re-prices the stopped lot's share of the held position (the position
            can differ from the lots' total: maker orders not yet filled, a leverage cap) from the close to the exit."""
            nonlocal eq, Lb
            rs = [sr for sr in rules.stops if sr["check"] == check]
            if not rs or not len(Li):
                return Li, Lw, Lo, Lp, Le, Ls, Lg
            alive = np.ones(len(Li), bool)
            lotsum = np.bincount(Li, weights=Lw, minlength=N)
            probe = close[t, Li] if check == "close" else np.where(Ls > 0, low[t, Li], high[t, Li])
            gain = close[t, Li] if check == "close" else np.where(Ls > 0, high[t, Li], low[t, Li])
            cands = []; first = []
            for sr in rs:
                m = (Lo < t) & np.isin(Ls, side_of[sr["side"]]) & np.isfinite(Lp)
                lim = sr["sigma"] * Lg * np.sqrt(sr["horizon"]) if sr["sigma"] is not None else np.full(len(Li), sr["pct"])
                with np.errstate(invalid="ignore", divide="ignore"):
                    if sr["kind"] == "take_profit":
                        hit = (gain / Lp - 1) * Ls >= lim; reach = 1e9 + lim                     # after any loss exit reached in the same bar
                    elif sr["kind"] == "trailing_stop":
                        hit = (probe / Lb - 1) * -Ls >= lim; reach = (Lb * (1 - Ls * lim) / Lp - 1) * -Ls   # the level's distance from entry, on the loss side
                    else:
                        hit = (probe / Lp - 1) * -Ls >= lim; reach = lim
                    cands.append((sr, lim, m & hit)); first.append(reach)
            if check == "intrabar" and len(cands) > 1:              # during the bar the tightest stop a lot crosses is reached first
                best = np.argmin(np.stack([np.where(h, f, np.inf) for (_, _, h), f in zip(cands, first)]), axis=0)
                cands = [(sr, l, h & (best == j)) for j, (sr, l, h) in enumerate(cands)]
            for sr, lim, hit in cands:
                hit = hit & alive
                if not hit.any():
                    continue
                for k in np.flatnonzero(hit):
                    i = int(Li[k]); exit_px = close[t, i]; held_k = np.nan
                    if check == "intrabar":                             # exit at the stop level, or the open if it gapped through
                        o = open_[t, i] if open_ is not None and np.isfinite(open_[t, i]) else close[t - 1, i]
                        if sr["kind"] == "take_profit":                 # a resting order at the target: filled there, or at the open beyond it
                            lvl = Lp[k] * (1 + Ls[k] * lim[k])
                            exit_px = (max(lvl, o) if Ls[k] > 0 else min(lvl, o)) if np.isfinite(o) else lvl
                        else:
                            lvl = (Lb[k] if sr["kind"] == "trailing_stop" else Lp[k]) * (1 - Ls[k] * lim[k])
                            exit_px = (min(lvl, o) if Ls[k] > 0 else max(lvl, o)) if np.isfinite(o) else lvl
                        prev = close[t - 1, i]
                        share = Lw[k] * q[i] / lotsum[i] if abs(lotsum[i]) > TINY else 0.0
                        # with offsetting lots and maker orders not yet filled the ratio can blow up or flip sign: a lot's share of
                        # the held position is never larger than the lot, nor of the other sign (then at most the position, if it is on
                        # the lot's side)
                        if np.sign(share) == np.sign(Lw[k]):
                            share = float(np.sign(Lw[k]) * min(abs(share), abs(Lw[k])))
                        else:
                            share = float(np.sign(Lw[k]) * min(abs(Lw[k]), abs(q[i]))) if np.sign(q[i]) == np.sign(Lw[k]) else 0.0
                        cut[i] += share
                        held_k = share
                        if share and np.isfinite(prev) and prev > 0 and np.isfinite(close[t, i]):
                            adj = share * (exit_px - close[t, i]) / prev
                            G[t] += adj; eq += adj
                            if t >= start:
                                g_i[i] += adj
                    if sr["cooloff"]:
                        bans.setdefault((i, Ls[k]), []).append((t, t + sr["cooloff"]))
                    urgent[i] = True
                    events.append((times[t], i, Lw[k], sr["kind"], Lp[k], exit_px, held_k))
                    st["stops"] += 1; st["stops_measured"] += int(t >= start)
                alive &= ~hit
            Lb = Lb[alive]
            return Li[alive], Lw[alive], Lo[alive], Lp[alive], Le[alive], Ls[alive], Lg[alive]

        # 3. intrabar stops: they happen during the bar, so before the close's margin check, on every lot held over
        #    the bar (including those whose holding period ends at this close)
        cut = np.zeros(N)                                               # shares of the position exited by intrabar stops this bar
        Li, Lw, Lo, Lp, Le, Ls, Lg = stops("intrabar", Li, Lw, Lo, Lp, Le, Ls, Lg)
        if trailing and len(Li):                                        # the bar is over: its high or low may be a lot's new best price
            Lb = np.where(Lo < t, np.where(Ls > 0, np.fmax(Lb, high[t, Li]), np.fmin(Lb, low[t, Li])), Lb)
        if t >= tr0:
            peak = max(peak, eq)
        # 4. margin -------------------------------------------------------------------------------------------------
        if margin is not None and flat_from is None and t >= tr0:
            left = q - cut                                              # what is still held at the close after intrabar stops
            gnow = np.abs(left).sum()
            if (gnow > 0 and 1.0 + eq <= maint * gnow) or (gnow == 0 and 1.0 + eq <= 0):   # bankrupt while flat: halted too
                flat_from = t; force = True; extra = liq_bps * np.abs(left)
                Li, Lw, Lo, Lp, Le, Ls, Lg = take(np.zeros(len(Li), bool))
                events.append((times[t], -1, 0.0, "liquidation", np.nan, np.nan, np.nan))
        # 5. expiry, then stops on the close ------------------------------------------------------------------------------
        if len(Li):
            Li, Lw, Lo, Lp, Le, Ls, Lg = take(Le > t)
        Li, Lw, Lo, Lp, Le, Ls, Lg = stops("close", Li, Lw, Lo, Lp, Le, Ls, Lg)
        # 6. kill switch ------------------------------------------------------------------------------------------------
        if rules.kill_switch and flat_from is None and t >= tr0:
            if killed_until == t:                                       # resuming now: the drawdown counts from here
                peak = eq
            if killed_until <= t and peak - eq >= rules.kill_switch["drawdown"]:
                killed_until = t + rules.kill_switch["resume"] if rules.kill_switch["resume"] else end
                force = True; st["kills"] += 1
                Li, Lw, Lo, Lp, Le, Ls, Lg = take(np.zeros(len(Li), bool)); queue.clear()
                events.append((times[t], -1, 0.0, "kill_switch", np.nan, np.nan, np.nan))
        # 7. the sub-book decided at t -----------------------------------------------------------------------------------
        active = flat_from is None and killed_until <= t            # flat for resume_after_bars bars after a kill
        if active:
            row = Wt[t]
            if bans:
                live = set()
                for key in list(bans):
                    bans[key] = [(f, u) for f, u in bans[key] if u >= t]
                    if not bans[key]:
                        del bans[key]
                    elif any(f < t <= u for f, u in bans[key]):
                        live.add(key)
                if live:
                    if rebook is not None:
                        row = rebook(t, live)
                    else:
                        row = row.copy()
                        for i, s in live:
                            if np.sign(row[i]) == s:
                                row[i] = 0.0
            if scale is not None:
                row = row * scale[t]
                for c in rules.caps:                                   # a scale above 1 may not lift a sub-book past its caps
                    if c["rule"] == "max_weight":
                        row = np.clip(row, -c["per_instrument"], c["per_instrument"])
                    else:
                        g = float(np.abs(row).sum())
                        row = row * (c["gross"] / g) if g > c["gross"] else row
            if np.any(row):
                queue[t + delay] = queue[t + delay] + row if t + delay in queue else row
                for i in np.flatnonzero(row):
                    decided.append((times[t], i, row[i]))
        if t in queue:
            row = queue.pop(t)
            if active:
                nz = np.flatnonzero(row)
                Li = np.concatenate([Li, nz]); Lw = np.concatenate([Lw, row[nz] / hold]); Lo = np.concatenate([Lo, np.full(len(nz), t)])
                Lp = np.concatenate([Lp, close[t, nz]]); Le = np.concatenate([Le, np.full(len(nz), t + hold)])
                Ls = np.concatenate([Ls, np.sign(row[nz])]); Lg = np.concatenate([Lg, sigma[t, nz]]); Lb = np.concatenate([Lb, close[t, nz]])
        # 8. execution -------------------------------------------------------------------------------------------------
        if t < tr0:
            continue
        target = np.bincount(Li, weights=Lw, minlength=N) if len(Li) else np.zeros(N)
        target[np.abs(target) <= TINY] = 0.0                            # lots that cancel exactly, up to rounding
        if lev is not None:
            cap = float(lev) * max(1.0 + eq, 0.0); gt = np.abs(target).sum()
            if gt > cap:
                target = target * (cap / gt); n_capped += 1
        d = target - q; want = np.abs(d) > TINY
        if maker and not force:
            go = (fallback(t, d, want, age, bars_view) & np.isfinite(close[t])) | (urgent & want)
            if close_missing:
                go = go | (want & ~np.isfinite(close[t]))
            dt = np.where(go, d, 0.0); post = want & ~go
            ok0 = np.isfinite(close[t]) & np.isfinite(sigma[t])
            posted = (close[t] * (1 - c_off * sigma[t]), close[t] * (1 + c_off * sigma[t]), np.where(post, d, 0.0), post, ok0)
            for i in np.flatnonzero(post):                              # recorded at the close they are posted (the poison test compares them)
                orders.append((times[t], i, d[i], posted[0][i] if d[i] > 0 else posted[1][i]))
            if t + 1 >= start:
                st["req"] += np.abs(d[want]).sum()
        else:
            dt = np.where(want, d, 0.0)
            if maker:
                age = np.zeros(N)
        # a share stopped out inside the bar was really sold there; when the close's target buys it back (a new lot of the
        # same coin), the trade to the target alone hides both legs: charge what the two trades exceed it by
        redo = np.maximum(np.abs(cut) + np.abs(target - (q - cut)) - np.abs(d), 0.0); redo[redo <= TINY] = 0.0
        if np.any(dt) or extra.any() or redo.any():
            a = np.abs(dt) + redo
            cf = fee * a; cs = slip * a + extra
            if impact is not None:
                cs = cs + impact(t, a)
            pend_fee = cf; pend_slip = cs; pend_turn = a.sum()
            DT[t] = dt; CF[t] = cf; CS[t] = cs
            if t + 1 >= start:
                st["taker"] += a.sum()
            q = np.where(dt != 0, target, q)                         # exactly the target, not target + rounding noise
        q = np.where((target == 0) & (np.abs(q) <= TINY), 0.0, q)

    ins = np.array(instruments, dtype=object); sl = slice(d0, end)
    bars = pd.DataFrame({"time": times[sl], "phase": np.where(np.arange(d0, end) >= start, "measure", "build"),
                         "gross": G[sl], "fees": FE[sl], "slippage": SL[sl], "funding": FU[sl]})
    bars["net"] = bars["gross"] + bars["fees"] + bars["slippage"] + bars["funding"]
    bars["gross_exposure"] = GX[sl]; bars["net_exposure"] = NX[sl]; bars["turnover"] = TU[sl]
    bars["funding_cov"] = CV[sl] if known is not None else np.where(GX[sl] > 0, 0.0, np.nan)      # no funding applied is no funding covered
    ti, ii = np.nonzero(Q[sl] != 0); ti = ti + d0
    positions = pd.DataFrame({"time": times[ti], "instrument": ins[ii], "weight": Q[ti, ii], "price": close[ti, ii]})
    parts = []
    for M, kind in ((DT, "taker"), (DM, "maker")):
        ti, ii = np.nonzero(M[sl] != 0); ti = ti + d0
        tk = kind == "taker"
        parts.append(pd.DataFrame({"time": times[ti], "instrument": ins[ii], "qty": M[ti, ii], "price": close[ti, ii] if tk else PXM[ti, ii],
                                   "fee": CF[ti, ii] if tk else mfee[ii] * np.abs(M[ti, ii]), "slippage": CS[ti, ii] if tk else 0.0, "kind": kind}))
    fills = pd.concat(parts, ignore_index=True).sort_values(["time", "kind", "instrument"], kind="stable").reset_index(drop=True)
    fills = fills.astype({"instrument": "str", "kind": "str"}); positions = positions.astype({"instrument": "str"})   # same column types with or without rows
    bi = pd.DataFrame({"instrument": ins, "gross": g_i, "cost": -c_i, "funding": f_i}); bi["net"] = bi["gross"] + bi["cost"] + bi["funding"]
    bi = bi[(bi[["gross", "cost", "funding"]] != 0).any(axis=1)].reset_index(drop=True)
    ev = pd.DataFrame(events, columns=["time", "i", "weight", "kind", "entry_price", "price", "held"])     # held: the share of the position an intrabar stop re-priced
    ev.insert(1, "instrument", np.where(ev["i"].to_numpy() >= 0, ins[np.maximum(ev["i"].to_numpy(dtype=np.int64), 0)], "") if len(ev) else [])
    ev = ev.drop(columns="i")
    weeks = (end - start) / bpd / 7
    bar_ns = int(round(86400e9 / bpd))
    at = lambda k: int(times[k]) if k < T else int(times[T - 1]) + (int(k) - (T - 1)) * bar_ns      # bar times past the panel's end
    state = BookState(lots=tuple(Lot(str(ins[i]), float(w), int(times[o]), float(p), at(e), "long" if s > 0 else "short")
                                 for i, w, o, p, e, s in zip(Li, Lw, Lo, Lp, Le, Ls)),
                      banned={(str(ins[k[0]]), "long" if k[1] > 0 else "short"): at(max(u for _, u in v)) for k, v in bans.items()},
                      positions={str(ins[i]): float(q[i]) for i in np.flatnonzero(q)}, equity=1.0 + eq)
    extras = {"engine": "event", "stops": st["stops_measured"], "stops_per_week": round(st["stops_measured"] / weeks, 2) if weeks > 0 else None,
              "liquidated_at": int(times[flat_from]) if flat_from is not None else None, "kill_switch_trips": st["kills"],
              "leverage_capped_bars": n_capped,
              "maker_fill_share": round(float(st["maker"] / st["req"]), 4) if maker and st["req"] > 0 else None,
              "taker_share": round(float(st["taker"] / max(st["maker"] + st["taker"], 1e-12)), 4) if maker else None,
              "events": ev, "state": state}
    od = pd.DataFrame(orders, columns=["time", "i", "qty", "limit"]); dc = pd.DataFrame(decided, columns=["time", "i", "weight"])
    for x in (od, dc):
        x.insert(1, "instrument", ins[x["i"].to_numpy(dtype=np.int64)].astype(str) if len(x) else np.array([], dtype=str))
    od = od.drop(columns="i").astype({"time": "int64", "instrument": "str", "qty": "float64", "limit": "float64"})
    dc = dc.drop(columns="i").astype({"time": "int64", "instrument": "str", "weight": "float64"})
    return Ledger(bars, positions, fills, bi, orders=od, decisions=dc), extras
