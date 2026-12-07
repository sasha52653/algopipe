"""Audit 1: the engine against an independent loop simulator on real development data, and the metrics recomputed.

The reference below shares no code with bt.engine: positions are built lot by lot from the decisions, returns are
close-to-close from the raw panel, costs are |change in position| x (fee + slippage), funding is -position x rate."""
import sys, json, time, copy
import numpy as np, pandas as pd
sys.path.insert(0, "/home/sasha/algopipe/src")
from bt.data.store import Store
from bt.data import panel as P
from bt import api, execution as EX, strategy as ST
from bt.features import Context
from pilot.loop import load_config

cfg = load_config("/home/sasha/algopipe/pilots/council_wf_1.json")
store = Store(cfg["store"]); ex = cfg["execution"]
out = {}


def ref_positions(Wt, hold, delay, first, end):
    T, N = Wt.shape; pos = np.zeros((T, N))           # pos[u]: held over (u-1, u]
    for t in range(first, end):
        if not Wt[t].any():
            continue
        for k in range(hold):
            u = t + delay + k + 1
            if u < T:
                pos[u] += Wt[t] / hold
    return pos


def ref_sim(Wt, hold, delay, close, fund, fee, slip, start, end):
    first = max(0, start - hold - delay - 1)
    pos = ref_positions(Wt, hold, delay, first, end)
    T, N = Wt.shape
    rows = []
    for u in range(start, end):
        r = np.zeros(N)
        ok = np.isfinite(close[u]) & np.isfinite(close[u - 1])
        r[ok] = close[u, ok] / close[u - 1, ok] - 1
        g = float((pos[u] * r).sum())
        tr = np.abs(pos[u] - pos[u - 1])
        c = float((tr * (fee + slip)).sum())
        f = float(-(pos[u] * np.nan_to_num(fund[u])).sum()) if fund is not None else 0.0
        rows.append((g, -c, f))
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2]


def ref_top_bottom(x, nl, ns, gross, min_names):
    T, N = x.shape; W = np.zeros((T, N))
    for t in range(T):
        ok = np.flatnonzero(np.isfinite(x[t]))
        if len(ok) < max(min_names, nl + ns):
            continue
        o = ok[np.argsort(x[t, ok], kind="mergesort")]
        W[t, o[len(o) - nl:]] = gross / 2 / nl
        W[t, o[:ns]] = -gross / 2 / ns
    return W


def daily_t(net, times):
    d = pd.Series(net).groupby((times - 1) // (86400 * 10**9)).sum()
    return float(d.mean() / d.std(ddof=1) * np.sqrt(len(d)))


def check(name, dk, strat, frm, to):
    t0 = time.time()
    ds = dict(cfg["data"][dk]); pn = P.build(store, ds)
    s = ST.load(copy.deepcopy(strat))
    o = api.backtest(s, ds, ex, store, frm, to, panel=pn)
    led = o["ledger"].bars; mb = led[led["phase"] == "measure"]
    mv = pn.main_view(); cx = o["cx"]
    start = int(np.searchsorted(pn.times, pd.Timestamp(frm, tz="UTC").value)); end = int(np.searchsorted(pn.times, pd.Timestamp(to, tz="UTC").value))
    hold = int(s["portfolio"].get("hold_bars", 1)); delay = EX.delay_bars(ex)
    fee, slip = EX.cost_rates(ex, pn.instruments)
    fund = pn.fields.get("funding")
    Wt = ST.decisions(s, cx, store, pn)
    res = {"bars": len(mb)}
    if s["portfolio"]["type"] == "top_bottom":                         # decisions rebuilt independently from the signal
        x = ST.build.signal_of(s, cx, store)
        pf = s["portfolio"]
        W2 = ref_top_bottom(x, pf["n_long"], pf["n_short"], pf.get("gross", 1.0), pf.get("min_names", 15))
        W2 = ST.build.PF.apply_risk(W2, s.get("risk"))
        if mv is not pn:                                                 # partner columns of a join: never traded by this book
            full = np.zeros(pn.shape); full[:, mv.meta["full_index"]] = W2; W2 = full
        res["decisions_max_diff"] = float(np.abs(W2 - Wt).max())
        Wt = W2
    g, c, f = ref_sim(Wt, hold, delay, pn["close"], fund, fee, slip, start, end)
    res["gross_max_diff"] = float(np.abs(g - mb["gross"].to_numpy()).max())
    res["cost_max_diff"] = float(np.abs(c - (mb["fees"] + mb["slippage"]).to_numpy()).max())
    res["funding_max_diff"] = float(np.abs(f - mb["funding"].to_numpy()).max())
    net = g + c + f
    yrs = len(net) / (365 * 86400e9 / (pn.times[1] - pn.times[0]))
    res["net_ref"] = round(float(net.sum() / yrs * 100), 4); res["net_engine"] = round(float(o["metrics"]["net"]), 4)
    res["t_ref"] = round(daily_t(net, mb["time"].to_numpy()), 4); res["t_engine"] = round(float(o["metrics"]["tstat"]), 4)
    res["sharpe_ref"] = round(float(net.mean() / net.std() * np.sqrt(len(net) / yrs)), 4); res["sharpe_engine"] = round(float(o["metrics"]["sharpe"]), 4)
    res["cost_pct_yr"] = round(float(-c.sum() / yrs * 100), 2); res["funding_pct_yr"] = round(float(f.sum() / yrs * 100), 2)
    res["turnover_per_day"] = round(float(o["metrics"]["turn_day"]), 3)
    # the event engine (taker fills, no path rules) must give the same ledger
    e = api.backtest(s, ds, ex, store, frm, to, panel=pn, engine="event")["ledger"].bars
    e = e[e["phase"] == "measure"]
    res["event_vs_vector_max_diff"] = float(np.abs(e["net"].to_numpy() - mb["net"].to_numpy()).max())
    res["seconds"] = round(time.time() - t0, 1)
    out[name] = res
    print(name, json.dumps(res), flush=True)
    del pn, o


UNI = {"venue": "binance", "kind": "perp", "min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 30}
TB = lambda expr, bar, venue, hold, nl=10: {"schema": "strategy/1", "name": "audit", "bar": bar, "universe": dict(UNI, venue=venue),
                                             "signal": {"type": "expression", "expr": expr},
                                             "portfolio": {"type": "top_bottom", "n_long": nl, "n_short": nl, "gross": 1.0, "hold_bars": hold, "min_names": 30}}
if "--skip1" not in sys.argv:
    check("binance_4h_reversal", "bn_dev", TB("-res(bars=6)", "4h", "binance", 3), "2023-01-01 00:00", "2024-07-01 00:00")
check("hl_4h_momentum_funding", "hl_dev", TB("rank(mom(bars=84)) + rank(funding_ann(bars=42))", "4h", "hyperliquid", 6), "2024-01-01 00:00", "2025-07-01 00:00")
check("binance_1d_lowvol", "bn1d_dev", TB("-logsig()", "1d", "binance", 5, 15), "2022-01-01 00:00", "2026-01-01 00:00")
bk = {"schema": "strategy/1", "name": "audit basket", "bar": "4h", "universe": dict(UNI, venue="hyperliquid"), "signal": {"type": "none"},
      "portfolio": {"type": "basket", "side": "short", "gross": 0.5, "hold_bars": 6, "when": "listing_age_days() < 30", "hedge": {}}}
check("hl_4h_new_listing_short_hedged", "hl_dev", bk, "2024-01-01 00:00", "2025-07-01 00:00")
json.dump(out, open("/home/sasha/algopipe-research/audit_a1.json", "w"), indent=1)
