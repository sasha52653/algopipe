"""Formula mining (protocol.json in this folder, frozen first): pairs of inputs on the last month, checked on the 17
months before, explained, and traded. Modes (OUT = ~/algopipe-research/mine):
  features CFG TF OUT    the inputs, labels and universe of one timeframe (4h or 1h) -> OUT/TF/*.npy
  search TF OUT          every formula's month IC -> OUT/TF/candidates.json (100 per horizon)
  validate OUT           the candidates on the history -> OUT/validate.json
  select OUT             addendum 1: up to 4 distinct holders per timeframe and horizon -> OUT/selected.json
  edge OUT               the picks' IC at every horizon of their bar size, and their break-even cost -> OUT/edge.json
  explain CFG OUT        Claude Opus 5.5 explains the selected formulas -> OUT/explain.json
  books CFG TF OUT       books on the selected formulas of one timeframe, walk-forward -> OUT/TF/books.json
  books2 TF OUT          protocol 3: walk-forward books with each coin's own cost, simulated here -> OUT/TF/books2.json
The protocol is protocol.json, or the file named by MINE_PROTOCOL (protocol2.json: 5 minutes to 3 days; protocol3.json:
every tradable Hyperliquid perp, each coin charged its own spread)."""
import copy, itertools, json, math, os, sys, time, warnings
from statistics import NormalDist
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
import base as BASE
import screen as S

warnings.simplefilter("ignore", RuntimeWarning)
P = json.load(open(os.environ.get("MINE_PROTOCOL") or os.path.join(HERE, "protocol.json")))
BAR_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
if P.get("expr_limits"):                                                        # protocol 6: limits after {name} expansion (run time only)
    import bt.strategy.expr as _EXL
    _EXL.MAX_NODES, _EXL.MAX_DEPTH = int(P["expr_limits"]["nodes"]), int(P["expr_limits"]["depth"])


def win(tf):
    """The protocol's windows for a bar size (one set for all, or one per bar size), as ns bounds."""
    w = P["windows"].get(tf, P["windows"])
    return {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in w.items()}


def hname(tf, h):
    m = BAR_MIN[tf] * h
    return f"{m}m" if m < 60 else f"{m // 60}h" if (m < 1440 or m % 1440) else f"{m // 1440}d"
OPS = ("sum", "diff", "prod", "a_bhi", "a_blo", "b_ahi", "b_alo")
BAR = 3.35 if "addendum_1" in P else 0.0        # addendum 1: the frozen text's number (its formula gives 3.14 for 600)
PER_CELL, MAX_CORR, STRIDE = 4, 0.5, {"4h": 3, "1h": 12, "5m": 36}
log = lambda *a: print(*a, flush=True)


def data_spec(tf):
    d = P["data"]; t = d[tf]
    if t.get("venue") == "binance":
        return {"schema": "data/1", "snapshot": d["snapshot"], "venue": "binance", "bar": tf, "tables": t["tables"], "from": t["from"], "to": t["to"],
                "factor": t["factor"], "funding_time_round": "none", "precision": "float32"}
    s = {"schema": "data/1", "snapshot": d["snapshot"], "venue": d["venue"], "bar": tf, "tables": t["tables"], "from": t.get("from", d["from"]), "to": t.get("to", d["to"]),
         "factor": "hl:perp:BTC", "funding_time_round": "none", "sources": ["hyperliquid_api", "hyperliquid_s3"], "precision": "float32"}
    if t["binance_join"]:
        s["flow_from"] = "bn"
        s["extra"] = [{"venue": "binance", "kind": "perp", "tables": ["bars", "funding"], "join": "asset", "as": "bn", "trade": True}]
    return s


def session(cfg_path, spec, key):
    from pilot.loop import load_config
    from bt.validation import Session
    from bt.data.store import Store
    c = load_config(cfg_path)
    return Session(Store(os.path.expanduser(c["store"])), {key: spec}, log)


def rank_pct(x, uni):
    ok = uni & np.isfinite(x)
    return (pd.DataFrame(np.where(ok, x, np.nan)).rank(axis=1, pct=True).to_numpy() - 0.5).astype(np.float32)


def combine(ra, rb, op):
    if op == "one":
        return ra
    both = np.isfinite(ra) & np.isfinite(rb)
    v = {"sum": lambda: ra + rb, "diff": lambda: ra - rb, "prod": lambda: ra * rb,
         "a_bhi": lambda: np.where(rb > 0, ra, 0.0), "a_blo": lambda: np.where(rb < 0, ra, 0.0),
         "b_ahi": lambda: np.where(ra > 0, rb, 0.0), "b_alo": lambda: np.where(ra < 0, rb, 0.0)}[op]()
    return np.where(both, v, np.nan).astype(np.float32)


def text(f):
    a, b, op = f["a"], f.get("b"), f["op"]
    return {"one": f"{a}", "sum": f"rank({a}) + rank({b})", "diff": f"rank({a}) - rank({b})", "prod": f"rank({a}) x rank({b})",
            "a_bhi": f"rank({a}) where {b} is in the top half", "a_blo": f"rank({a}) where {b} is in the bottom half",
            "b_ahi": f"rank({b}) where {a} is in the top half", "b_alo": f"rank({b}) where {a} is in the bottom half"}[op]


# ------------------------------------------------------------------------------------------------ inputs
def features(cfg_path, tf, out):
    from bt import labels as LB, train as TR
    t0 = time.time(); d = os.path.join(out, tf); os.makedirs(d, exist_ok=True)
    sess = session(cfg_path, data_spec(tf), "m"); cx = sess.context("m", {"universe": {k: v for k, v in P["universe"].items() if k != "note"}}); pn = cx.panel
    times = np.asarray(pn.times, np.int64); uni = np.asarray(cx.universe, bool)
    np.save(f"{d}/times.npy", times); np.save(f"{d}/uni.npy", uni); np.save(f"{d}/insts.npy", np.asarray([str(i) for i in pn.instruments]))
    for f, p in (("sigma", {}), ("lret", {}), ("beta_factor", {}), ("vol_bucket", {"n": 5}), ("dollar_volume", {})):
        cx.get(f, **p)
    for h in P["horizons"][tf]:
        np.save(f"{d}/y_{h}.npy", np.asarray(LB.compute(cx, {**P["label"], "bars": h}), np.float32))
    np.save(f"{d}/close.npy", np.asarray(pn["close"], np.float32)); np.save(f"{d}/vb.npy", np.asarray(cx.get("vol_bucket", n=5), np.float32))
    if "funding" in pn.fields:
        np.save(f"{d}/funding.npy", np.asarray(pn["funding"], np.float32))
    if "costs" in P:                                                          # protocol 3: each coin's own cost per side, bps
        C = P["costs"]; bpd = 1440 // BAR_MIN[tf]
        sp = np.asarray(TR.values(cx, "expr", {"expr": f"exp(spread(bars={bpd}))"}), float)
        cost = C["taker_fee_bps"] + np.maximum(C["min_slippage_bps"], 0.5 * sp)
        worst = np.nanmax(np.where(uni, cost, np.nan), axis=1, keepdims=True)
        cost = np.where(np.isfinite(cost), cost, np.where(np.isfinite(worst), worst, C["taker_fee_bps"] + C["min_slippage_bps"]))
        np.save(f"{d}/cost_bps.npy", cost.astype(np.float32))
        log(f"{tf} cost per side in the universe: median {np.nanmedian(cost[uni]):.1f} bps, 90th percentile {np.nanpercentile(cost[uni], 90):.1f}")
    keep = set(cx.cache); WT = win(tf); month = (times >= WT["month"][0]) & (times < WT["month"][1]); um = uni & month[:, None]; info = []
    B = json.load(open(os.path.join(out, P["inputs_file"])))[tf] if P.get("inputs_file") else BASE.TF[tf]()   # protocol 4: the models' formulas
    for b in B:
        try:
            x = np.asarray(TR.values(cx, "expr", {"expr": b["expr"]}), np.float32).copy(); x[~np.isfinite(x)] = np.nan
            np.save(f"{d}/x_{b['name']}.npy", x); cov = float(np.isfinite(x[um]).mean())
            info.append({**b, "month_coverage": round(cov, 3)}); log(f"{tf} {b['name']}: month coverage {cov:.3f}")
        except Exception as e:                                                # noqa: BLE001
            info.append({**b, "error": f"{type(e).__name__}: {str(e)[:200]}"}); log(f"{tf} {b['name']}: ERROR {e}")
        for k in [k for k in cx.cache if k not in keep]:
            del cx.cache[k]
    json.dump(info, open(f"{d}/inputs.json", "w"), indent=1); log(f"FEATURES DONE {tf} {time.time() - t0:.0f}s")


def load(tf, out, rows=None, min_cov=0.5):
    d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); uni = np.load(f"{d}/uni.npy")
    info = [b for b in json.load(open(f"{d}/inputs.json")) if "error" not in b and b["month_coverage"] >= min_cov]
    r = slice(None) if rows is None else rows
    X = {b["name"]: np.load(f"{d}/x_{b['name']}.npy", mmap_mode="r")[r] for b in info}
    Y = {h: np.load(f"{d}/y_{h}.npy", mmap_mode="r")[r] for h in P["horizons"][tf]}
    return times[r], uni[r], X, Y, info


# ------------------------------------------------------------------------------------------------ the month
def search(tf, out):
    t0 = time.time(); times = np.load(os.path.join(out, tf, "times.npy"))
    WT = win(tf); rows = np.flatnonzero((times >= WT["month"][0]) & (times < WT["month"][1]))
    tm, uni, X, Y, info = load(tf, out, rows); names = [b["name"] for b in info]
    if "test" in WT:                                                          # protocol 7: no May label reaches into the test month
        for h in list(Y):
            y = np.array(Y[h], float); y[(tm + h * BAR_MIN[tf] * 60_000_000_000) > WT["test"][0]] = np.nan; Y[h] = y
    R = {n: rank_pct(np.asarray(X[n], float), uni) for n in names}
    YR = {h: S.rk(np.asarray(Y[h], float), uni & np.isfinite(np.asarray(Y[h], float))) for h in Y}
    forms = [{"a": n, "op": "one"} for n in names] + [{"a": a, "b": b, "op": op} for a, b in itertools.combinations(names, 2) for op in OPS]
    log(f"{tf}: {len(names)} inputs, {len(forms)} formulas, {len(Y)} horizons, {len(tm)} bars")
    res = {h: [] for h in Y}
    for k, f in enumerate(forms):
        v = combine(R[f["a"]], R.get(f.get("b"), R[f["a"]]), f["op"])
        rx = pd.DataFrame(v).rank(axis=1).to_numpy()
        for h, yr in YR.items():
            both = np.isfinite(rx) & np.isfinite(yr)
            ic = S.rowcorr(np.where(both, rx, np.nan), np.where(both, yr, np.nan)); ic[both.sum(1) < S.MIN_COINS] = np.nan
            t = S.nw_t(ic, 2 * h + 6)
            if t is not None:
                res[h].append((abs(t), t, float(np.nanmean(ic)), k))
        if (k + 1) % 2000 == 0:
            log(f"  {k + 1}/{len(forms)} ({time.time() - t0:.0f}s)")
    n_tests = sum(len(v) for v in res.values())
    bar = NormalDist().inv_cdf(1 - 1 / (2 * n_tests + 1))
    out_c = {"tf": tf, "formulas": len(forms), "tests": n_tests, "month_bar_raw_count": round(bar, 2), "beyond_bar": {}, "candidates": []}
    for h, v in res.items():
        v.sort(reverse=True); out_c["beyond_bar"][h] = sum(1 for x in v if x[0] >= bar)
        for a_t, t, m, k in v[:100]:
            out_c["candidates"].append({**forms[k], "tf": tf, "h": h, "sign": 1 if t > 0 else -1, "month_ic": round(m, 4), "month_t": round(t, 2), "text": text(forms[k])})
    json.dump(out_c, open(os.path.join(out, tf, "candidates.json"), "w"), indent=1)
    log(f"SEARCH DONE {tf}: {n_tests} tests, raw-count bar {bar:.2f}, beyond it {out_c['beyond_bar']}, {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------ the history
def validate(out):
    t0 = time.time(); allc = []; V = P.get("validate", {}); chunk = int(V.get("chunk_rows", 10 ** 9))
    for tf in P["horizons"]:
        p = os.path.join(out, tf, "candidates.json")
        if not os.path.exists(p):
            continue
        C = json.load(open(p))["candidates"]; WT = win(tf); st = int(V.get("stride", {}).get(tf, 1))
        times = np.load(os.path.join(out, tf, "times.npy"))
        rows = np.flatnonzero((times >= WT["history"][0]) & (times < WT["history"][1]))[::st]; ics = [[] for _ in C]
        for k0 in range(0, len(rows), chunk):
            _, uni, X, Y, info = load(tf, out, rows[k0:k0 + chunk]); R = {}
            for i, c in enumerate(C):
                for n in (c["a"], c.get("b")):
                    if n and n not in R:
                        R[n] = rank_pct(np.asarray(X[n], float), uni)
                v = combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"])
                ics[i].append(S.ic_series(np.asarray(v, float), np.asarray(Y[c["h"]], float), uni) * c["sign"])
            del R, X, Y
            log(f"  {tf}: rows {k0 + len(rows[k0:k0 + chunk])}/{len(rows)} ({time.time() - t0:.0f}s)")
        mon = pd.to_datetime(times[rows]).to_period("M").astype(str)
        for i, c in enumerate(C):
            s_ = np.concatenate(ics[i]); t = S.nw_t(s_, int(math.ceil((2 * c["h"] + 6) / st)))
            ms = pd.Series(s_).groupby(mon).mean().dropna()
            c.update(hist_ic=round(float(np.nanmean(s_)), 4) if np.isfinite(s_).sum() else None, hist_t=t, hist_months=int(len(ms)), hist_stride=st,
                     hist_months_right=int((ms > 0).sum()), hist_by_year={y: round(float(g.mean()), 4) for y, g in ms.groupby(ms.index.str[:4])})
            allc.append(c)
        log(f"validated {tf}: {len(C)} candidates ({time.time() - t0:.0f}s)")
    bar = NormalDist().inv_cdf(1 - 1 / (2 * len(allc) + 1))
    for c in allc:
        c["holds"] = bool(c["hist_t"] is not None and c["hist_t"] >= bar and c["hist_months"] and c["hist_months_right"] / c["hist_months"] >= 0.6)
    allc.sort(key=lambda c: -(c["hist_t"] or -99))
    res = {"candidates": len(allc), "bar": round(bar, 2), "holds": [c for c in allc if c["holds"]], "top": allc[:40],
           "share_right_sign": round(float(np.mean([1.0 if (c["hist_t"] or 0) > 0 else 0.0 for c in allc])), 3)}
    json.dump(res, open(os.path.join(out, "validate.json"), "w"), indent=1)
    log(f"VALIDATE DONE: {len(allc)} candidates, bar {bar:.2f}, hold {len(res['holds'])}, right sign on history {res['share_right_sign']}")


# ------------------------------------------------------------------------------------------------ the selection (addendum 1)
def formula(c, R):
    return combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"]) * c["sign"]


def mean_corr(f, g):
    both = np.isfinite(f) & np.isfinite(g); r = S.rowcorr(np.where(both, f, np.nan), np.where(both, g, np.nan))
    r[both.sum(1) < S.MIN_COINS] = np.nan
    return float(np.nanmean(r))


def select(out):
    t0 = time.time(); v = json.load(open(os.path.join(out, "validate.json")))
    bar = max(BAR, v["bar"]); hold = [c for c in v["holds"] if c["hist_t"] >= bar]; picked, cells = [], {}
    for tf in P["horizons"]:
        C = [c for c in hold if c["tf"] == tf]
        if not C:
            continue
        times = np.load(os.path.join(out, tf, "times.npy")); WT = win(tf)
        rows = np.flatnonzero((times >= WT["history"][0]) & (times < WT["history"][1]))[::STRIDE[tf]]
        _, uni, X, _, _ = load(tf, out, rows); R = {}
        for h in P["horizons"][tf]:
            cell = sorted([c for c in C if c["h"] == h], key=lambda c: -c["hist_t"]); got, beyond = [], 0
            for c in cell:
                for n in (c["a"], c.get("b")):
                    if n and n not in R:
                        R[n] = rank_pct(np.asarray(X[n], float), uni)
                f = formula(c, R); cor = [(mean_corr(f, g["_f"]), g) for g in got]
                dup = max(cor, key=lambda x: x[0]) if cor else None
                if dup and dup[0] >= MAX_CORR:
                    dup[1]["copies"] += 1
                elif len(got) < PER_CELL:
                    got.append({**c, "_f": f, "copies": 0, "max_corr_with_earlier": round(dup[0], 2) if dup else None})
                else:
                    beyond += 1
            cells[f"{tf} h{h}"] = {"holders": len(cell), "picked": len(got), "copies_of_picks": sum(g["copies"] for g in got), "distinct_beyond_4": beyond}
            picked += [{k: x for k, x in g.items() if k != "_f"} for g in got]
        log(f"selected {tf} ({time.time() - t0:.0f}s)")
    for i, c in enumerate(picked):
        c["id"] = f"F{i + 1}"
    res = {"bar": bar, "holders_at_bar": len(hold), "holders_at_code_bar": len(v["holds"]), "cells": cells, "selected": picked}
    json.dump(res, open(os.path.join(out, "selected.json"), "w"), indent=1)
    log(f"SELECT DONE: {len(hold)} holders at {bar}, {len(picked)} selected, cells {cells}")


# ------------------------------------------------------------------------------------------------ edge per trade (protocol 2)
def top_bottom(sig, close, fund, rows, H, n=5, min_names=15, cost=None):
    """The staggered top/bottom book before costs (intraday stage 1's book): bar returns, funding, notional traded; with
    cost (bps a side per coin and bar), also each bar's cost of its weight changes."""
    T, N = sig.shape; tgt = np.zeros((T, N), np.float32)
    for t in np.flatnonzero(rows):
        s_ = sig[t]; ok = np.flatnonzero(np.isfinite(s_))
        if len(ok) < min_names:
            continue
        o = ok[np.argsort(s_[ok], kind="stable")]; tgt[t, o[-n:]] = 0.5 / n; tgt[t, o[:n]] = -0.5 / n
    w = pd.DataFrame(tgt).rolling(H, min_periods=1).sum().to_numpy() / H
    with np.errstate(all="ignore"):
        r = close[1:] / close[:-1] - 1.0
    r = np.where(np.isfinite(r), r, 0.0); g = np.zeros(T); f = np.zeros(T); tr = np.zeros(T)
    g[1:] = (w[:-1] * r).sum(1); f[1:] = -(w[:-1] * np.nan_to_num(fund[1:])).sum(1); tr[1:] = np.abs(np.diff(w, axis=0)).sum(1); tr[0] = np.abs(w[0]).sum()
    if cost is None:
        return g, f, tr
    c = np.zeros(T); dw = np.abs(np.diff(w, axis=0)); c[1:] = (dw * np.nan_to_num(cost[1:], nan=0.0)).sum(1) * 1e-4; c[0] = (np.abs(w[0]) * np.nan_to_num(cost[0])).sum() * 1e-4
    return g, f, tr, c


def edge(out):
    from bt.strategy.expr import demean_groups
    t0 = time.time(); sel = json.load(open(os.path.join(out, "selected.json")))["selected"]; res = []
    tt = lambda x: round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if len(x) > 2 and x.std() > 0 else None
    for tf in P["horizons"]:
        C = [c for c in sel if c["tf"] == tf]
        if not C:
            continue
        d = os.path.join(out, tf); WT = win(tf); times = np.load(f"{d}/times.npy")
        idx = np.flatnonzero((times >= WT["history"][0]) & (times < WT["history"][1])); rows = slice(int(idx[0]), int(idx[-1]) + 2)
        tm, uni, X, Y, info = load(tf, out, rows); inh = (tm >= WT["history"][0]) & (tm < WT["history"][1])
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float)
        fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float) if os.path.exists(f"{d}/funding.npy") else np.zeros_like(close)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); day = pd.to_datetime(tm - 1, unit="ns").floor("D").to_numpy()
        cst = np.asarray(np.load(f"{d}/cost_bps.npy", mmap_mode="r")[rows], float) if os.path.exists(f"{d}/cost_bps.npy") else None
        for c in C:
            ra = rank_pct(np.asarray(X[c["a"]], float), uni); rb = rank_pct(np.asarray(X[c["b"]], float), uni) if c.get("b") else ra
            f = (combine(ra, rb, c["op"]) * c["sign"]).astype(float); del ra, rb
            ladder = {}
            for h in P["horizons"][tf]:
                ic = S.ic_series(f, np.asarray(Y[h], float), uni)[inh]
                ladder[hname(tf, h)] = {"ic": round(float(np.nanmean(ic)), 4), "t": S.nw_t(ic, 2 * h + 6)}
            bk = top_bottom(demean_groups(f, vb), close, fund, inh, c["h"], cost=cst); g, fu, tr = bk[:3]
            D = pd.DataFrame({"g": g[inh], "f": fu[inh], "tr": tr[inh], **({"c": bk[3][inh]} if cst is not None else {})}).groupby(day[inh]).sum(); yr = 365 * 100
            be = float((D.g.sum() + D.f.sum()) / D.tr.sum()) * 1e4 if D.tr.sum() > 0 else None
            e = {k: c.get(k) for k in ("id", "tf", "h", "text", "sign", "hist_ic", "hist_t", "copies")}
            e.update(horizon=hname(tf, c["h"]), ic_by_horizon=ladder, gross_pct_yr=round(float(D.g.mean()) * yr, 1), t_gross=tt(D.g),
                     funding_pct_yr=round(float(D.f.mean()) * yr, 1), turnover_per_day=round(float(D.tr.mean()), 2),
                     breakeven_bps=round(be, 2) if be is not None else None, days=int(len(D)),
                     net_pct_yr={k: round(float((D.g + D.f - cc * 1e-4 * D.tr).mean()) * yr, 1) for k, cc in (("maker_1.5", 1.5), ("taker_4.5", 4.5), ("taker_10.4", 10.4))})
            if cst is not None:
                e.update(book_cost_bps=round(float(D.c.sum() / D.tr.sum()) * 1e4, 2) if D.tr.sum() > 0 else None,
                         net_own_cost_pct_yr=round(float((D.g + D.f - D.c).mean()) * yr, 1), t_net_own_cost=tt(D.g + D.f - D.c))
            res.append(e)
            log(f"{c['id']} {tf} {e['horizon']} {e['text'][:50]}: IC {ladder} | gross {e['gross_pct_yr']}%/yr t {e['t_gross']}, turnover {e['turnover_per_day']}/day, "
                f"break-even {e['breakeven_bps']} bps, own cost {e.get('book_cost_bps')} bps, net at own cost {e.get('net_own_cost_pct_yr')}%/yr ({time.time() - t0:.0f}s)")
        del X, Y
    json.dump({"picks": res}, open(os.path.join(out, "edge.json"), "w"), indent=1)
    log(f"EDGE DONE: {len(res)} picks")


def books2(tf, out):
    """Protocol 3: walk-forward books with each coin's own cost (top_bottom), for the picks whose break-even reaches their own cost."""
    from bt.strategy.expr import demean_groups
    import stage2 as S2
    t0 = time.time(); d = os.path.join(out, tf); WT = win(tf)
    E = {e["id"]: e for e in json.load(open(os.path.join(out, "edge.json")))["picks"] if e["tf"] == tf}
    H = [c for c in json.load(open(os.path.join(out, "selected.json")))["selected"] if c["tf"] == tf and c["id"] in E
         and E[c["id"]]["breakeven_bps"] is not None and E[c["id"]]["book_cost_bps"] is not None and E[c["id"]]["breakeven_bps"] >= E[c["id"]]["book_cost_bps"]]
    res = []
    if H:
        times = np.load(f"{d}/times.npy"); idx = np.flatnonzero((times >= WT["history"][0]) & (times < WT["month"][1])); rows = slice(int(idx[0]), int(idx[-1]) + 2)
        tm, uni, X, Y, info = load(tf, out, rows); live = (tm >= WT["history"][0]) & (tm < WT["month"][1])
        close = np.asarray(np.load(f"{d}/close.npy", mmap_mode="r")[rows], float); fund = np.asarray(np.load(f"{d}/funding.npy", mmap_mode="r")[rows], float)
        vb = np.asarray(np.load(f"{d}/vb.npy", mmap_mode="r")[rows], float); cst = np.asarray(np.load(f"{d}/cost_bps.npy", mmap_mode="r")[rows], float)
        day = pd.to_datetime(tm - 1, unit="ns").floor("D").to_numpy()
        for c in H:
            ra = rank_pct(np.asarray(X[c["a"]], float), uni); rb = rank_pct(np.asarray(X[c["b"]], float), uni) if c.get("b") else ra
            dm = demean_groups((combine(ra, rb, c["op"]) * c["sign"]).astype(float), vb); var, parts = {}, {}
            for N in (5, 10):
                for Hb in (c["h"], 3 * c["h"]):
                    g, fu, tr, cc = top_bottom(dm, close, fund, live, Hb, n=N, cost=cst)
                    D = pd.DataFrame({"net": g + fu - cc, "gross": g, "funding": fu, "cost": -cc, "turnover": tr})[live].groupby(day[live]).sum()
                    var[f"N{N}_H{Hb}"] = D["net"]; parts[f"N{N}_H{Hb}"] = D
            wf = S2.walk(var)
            r = {k: c.get(k) for k in ("id", "tf", "h", "text", "sign", "hist_ic", "hist_t", "copies")}
            r.update(horizon=hname(tf, c["h"]), breakeven_bps=E[c["id"]]["breakeven_bps"], book_cost_bps=E[c["id"]]["book_cost_bps"],
                     variants={k: {w: stats(x, *WT[w]) for w in WT} for k, x in var.items()},
                     parts_pct_yr={k: {w: cost_parts(D_.drop(columns="turnover"), *WT[w]) for w in WT} for k, D_ in parts.items()},
                     walk_forward={w: stats(wf, *WT[w]) for w in WT}, picks=wf.attrs["picks"],
                     wf_by_year={y: round(float(g_.sum()) * 100, 1) for y, g_ in wf.groupby(pd.to_datetime(wf.index).year)})
            hw, mw = r["walk_forward"]["history"], r["walk_forward"]["month"]
            r["holds_as_book"] = bool(hw and hw["net"] > 0 and (hw["t"] or 0) >= 2 and mw and mw["net"] > 0); res.append(r)
            log(f"{tf} {c['id']} {r['horizon']} {c['text'][:50]}: WF history {hw} month {mw} -> {'HOLDS' if r['holds_as_book'] else 'no'} ({time.time() - t0:.0f}s)")
    json.dump({"tf": tf, "books": res}, open(os.path.join(d, "books2.json"), "w"), indent=1)
    log(f"BOOKS2 DONE {tf}: {sum(r['holds_as_book'] for r in res)} of {len(res)} hold as books")


# ------------------------------------------------------------------------------------------------ explanations
EXPLAIN = """You explain statistical regularities found in crypto data, and you say honestly when an explanation is weak.

{venue_text} Each formula below combines one or two inputs (described below it) through cross-sectional ranks. It was found by searching {formulas} formulas over ONE MONTH ({month_text}), as one of the 100 best of its timeframe and horizon by the rank correlation across coins (IC) with the next return (after the coin's BTC and alt-index betas, net of funding, volatility-scaled, demeaned within volatility buckets). Then it was checked on the 17 months BEFORE that month, which the search never saw, and it held there: same sign, t above {bar}, right sign in at least 60% of the months. Its sign is set so that a higher value predicts a higher return, and both ICs below are shown with that sign (positive means the formula worked as written). Similar formulas were removed: each one below stands for itself and for any near-copies of it.

For each formula write: "mechanism" (who is forced or biased into the trade, who takes the other side, why it lasts for this horizon; two or three sentences), "other_explanation" (the likeliest non-economic explanation: a known effect such as short-term reversal or the low-volatility anomaly, a construction artifact), "verdict" (one of "economic", "known_effect", "noise_or_artifact"), and "tradable" ("yes" if a long/short book on it should pay trading costs of about 10 bps a side (taker fee and slippage) at its horizon, "inside_model_only", "no").

ANSWER with one JSON object {{"inputs": [{{"name": "<the id as given>", "mechanism": "...", "other_explanation": "...", "verdict": "...", "tradable": "..."}}]}}.

THE FORMULAS (id | timeframe, horizon | formula | month IC, t | history IC, t, months right):
{rows}

THE INPUTS:
{inputs}"""


def explain(cfg_path, out):
    sys.path.insert(0, os.path.join(HERE, "..", "screen")); import propose as PR
    from pilot import llm
    from pilot.loop import load_config
    cfg = load_config(cfg_path); sel = json.load(open(os.path.join(out, "selected.json"))); H = sel["selected"]
    if not H:
        log("nothing to explain"); return
    used, desc = set(), {}
    for tf in P["horizons"]:
        p = os.path.join(out, tf, "inputs.json")
        if os.path.exists(p):
            desc.update({f"{tf}:{b['name']}": b for b in json.load(open(p))})
    rows = []
    for i, c in enumerate(H):
        used |= {f"{c['tf']}:{c['a']}"} | ({f"{c['tf']}:{c['b']}"} if c.get("b") else set())
        sg = "" if c["sign"] > 0 else "minus ("
        rows.append(f"{c['id']} | {c['tf']} bars, {hname(c['tf'], c['h'])} | {sg}{c['text']}{')' if c['sign'] < 0 else ''} | {c['sign'] * c['month_ic']:+.4f}, t {c['sign'] * c['month_t']:+.2f} | "
                    f"{c['hist_ic']:+.4f}, t {c['hist_t']:+.2f}, {c['hist_months_right']}/{c['hist_months']}")
    inputs = "\n".join(f"{k}: {desc[k]['expr']} ({desc[k]['why']})" for k in sorted(used))
    n = sum(json.load(open(os.path.join(out, tf, "candidates.json")))["formulas"] for tf in P["horizons"] if os.path.exists(os.path.join(out, tf, "candidates.json")))
    tfs = sorted({c["tf"] for c in H}, key=lambda t: BAR_MIN[t]); bn = [t for t in tfs if P["data"][t].get("venue") == "binance"]
    venue_text = "Perpetual futures, the 100 most traded coins at each bar: " + "; ".join(
        f"{'Binance' if t in bn else 'Hyperliquid'} on {t} bars" for t in tfs) + "."
    month_text = "; ".join(f"{t} bars: {P['windows'].get(t, P['windows'])['month'][0][:10]} to {P['windows'].get(t, P['windows'])['month'][1][:10]}" for t in tfs)
    system = EXPLAIN.format(formulas=n, bar=sel["bar"], rows="\n".join(rows), inputs=inputs, venue_text=venue_text, month_text=month_text)
    cl = llm.Client(dict(PR.MEMBERS[2], key_file=cfg["model"]["key_file"])); r = cl.chat(system, "Explain every formula.")
    got = {a["name"]: a for a in PR.parse_answer(r["text"]) if isinstance(a, dict) and a.get("name")}
    res = [{**c, **{k: (got.get(c["id"]) or {}).get(k) for k in ("mechanism", "other_explanation", "verdict", "tradable")}} for c in H]
    json.dump({"cost": round(r["cost"], 2), "formulas": res}, open(os.path.join(out, "explain.json"), "w"), indent=1)
    log(f"EXPLAINED {len(res)} formulas, ${r['cost']:.2f}")


# ------------------------------------------------------------------------------------------------ books
def stats(d, a, b):
    t = pd.to_datetime(d.index).values.astype("datetime64[ns]").astype(np.int64); x = d[(t >= a) & (t < b)]
    if len(x) < 10:
        return None
    cum = x.cumsum()
    return {"net": round(float(x.mean()) * 365 * 100, 1), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if x.std() > 0 else None,
            "maxdd": round(float((cum.cummax() - cum).max()) * 100, 1), "days": int(len(x)), "total": round(float(x.sum()) * 100, 1)}


def cost_parts(d, a, b):
    t = pd.to_datetime(d.index).values.astype("datetime64[ns]").astype(np.int64); x = d[(t >= a) & (t < b)]
    return {k: round(float(x[k].mean()) * 365 * 100, 1) for k in x.columns} if len(x) >= 10 else None


def wf_parts(parts, picks):
    out = []
    for m, k in picks.items():
        d = parts[k]; idx = pd.to_datetime(d.index).to_period("M").astype(str); out.append(d[idx == m])
    return pd.concat(out) if out else pd.DataFrame(columns=["net", "gross", "fees", "slippage", "funding"])


def books(cfg_path, tf, out):
    from pilot.loop import load_config
    from bt import api, execution as EX
    sys.path.insert(0, os.path.join(HERE, "..", "screen")); import stage2 as S2
    t0 = time.time(); H = [c for c in json.load(open(os.path.join(out, "selected.json")))["selected"] if c["tf"] == tf]; WT = win(tf)
    if P.get("books_min_breakeven_bps") is not None:
        be = {e["id"]: e["breakeven_bps"] for e in json.load(open(os.path.join(out, "edge.json")))["picks"]}
        H = [c for c in H if (be.get(c["id"]) or -1e9) >= P["books_min_breakeven_bps"]]
    if not H:
        json.dump({"tf": tf, "books": []}, open(os.path.join(out, tf, "books.json"), "w")); log(f"BOOKS DONE {tf}: none hold"); return
    cfg = load_config(cfg_path); ex = EX.load(cfg["execution"]); ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    spec = data_spec(tf); spec = dict(spec, tables=["bars", "funding"]); spec.pop("extra", None); spec.pop("flow_from", None)
    from bt.data.store import Store
    store = Store(os.path.expanduser(cfg["store"])); sess = session(cfg_path, spec, "b"); pn = sess.panel("b")
    uni_spec = {k: v2 for k, v2 in ref["universe"].items() if k not in ("venue", "kind")}; cx = sess.context("b", {"universe": uni_spec})
    times, uni, X, Y, info = load(tf, out); insts = np.load(os.path.join(out, tf, "insts.npy"))
    ti = pd.Index(times).get_indexer(np.asarray(cx.panel.times, np.int64)); ii = pd.Index(insts).get_indexer([str(i) for i in cx.panel.instruments])
    r_ok, c_ok = np.flatnonzero(ti >= 0), np.flatnonzero(ii >= 0); res = []
    w_ = P["windows"].get(tf, P["windows"]); frm, to = w_["history"][0], w_["month"][1]
    for c in H:
        ra = rank_pct(np.asarray(X[c["a"]], float), uni); rb = rank_pct(np.asarray(X[c["b"]], float), uni) if c.get("b") else ra
        f = combine(ra, rb, c["op"]) * c["sign"]; sig = np.full(cx.panel.shape, np.nan); sig[np.ix_(r_ok, c_ok)] = f[np.ix_(ti[r_ok], ii[c_ok])]
        var, parts = {}, {}
        for N in (5, 10):
            for Hb in (c["h"], 3 * c["h"]):
                s = {"schema": "strategy/1", "name": f"{c['text']} N{N} H{Hb}", "bar": tf, "universe": ref["universe"],
                     "signal": {"type": "expression", "expr": "mom(bars=1)", "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]},
                     "portfolio": {"type": "top_bottom", "n_long": N, "n_short": N, "gross": 1.0, "weight": "equal", "hold_bars": Hb, "min_names": 15}}
                o = api.backtest(s, spec, ex, store, frm, to, panel=pn, signal=sig, cx=cx)
                b = o["ledger"].bars; b = b[b["phase"] == "measure"]
                day = pd.to_datetime(b["time"].to_numpy() - 1, unit="ns").floor("D")
                d = b.groupby(day.to_numpy())[["net", "gross", "fees", "slippage", "funding"]].sum()
                var[f"N{N}_H{Hb}"] = d["net"]; parts[f"N{N}_H{Hb}"] = d
                log(f"   {c['id']} N{N} H{Hb}: {time.time() - t0:.0f}s")
        wf = S2.walk(var)
        r = {k: c[k] for k in ("id", "tf", "h", "a", "b", "op", "sign", "text", "month_ic", "month_t", "hist_ic", "hist_t", "copies") if k in c}
        r["variants"] = {k: {w: stats(x, *WT[w]) for w in WT} for k, x in var.items()}
        r["parts_pct_yr"] = {k: {w: cost_parts(d, *WT[w]) for w in WT} for k, d in parts.items()}
        r["parts_pct_yr"]["walk_forward"] = {w: cost_parts(wf_parts(parts, wf.attrs["picks"]), *WT[w]) for w in WT}
        r["walk_forward"] = {w: stats(wf, *WT[w]) for w in WT}; r["picks"] = wf.attrs["picks"]
        r["wf_by_year"] = {y: round(float(g.sum()) * 100, 1) for y, g in wf.groupby(pd.to_datetime(wf.index).year)}
        hw, mw = r["walk_forward"]["history"], r["walk_forward"]["month"]
        r["holds_as_book"] = bool(hw and hw["net"] > 0 and (hw["t"] or 0) >= 2 and mw and mw["net"] > 0)
        res.append(r); log(f"{tf} {c['text']} h{c['h']}: WF history {hw} month {mw} -> {'HOLDS' if r['holds_as_book'] else 'no'} ({time.time() - t0:.0f}s)")
    json.dump({"tf": tf, "books": res}, open(os.path.join(out, tf, "books.json"), "w"), indent=1)
    log(f"BOOKS DONE {tf}: {sum(r['holds_as_book'] for r in res)} of {len(res)} hold as books")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "features":
        features(sys.argv[2], sys.argv[3], os.path.expanduser(sys.argv[4]))
    elif m == "search":
        search(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif m == "validate":
        validate(os.path.expanduser(sys.argv[2]))
    elif m == "select":
        select(os.path.expanduser(sys.argv[2]))
    elif m == "edge":
        edge(os.path.expanduser(sys.argv[2]))
    elif m == "books2":
        books2(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif m == "explain":
        explain(sys.argv[2], os.path.expanduser(sys.argv[3]))
    else:
        books(sys.argv[2], sys.argv[3], os.path.expanduser(sys.argv[4]))
