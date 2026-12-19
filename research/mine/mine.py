"""Formula mining (protocol.json in this folder, frozen first): pairs of inputs on the last month, checked on the 17
months before, explained, and traded. Modes (OUT = ~/algopipe-research/mine):
  features CFG TF OUT    the inputs, labels and universe of one timeframe (4h or 1h) -> OUT/TF/*.npy
  search TF OUT          every formula's month IC -> OUT/TF/candidates.json (100 per horizon)
  validate OUT           the candidates on the history -> OUT/validate.json
  select OUT             addendum 1: up to 4 distinct holders per timeframe and horizon -> OUT/selected.json
  explain CFG OUT        Claude Opus 5.5 explains the selected formulas -> OUT/explain.json
  books CFG TF OUT       books on the selected formulas of one timeframe, walk-forward -> OUT/TF/books.json"""
import copy, itertools, json, math, os, sys, time, warnings
from statistics import NormalDist
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
import base as BASE
import screen as S

warnings.simplefilter("ignore", RuntimeWarning)
P = json.load(open(os.path.join(HERE, "protocol.json")))
W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in P["windows"].items()}
OPS = ("sum", "diff", "prod", "a_bhi", "a_blo", "b_ahi", "b_alo")
BAR = 3.35                                      # addendum 1: the frozen text's number (its formula gives 3.14 for 600)
PER_CELL, MAX_CORR, STRIDE = 4, 0.5, {"4h": 3, "1h": 12}
log = lambda *a: print(*a, flush=True)


def data_spec(tf):
    d = P["data"]; t = d[tf]
    s = {"schema": "data/1", "snapshot": d["snapshot"], "venue": d["venue"], "bar": tf, "tables": t["tables"], "from": d["from"], "to": d["to"],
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
    sess = session(cfg_path, data_spec(tf), "m"); cx = sess.context("m", {"universe": dict(P["universe"])}); pn = cx.panel
    times = np.asarray(pn.times, np.int64); uni = np.asarray(cx.universe, bool)
    np.save(f"{d}/times.npy", times); np.save(f"{d}/uni.npy", uni); np.save(f"{d}/insts.npy", np.asarray([str(i) for i in pn.instruments]))
    for f, p in (("sigma", {}), ("lret", {}), ("beta_factor", {}), ("vol_bucket", {"n": 5}), ("dollar_volume", {})):
        cx.get(f, **p)
    for h in P["horizons"][tf]:
        np.save(f"{d}/y_{h}.npy", np.asarray(LB.compute(cx, {**P["label"], "bars": h}), np.float32))
    keep = set(cx.cache); month = (times >= W["month"][0]) & (times < W["month"][1]); um = uni & month[:, None]; info = []
    for b in BASE.TF[tf]():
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
    rows = np.flatnonzero((times >= W["month"][0]) & (times < W["month"][1]))
    tm, uni, X, Y, info = load(tf, out, rows); names = [b["name"] for b in info]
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
    t0 = time.time(); allc = []
    for tf in P["horizons"]:
        p = os.path.join(out, tf, "candidates.json")
        if not os.path.exists(p):
            continue
        C = json.load(open(p))["candidates"]; times, uni, X, Y, info = load(tf, out)
        hist = (times >= W["history"][0]) & (times < W["history"][1]); R = {}
        for c in C:
            for n in (c["a"], c.get("b")):
                if n and n not in R:
                    R[n] = rank_pct(np.asarray(X[n], float), uni)
            v = combine(R[c["a"]], R.get(c.get("b"), R[c["a"]]), c["op"])
            ic = S.ic_series(np.asarray(v, float), np.asarray(Y[c["h"]], float), uni) * c["sign"]
            s = ic[hist]; t = S.nw_t(s, 2 * c["h"] + 6)
            ms = pd.Series(s).groupby(pd.to_datetime(times[hist]).to_period("M").astype(str)).mean().dropna()
            c.update(hist_ic=round(float(np.nanmean(s)), 4) if np.isfinite(s).sum() else None, hist_t=t, hist_months=int(len(ms)),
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
    hold = [c for c in v["holds"] if c["hist_t"] >= BAR]; picked, cells = [], {}
    for tf in P["horizons"]:
        C = [c for c in hold if c["tf"] == tf]
        if not C:
            continue
        times = np.load(os.path.join(out, tf, "times.npy"))
        rows = np.flatnonzero((times >= W["history"][0]) & (times < W["history"][1]))[::STRIDE[tf]]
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
    res = {"bar": BAR, "holders_at_bar": len(hold), "holders_at_code_bar": len(v["holds"]), "cells": cells, "selected": picked}
    json.dump(res, open(os.path.join(out, "selected.json"), "w"), indent=1)
    log(f"SELECT DONE: {len(hold)} holders at {BAR}, {len(picked)} selected, cells {cells}")


# ------------------------------------------------------------------------------------------------ explanations
EXPLAIN = """You explain statistical regularities found in crypto data, and you say honestly when an explanation is weak.

Hyperliquid perpetuals, the 100 most traded coins at each bar. Each formula below combines one or two inputs (described below it) through cross-sectional ranks. It was found by searching {formulas} formulas over ONE MONTH (17 Nov to 15 Dec 2026), as one of the 100 best of its timeframe and horizon by the rank correlation across coins (IC) with the next return (after the coin's BTC and alt-index betas, net of funding, volatility-scaled, demeaned within volatility buckets). Then it was checked on the 17 months BEFORE that month, which the search never saw, and it held there: same sign, t above {bar}, right sign in at least 60% of the months. Its sign is set so that a higher value predicts a higher return, and both ICs below are shown with that sign (positive means the formula worked as written). Similar formulas were removed: each one below stands for itself and for any near-copies of it.

For each formula write: "mechanism" (who is forced or biased into the trade, who takes the other side, why it lasts for this horizon; two or three sentences), "other_explanation" (the likeliest non-economic explanation: a known effect such as short-term reversal or the low-volatility anomaly, a construction artifact), "verdict" (one of "economic", "known_effect", "noise_or_artifact"), and "tradable" ("yes" if a long/short book on it should pay trading costs of about 6.5 bps a side at its horizon, "inside_model_only", "no").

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
    hz = {"4h": {1: "4h", 6: "1d", 18: "3d"}, "1h": {1: "1h", 4: "4h", 24: "1d"}}
    rows = []
    for i, c in enumerate(H):
        used |= {f"{c['tf']}:{c['a']}"} | ({f"{c['tf']}:{c['b']}"} if c.get("b") else set())
        sg = "" if c["sign"] > 0 else "minus ("
        rows.append(f"{c['id']} | {c['tf']} bars, {hz[c['tf']][c['h']]} | {sg}{c['text']}{')' if c['sign'] < 0 else ''} | {c['sign'] * c['month_ic']:+.4f}, t {c['sign'] * c['month_t']:+.2f} | "
                    f"{c['hist_ic']:+.4f}, t {c['hist_t']:+.2f}, {c['hist_months_right']}/{c['hist_months']}")
    inputs = "\n".join(f"{k}: {desc[k]['expr']} ({desc[k]['why']})" for k in sorted(used))
    n = sum(json.load(open(os.path.join(out, tf, "candidates.json")))["formulas"] for tf in P["horizons"] if os.path.exists(os.path.join(out, tf, "candidates.json")))
    system = EXPLAIN.format(formulas=n, bar=sel["bar"], rows="\n".join(rows), inputs=inputs)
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
    t0 = time.time(); H = [c for c in json.load(open(os.path.join(out, "selected.json")))["selected"] if c["tf"] == tf]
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
    frm, to = P["windows"]["history"][0], P["windows"]["month"][1]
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
        r["variants"] = {k: {w: stats(x, *W[w]) for w in W} for k, x in var.items()}
        r["parts_pct_yr"] = {k: {w: cost_parts(d, *W[w]) for w in W} for k, d in parts.items()}
        r["parts_pct_yr"]["walk_forward"] = {w: cost_parts(wf_parts(parts, wf.attrs["picks"]), *W[w]) for w in W}
        r["walk_forward"] = {w: stats(wf, *W[w]) for w in W}; r["picks"] = wf.attrs["picks"]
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
    elif m == "explain":
        explain(sys.argv[2], os.path.expanduser(sys.argv[3]))
    else:
        books(sys.argv[2], sys.argv[3], os.path.expanduser(sys.argv[4]))
