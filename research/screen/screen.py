"""IC screen (protocol.json in this folder, frozen before any run): which inputs predict the next 4-hour, 1-day and
3-day returns across Hyperliquid's top 100 over the last 12 months, and which add to the ranking model's prediction.
Modes:
  model CFG OUT_DIR                 the ranking model's walk-forward signal, read from its prediction cache -> OUT_DIR/model.npz
  run CFG CATALOG.json OUT_DIR TAG  every catalog input through the screen -> OUT_DIR/TAG.json, OUT_DIR/TAG_pic.npz
  judge OUT_DIR TAG [TAG ...]       the bar over every test of the rounds named, and the verdicts -> OUT_DIR/judge.json
CFG: pilots/council_tf_11.json (the store, and the model's configuration)."""
import json, math, os, sys, time, warnings
from statistics import NormalDist
import numpy as np, pandas as pd

warnings.simplefilter("ignore", RuntimeWarning)                               # all-NaN bars and windows: NaN by design
HERE = os.path.dirname(os.path.abspath(__file__))
PROT = json.load(open(os.environ.get("SCREEN_PROTOCOL") or os.path.join(HERE, "protocol.json")))   # SCREEN_PROTOCOL: another frozen protocol
SCORE = PROT.get("score", "pic"); STAB = PROT.get("stability", ["last6", "last3"])
HS = tuple(PROT["horizons"]); COST = float(PROT["cost_per_side"]); MIN_COINS = 20; BPY = 2190.0
W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in PROT["windows"].items()}
log = lambda *a: print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ the model's signal
def model_signal(cfg_path, out_dir):
    sys.path[:0] = [os.path.join(HERE, "..", "modelc"), os.path.join(HERE, "..", "design")]
    import improve2 as I2, run as R1
    from pilot.loop import Pilot
    c = dict(I2.config(cfg_path, "hl")); c["name"] = c["campaign"] = "screen-model"; c["out"] = "~/algopipe-runs/pilots/screen-model"
    P = Pilot(c, None, log=log); P.use("4h")
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    P.refit = dict(P.refit, seeds=R1.SEEDS)
    s = P.ml_fill(I2.variant(ref, "c5_netfund_stop", {}))
    sig = np.asarray(P.ml_signal(s), np.float32)
    pn = P.sess.panel(P.dk); mv = pn.main_view() if hasattr(pn, "main_view") else pn
    np.savez_compressed(os.path.join(out_dir, "model.npz"), sig=sig, times=np.asarray(mv.times, np.int64), insts=np.asarray([str(i) for i in mv.instruments]))
    log("model signal", sig.shape, "finite share", round(float(np.isfinite(sig).mean()), 3))


# ------------------------------------------------------------------------------------------------ statistics
def rk(a, m):
    return pd.DataFrame(np.where(m, a, np.nan)).rank(axis=1).to_numpy()


def rowcorr(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        am = a - np.nanmean(a, 1, keepdims=True); bm = b - np.nanmean(b, 1, keepdims=True)
        return np.nansum(am * bm, 1) / np.sqrt(np.nansum(am ** 2, 1) * np.nansum(bm ** 2, 1))


def ic_series(x, y, uni):
    m = uni & np.isfinite(x) & np.isfinite(y); ic = rowcorr(rk(x, m), rk(y, m)); ic[m.sum(1) < MIN_COINS] = np.nan
    return ic


def pic_series(x, y, mdl, uni, min_coins=MIN_COINS):
    """Per bar: the input's rank regressed on the model signal's rank across the same coins; the IC of the residual."""
    m = uni & np.isfinite(x) & np.isfinite(y) & np.isfinite(mdl)
    rx, ry, rm = rk(x, m), rk(y, m), rk(mdl, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = rx - np.nanmean(rx, 1, keepdims=True); mc = rm - np.nanmean(rm, 1, keepdims=True)
        beta = np.nansum(xc * mc, 1) / np.nansum(mc ** 2, 1)
    out = rowcorr(xc - beta[:, None] * mc, ry); out[m.sum(1) < min_coins] = np.nan
    return out


def nw_t(s, lag):
    x = np.asarray(s, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 60:
        return None
    xm = x - x.mean(); v = xm @ xm / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xm[k:] @ xm[:-k]) / n
    return round(float(x.mean() / math.sqrt(v / n)), 2) if v > 0 else None


def summary(s, times, h):
    out = {}
    for k, (a, b) in W.items():
        v = s[(times >= a) & (times < b)]
        out[k] = round(float(np.nanmean(v)), 4) if np.isfinite(v).sum() >= 30 else None
    r = (times >= W["main"][0]) & (times < W["main"][1])
    out["t"] = nw_t(s[r], 2 * h + 6)
    ms = pd.Series(s[r]).groupby(pd.to_datetime(times[r]).to_period("M").astype(str)).mean().dropna()
    sg = np.sign(out["main"] or 0.0)
    out["months_right"], out["months"] = (int((np.sign(ms) == sg).sum()) if sg else 0), int(len(ms))
    return out


# ------------------------------------------------------------------------------------------------ the screen
def tables_for(cat):
    """The protocol's tables a catalog's formulas read (bars, funding and the Binance join always): a pass loads only
    those, so the panel of 2 years x 235 coins fits in memory. Universe, labels and windows do not depend on them."""
    import re
    need = {"bars", "funding"}
    for c in cat:
        e = c["expr"]
        need |= {f"ext:{m}" for m in re.findall(r"ext\(name='([a-z_]+)'", e)}
        if re.search(r"\b(liq|open_flow|close_flow)\(", e):
            need.add("hl_flow")
        if re.search(r"\bunlock_(size|days|since)\(", e):
            need.add("unlocks")
        if re.search(r"\b(oi_chg|oi_turn|spread|spread_chg|prem)\b", e):
            need.add("asset_ctx")
    return [t for t in PROT["data"]["tables"] if t in need]


def context(cfg_path, tables):
    from pilot.loop import load_config
    from bt.validation import Session
    from bt.data.store import Store
    c = load_config(cfg_path)
    sess = Session(Store(os.path.expanduser(c["store"])), {"hl_s": dict(PROT["data"], tables=tables)}, log)
    return sess.context("hl_s", {"universe": dict(PROT["universe"])})


def run(cfg_path, cat_path, out_dir, tag):
    from bt import labels as LB, train as TR
    from pilot.loop import ic_profile
    t0 = time.time(); cat = json.load(open(cat_path)); tables = tables_for(cat); log("tables", tables)
    cx = context(cfg_path, tables); pn = cx.panel
    times = np.asarray(pn.times, np.int64); uni = np.asarray(cx.universe, bool)
    close = np.asarray(pn["close"], float); fund = np.asarray(pn["funding"], float)
    for f, p in (("sigma", {}), ("lret", {}), ("beta_factor", {}), ("vol_bucket", {"n": 5}), ("dollar_volume", {})):
        cx.get(f, **p)
    Y = {h: np.asarray(LB.compute(cx, {**PROT["label"], "bars": h}), float) for h in HS}
    z = np.load(os.path.join(out_dir, "model.npz"))
    ti = pd.Index(z["times"]).get_indexer(times); ii = pd.Index(z["insts"]).get_indexer([str(i) for i in pn.instruments])
    mdl = np.full(uni.shape, np.nan); r_ok, c_ok = np.flatnonzero(ti >= 0), np.flatnonzero(ii >= 0)
    mdl[np.ix_(r_ok, c_ok)] = z["sig"][np.ix_(ti[r_ok], ii[c_ok])]
    main = (times >= W["main"][0]) & (times < W["main"][1]); um = uni & main[:, None]
    base_keys = set(cx.cache)
    log(f"panel {pn.shape}, universe coin-bars in main {int(um.sum())}, model signal on {np.isfinite(mdl[um]).mean():.3f} of them, {time.time() - t0:.0f}s")
    diag = {"panel": list(pn.shape), "main_universe_coin_bars": int(um.sum()), "model_coverage": round(float(np.isfinite(mdl[um]).mean()), 3),
            "model_ic": {h: summary(ic_series(mdl, Y[h], uni), times, h) for h in HS}}
    log("model's own IC", json.dumps(diag["model_ic"]))
    rows, series = [], {}
    for k, c in enumerate(cat):
        t1 = time.time()
        try:
            x = np.asarray(TR.values(cx, "expr", {"expr": c["expr"]}), float).copy(); x[~np.isfinite(x)] = np.nan
            cov = round(float(np.isfinite(x[um]).mean()), 3)
            prof = ic_profile(x, close, uni, main, horizons=HS, cost=COST, funding=fund) if cov > 0 else {}
            for h in HS:
                ic, pic = ic_series(x, Y[h], uni), pic_series(x, Y[h], mdl, uni)
                row = {"name": c["name"], "group": c["group"], "expr": c["expr"], "h": h, "coverage": cov,
                       "ic": summary(ic, times, h), "pic": summary(pic, times, h)}
                p = prof.get(h)
                if p:
                    gross, cst, churn = p[2], p[3], p[5]
                    row["book"] = {"gross_pct_yr": abs(gross), "cost_pct_yr": cst, "net_pct_yr": round(abs(gross) - cst, 1), "churn": churn,
                                   "breakeven_bps": round(abs(gross) / 100 / (2 * churn / h * BPY) * 1e4, 1) if churn > 0 else None, "t_gross": p[1]}
                rows.append(row); series[f"{c['name']}|{h}"] = (ic if SCORE == "ic" else pic)[main].astype(np.float32)
            best = max((r for r in rows[-len(HS):]), key=lambda r: abs(r[SCORE]["t"] or 0))
            log(f"[{k + 1}/{len(cat)}] {c['name']}: cov {cov}, best h {best['h']} ic t {best['ic']['t']} pic t {best['pic']['t']} ({time.time() - t1:.1f}s)")
        except Exception as e:                                                # noqa: BLE001 - one bad formula does not stop the screen
            rows.append({"name": c["name"], "group": c["group"], "expr": c["expr"], "error": f"{type(e).__name__}: {str(e)[:200]}"})
            log(f"[{k + 1}/{len(cat)}] {c['name']}: ERROR {type(e).__name__}: {str(e)[:200]}")
        for key in [q for q in cx.cache if q not in base_keys]:
            del cx.cache[key]
        if (k + 1) % 20 == 0 or k + 1 == len(cat):
            json.dump({"tag": tag, "catalog": cat_path, "diag": diag, "rows": rows}, open(os.path.join(out_dir, f"{tag}.json"), "w"))
            np.savez_compressed(os.path.join(out_dir, f"{tag}_pic.npz"), **series)
    np.save(os.path.join(out_dir, "main_times.npy"), times[main])
    log(f"ROUND DONE {tag}: {len(cat)} inputs, {sum(1 for r in rows if 'error' in r)} errors, {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------ the verdicts
def m_eff(series: dict) -> float:
    """Li and Ji (2005): the effective number of independent tests from the eigenvalues of their correlation matrix."""
    n = max(len(v) for v in series.values()); mp = min(200, max(30, int(0.6 * n)))   # a one-month window holds about 180 bars
    C = np.array(pd.DataFrame(series).corr(min_periods=mp).fillna(0.0).to_numpy(), dtype=float, copy=True); np.fill_diagonal(C, 1.0)
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(sum((1.0 if v >= 1 else 0.0) + (v - math.floor(v)) for v in lam))


def judge(out_dir, tags):
    rows, series = [], {}
    for t in tags:
        rows += [dict(r, round=t) for r in json.load(open(os.path.join(out_dir, f"{t}.json")))["rows"] if "error" not in r]
        z = np.load(os.path.join(out_dir, f"{t}_pic.npz")); series.update({k: z[k] for k in z.files})
    tested = [r for r in rows if r[SCORE]["t"] is not None]
    M = m_eff({f"{r['name']}|{r['h']}": series[f"{r['name']}|{r['h']}"] for r in tested})
    bar = NormalDist().inv_cdf(1 - 1 / (2 * M + 1)); bar_n = NormalDist().inv_cdf(1 - 1 / (2 * len(tested) + 1))
    sg = lambda v: np.sign(v or 0.0)
    for r in tested:
        p = r[SCORE]; s = sg(p["main"])
        r["passes"] = bool(abs(p["t"]) >= bar and s != 0 and all(sg(p[w]) == s for w in STAB) and r["coverage"] >= 0.3)
        r["in_model"] = bool((r["ic"]["t"] is not None and abs(r["ic"]["t"]) >= bar) and abs(r["pic"]["t"] or 0) < bar)
        be = (r.get("book") or {}).get("breakeven_bps")
        r["pays_costs_alone"] = bool(be is not None and be >= 2 * COST * 1e4)  # information only (addendum): not part of the pass rule
    tested.sort(key=lambda r: -abs(r[SCORE]["t"]))
    res = {"score": SCORE, "protocol": PROT.get("name"), "tests": len(tested), "effective_tests": round(M, 1), "bar": round(bar, 2), "bar_on_raw_count": round(bar_n, 2), "rounds": tags,
           "passes": [r for r in tested if r["passes"]], "passes_paying_costs_alone": [r for r in tested if r["passes"] and r["pays_costs_alone"]],
           "in_model": [r for r in tested if r["in_model"]][:40], "top": tested[:60]}
    json.dump(res, open(os.path.join(out_dir, "judge.json"), "w"), indent=1)
    log(f"tests {len(tested)}, effective {M:.1f}, bar {bar:.2f} (raw count {bar_n:.2f}); passes {len(res['passes'])}")
    for r in tested[:25]:
        p = r[SCORE]
        log(f"  {r['name']:<28} h{r['h']:<3} {SCORE} t {p['t']:>6} [{p['main']}, " + ", ".join(f"{w} {p[w]}" for w in STAB) + "] "
            f"ic t {r['ic']['t']} pic t {r['pic']['t']} cov {r['coverage']} be {(r.get('book') or {}).get('breakeven_bps')}{'  PASS' if r['passes'] else ''}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "model":
        os.makedirs(os.path.expanduser(sys.argv[3]), exist_ok=True); model_signal(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif mode == "run":
        run(sys.argv[2], sys.argv[3], os.path.expanduser(sys.argv[4]), sys.argv[5])
    else:
        judge(os.path.expanduser(sys.argv[2]), sys.argv[3:])
