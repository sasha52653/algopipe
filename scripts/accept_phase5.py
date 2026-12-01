"""Phase 5 acceptance: the event engine reproduces the research's path-dependent simulations.
Needs the research workspace (RESEARCH_DIR, default /home/claude/hl) and the store with snapshot 'research-2026-11-30'.
  python3 scripts/accept_phase5.py [part ...] -> research/phase5_acceptance.json; exit 0 if all checks hold.
  Parts (each in its own process, for memory): binance_2021_2024, binance_2024_2026, hyperliquid, speed.

  stops    top-5 book on model predictions with per-position stops (dd2.stopped_book): 2.5 sigma shorts only, both legs,
           with a 7-day cool-off, 4 sigma with cool-off. Strategy files with a stop rule, run through bt (routed to the
           event engine): per-bar net equal to the research book (T4.run, H=1) on all three windows, the same number of
           stops, and the stored dd2 results (measured from a0+42, results_dd2.json) reproduced from the module ledger
  maker    residual reversal k1 H3 top-5 with maker execution (maker.msim): selected c0.5 without fallback, fallback
           after 2 bars, through 0 and 20 bps, maker fee 0, taker; and the top-5 model book with maker c0.25, fallback 2
           (valid.py test 6). Per-bar net equal; stored results_maker / results_maker_top5 numbers reproduced
  vector   with no path rules the event engine gives the vectorized engine's ledger (per bar < 1e-12), top-5 model book
  poison   the maker engine passes the poison test at three cuts; the lookahead fallback (the research run discarded in
           README_improve: it traded at the decision close after seeing the next bar miss the limit) fails it. That
           variant gives the discarded run's logged numbers (279.7 %/yr, Sharpe 8.52 on Binance 2021-24), so the test
           catches the actual bug, not a stand-in
  speed    5 years x 100 instruments at 4h, stops with cool-off, vol target, taker or maker with fallback, under 2 minutes
Research conventions are used where they differ from module defaults (float32 Binance panels, funding at the stamped
time, the research maker simulation trading its full first book at a0 and leaving positions on delisted coins in place)."""
import gc, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); R = os.environ.get("RESEARCH_DIR", "/home/claude/hl")
DST = os.path.join(ROOT, "research")
PARTS = ["binance_2021_2024", "binance_2024_2026", "hyperliquid", "speed"]
args = sys.argv[1:]
if not args or len(args) > 1:                               # run the parts in fresh processes, then combine
    import subprocess
    want = args or PARTS
    for part in want:
        p = os.path.join(DST, f"phase5_{part}.json")
        if os.path.exists(p):
            os.remove(p)                                       # a stale result from an earlier run must not stand in for this one
        subprocess.run([sys.executable, os.path.abspath(__file__), part], check=False)
    out, checks = {}, {}
    for part in want:
        p = os.path.join(DST, f"phase5_{part}.json")
        if os.path.exists(p):
            d = json.load(open(p)); out[part] = d["out"]; checks.update(d["checks"]); os.remove(p)
        else:                                                  # the part crashed or wrote nothing: that is a failed check
            checks[f"part {part} finished"] = False
    res = {**out, "checks": checks, "passed": bool(checks) and all(checks.values()), "summary": f"{sum(checks.values())}/{len(checks)}"}
    json.dump(res, open(os.path.join(DST, "phase5_acceptance.json"), "w"), indent=1, default=str)
    print(json.dumps({"checks": checks, "passed": res["passed"], "summary": res["summary"]}, indent=1)); sys.exit(0 if res["passed"] else 1)
PART = args[0]
sys.path.insert(0, R); os.chdir(R)
from bt.data.store import Store
from bt.data import panel as PP, scores as SC
from bt.features import Context
from bt import api, strategy as ST
from bt.strategy.build import universe_mask
from bt.engine.event import simulate_event
from bt.engine.checks import poison, first_difference

store = Store(os.environ.get("BT_STORE", "/home/claude/btstore")); SNAP = "research-2026-11-30"
EXEC = json.load(open(os.path.join(ROOT, "specs", "exec", "research.json")))
iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%d %H:%M")
out, checks = {}, {}
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
STOPS = (("stop 2.5 sigma, shorts only", dict(k=2.5, sides=("short",)), {"rule": "stop", "side": "short", "sigma": 2.5}),
         ("stop 2.5 sigma, both legs", dict(k=2.5), {"rule": "stop", "side": "both", "sigma": 2.5}),
         ("stop 2.5 sigma + 7-day cool-off", dict(k=2.5, cool_bars=42), {"rule": "stop", "side": "both", "sigma": 2.5, "cooloff_bars": 42}),
         ("stop 4 sigma + 7-day cool-off", dict(k=4.0, cool_bars=42), {"rule": "stop", "side": "both", "sigma": 4.0, "cooloff_bars": 42}))


def save():
    json.dump({"out": out, "checks": {k: bool(v) for k, v in checks.items()}}, open(os.path.join(DST, f"phase5_{PART}.json"), "w"), indent=1, default=str)


def measured(led):
    b = led.bars; return b[b["phase"] == "measure"]["net"].to_numpy()


def ann(nf):
    y = len(nf) / (6 * 365); eq = np.cumsum(nf)
    return {"net": round(nf.sum() / y * 100, 1), "sharpe": round(float(nf.mean() / nf.std() * np.sqrt(6 * 365)), 2),
            "maxdd": round(float((np.maximum.accumulate(eq) - eq).max() * 100), 1)}


def diff(a, b):
    return float(np.max(np.abs(a - b))) if len(a) == len(b) else None


def top5_strategy(uni, scores_id, risk=None):
    s = {"schema": "strategy/1", "name": "top-5 on model predictions", "bar": "4h", "universe": uni,
         "signal": {"type": "external", "scores_id": scores_id, "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]},
         "portfolio": {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": 18, "min_names": 15}}
    return dict(s, risk=risk) if risk else s


def reversal_strategy(uni, k, H):
    return {"schema": "strategy/1", "name": f"reversal k{k} H{H} top-5", "bar": "4h", "universe": uni,
            "signal": {"type": "expression", "expr": f"-sum(resid_lret2, {k}) / (sigma * sqrt({k}))",
                       "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]},
            "portfolio": {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": H, "min_names": 15}}


def put_scores(path, venue):
    z = np.load(path, allow_pickle=False); pre = "hl:perp:" if venue == "hyperliquid" else "binance:perp:"
    return SC.put(store, pd.DataFrame({"time": z["t"], "instrument": np.char.add(pre, z["sym"].astype(str)), "score": z["pred"]}))


def maker_spec(c, fb, eps_bps=5.0):
    return {"type": "maker", "offset_sigma": c, "through_bps": eps_bps, "fallback_after_bars": fb}


def maker_engine(pn, cx, Wt, H, a0, a1, ex, fee_m=2e-4, fallback=None, arrays=None):
    """The research maker simulation's conventions: 7.5 bps taker, fee_m maker, full book traded at a0, measured from a0+H."""
    A = arrays or {"close": pn["close"], "high": pn["high"], "low": pn["low"], "ret": cx.get("ret"), "funding": pn["funding"], "sigma": cx.get("sigma"), "Wt": Wt}
    n = len(pn.instruments)
    return simulate_event(A["Wt"], H, pn.times, pn.instruments, A["close"], A["high"], A["low"], A["ret"], A["funding"], A["sigma"], np.full(n, 7.5e-4), np.zeros(n),
                          a0 + H, a1, execution=ex, maker_fee=np.full(n, fee_m), lots_from=a0 - H + 1, trade_from=a0, fallback=fallback, close_missing=False)


def lookahead_fallback(c_off, eps, fb):
    """The discarded research version of the taker fallback: at the decision close it already knows whether the next
    bar will miss the limit, and trades now when that miss would be the fb-th."""
    def f(t, d, want, age, bars):
        c, sg = bars["close"][t], bars["sigma"][t]; nx = min(t + 1, len(bars["close"]) - 1)
        with np.errstate(invalid="ignore"):
            miss = np.where(d > 0, ~(bars["low"][nx] <= c * (1 - c_off * sg) * (1 - eps)), ~(bars["high"][nx] >= c * (1 + c_off * sg) * (1 + eps)))
        return want & (age + miss >= fb)
    return f


def stop_checks(name, RP, Fd, a0, a1, pn, ds, uni, sid, stored):
    import neutral as N, strat4 as T4, dd2, rebal as RB, blong as L
    z = np.load({"binance_2021_2024": "out/predL_bfresh.npz", "binance_2024_2026": "out/predL_bcont.npz"}.get(name, "out/predL_C_pooled.npz"), allow_pickle=False)
    Sg = N.bucket_demean(RP, L.to_wide(RP, z["t"], z["sym"], z["pred"]))
    r = {}
    for lab, kw, rule in STOPS:
        Wm, n = dd2.stopped_book(RP, Sg, a0, a1, **kw)
        ro, rnf, _ = T4.run(RP, Wm, 1, a0, a1, Fd)
        res = api.backtest(top5_strategy(uni, sid, [rule]), ds, EXEC, store, iso(RP.idx[a0 + 1]), iso(RP.idx[a1]) if a1 < len(RP.idx) else None, panel=pn)
        nf = measured(res["ledger"]); d = diff(nf, rnf)
        warm = ann(nf[RB.WARM - 1:])                                  # rows from a0+42: the dd2 measurement
        n_in = int(res["events"].query("kind == 'stop'")["time"].lt(pn.times[a1] if a1 < len(pn.times) else np.iinfo(np.int64).max).sum())
        st = stored[lab]
        r[lab] = {"bars": len(nf), "max_abs_diff_per_bar_net": d, "engine": res["engine"]["engine"], "stops": {"module": n_in, "research": n},
                  "module_from_a0+1": round(res["metrics"]["net"], 1), "research_from_a0+1": ro["net"],
                  "module_from_a0+42": warm, "stored_dd2": {k: st[k] for k in ("net", "sharpe", "maxdd")}}
        checks[f"stops_{name}_{lab}"] = (d is not None and d < 1e-12 and res["engine"]["engine"] == "event" and round(res["metrics"]["net"], 1) == ro["net"]
                                         and warm == {k: st[k] for k in ("net", "sharpe", "maxdd")})
        log(f"{name} {lab}: {json.dumps(r[lab])}")
    return r


def maker_checks(name, RP, Fd, a0, a1, pn, uni, sid, stored, stored_top5, buggy=None):
    import neutral as N, strat4 as T4, maker as MK
    r = {}
    H = 3; s = ST.load(reversal_strategy(uni, 1, H))
    cx = Context(pn, universe_mask(s, pn), cx_factor(name))
    Wt = ST.decisions(s, cx, store)
    tau = N.overlap(N.book_top5(RP, T4.reversal_signal(RP, 1)), H)
    variants = (("selected", dict(c=0.5), maker_spec(0.5, None), 2e-4), ("fallback_2", dict(c=0.5, fb_m=2), maker_spec(0.5, 2), 2e-4),
                ("eps0", dict(c=0.5, eps=0.0), maker_spec(0.5, None, 0.0), 2e-4), ("eps20", dict(c=0.5, eps=2e-3), maker_spec(0.5, None, 20.0), 2e-4),
                ("fee0", dict(c=0.5, fee_m=0.0), maker_spec(0.5, None), 0.0), ("taker_same_signal", dict(mode="taker"), {"type": "taker_flat"}, 0.0))
    for lab, kw, ex, fm in variants:
        ref, rnf, _ = MK.msim(RP, tau, a0, a1, H, Fd, **kw)
        led, x = maker_engine(pn, cx, Wt, H, a0, a1, ex, fee_m=fm)
        nf = measured(led); d = diff(nf, rnf); m = ann(nf)
        st = stored.get(lab) if stored else None
        r[f"reversal_{lab}"] = {"bars": len(nf), "max_abs_diff_per_bar_net": d, "module": m, "research": {k: ref[k] for k in ("net", "sharpe")},
                                "fill_share_maker": {"module": x["maker_fill_share"], "research": ref["fill_share_maker"]}, "stored_net": st["net"] if st else None}
        checks[f"maker_{name}_reversal_{lab}"] = d is not None and d < 1e-12 and m["net"] == ref["net"] and (st is None or m["net"] == st["net"])
        log(f"{name} maker {lab}: {json.dumps(r[f'reversal_{lab}'])}")
    if buggy is not None:                                       # informative: the lookahead variant against the discarded run's log
        led, x = maker_engine(pn, cx, Wt, H, a0, a1, maker_spec(0.5, 2), fallback=lookahead_fallback(0.5, 5e-4, 2))
        m = ann(measured(led)); r["lookahead_fallback_variant"] = {"module": dict(m, fill_share_maker=x["maker_fill_share"]), "discarded_run_log": buggy}
        checks["lookahead_variant_is_the_discarded_run"] = (m["net"], m["sharpe"], round(x["maker_fill_share"], 3)) == (buggy["net"], buggy["sharpe"], buggy["fill_share_maker"])
        log(f"{name} lookahead variant: {json.dumps(r['lookahead_fallback_variant'])}")
    del Wt, cx; gc.collect()
    if stored_top5 is not None:                                 # top-5 model book, maker c0.25 fallback 2 (valid.py test 6)
        import neutral as N, blong as L
        st5 = ST.load(top5_strategy(uni, sid)); cx = Context(pn, universe_mask(st5, pn), cx_factor(name)); Wt = ST.decisions(st5, cx, store)
        z = np.load({"binance_2024_2026": "out/predL_bcont.npz"}.get(name, "out/predL_C_pooled.npz"), allow_pickle=False)
        tau = N.overlap(N.book_top5(RP, N.bucket_demean(RP, L.to_wide(RP, z["t"], z["sym"], z["pred"]))), 18)
        for lab, kw, ex in (("taker", dict(mode="taker"), {"type": "taker_flat"}), ("c0.25_m2", dict(c=0.25, fb_m=2), maker_spec(0.25, 2)),
                            ("c0.25_m2_eps20", dict(c=0.25, fb_m=2, eps=2e-3), maker_spec(0.25, 2, 20.0))):
            ref, rnf, _ = MK.msim(RP, tau, a0, a1, 18, Fd, **kw)
            led, x = maker_engine(pn, cx, Wt, 18, a0, a1, ex)
            nf = measured(led); d = diff(nf, rnf); m = ann(nf); sn = stored_top5[lab]["net"]
            r[f"top5_{lab}"] = {"bars": len(nf), "max_abs_diff_per_bar_net": d, "module": m, "research_net": ref["net"], "stored_net": sn}
            checks[f"maker_{name}_top5_{lab}"] = d is not None and d < 1e-12 and m["net"] == ref["net"] == sn
            log(f"{name} top-5 maker {lab}: {json.dumps(r[f'top5_{lab}'])}")
    return r


def cx_factor(name):
    return "hl:perp:BTC" if name == "hyperliquid" else "binance:perp:BTCUSDT"


UNI_HL = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 7, "exclude": ["hl:perp:BTC"]}
UNI_BN = {"venue": "binance", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 30,
          "top_n_by_adv": 100, "exclude": ["binance:perp:BTCUSDT"]}
DD2 = json.load(open("out/results_dd2.json")); MAKER = json.load(open("out/results_maker.json")); MAKER5 = json.load(open("out/results_maker_top5.json"))

# ------------------------------------------------------------------------------------------------ Binance windows
if PART.startswith("binance"):
    import neutral as N, bpanel as B, blong as L
    W = B.load_binance()
    if PART == "binance_2021_2024":
        p0, p1, d0, d1, pred = L.F1_FROM - pd.Timedelta(days=45), L.F1_TO + pd.Timedelta(days=5), L.F1_FROM, L.F1_TO, "out/predL_bfresh.npz"
    else:
        z = np.load("out/predL_bcont.npz", allow_pickle=False); p1 = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        p0, d0, d1, pred = L.F1_TO - pd.Timedelta(days=45), L.F1_TO, None, "out/predL_bcont.npz"
    RP = N.extend(B.BPanel(W, p0, p1)); del W; gc.collect(); Fd = B.binance_funding(RP)
    a0 = int(RP.idx.get_indexer([d0])[0]); a1 = int(RP.idx.get_indexer([d1])[0]) if d1 is not None else len(RP.idx)
    ds = {"schema": "data/1", "snapshot": SNAP, "venue": "binance", "bar": "4h", "tables": ["bars", "funding"], "from": iso(RP.idx[0]), "to": iso(RP.idx[-1]),
          "factor": "binance:perp:BTCUSDT", "precision": "float32", "funding_time_round": "none"}
    pn = PP.build(store, ds); assert np.array_equal(pn.times, RP.idx.as_unit("ns").asi8)
    sid = put_scores(pred, "binance")
    out["stops"] = stop_checks(PART, RP, Fd, a0, a1, pn, ds, UNI_BN, sid, DD2[PART])
    gc.collect()
    if PART == "binance_2021_2024":
        g = MAKER["binance_2021_2024"]["dev_grid"]
        stored = {"selected": g["k1_H3_top5_c0.5_fbnone"], "fallback_2": g["k1_H3_top5_c0.5_fb2"], "taker_same_signal": g["k1_H3_top5_taker"]}
        buggy = {"net": 279.7, "sharpe": 8.52, "fill_share_maker": 0.456, "source": "out/maker_buggy_fallback.log, k1_H3_top5_c0.5_fb2"}
        out["maker"] = maker_checks(PART, RP, Fd, a0, a1, pn, UNI_BN, sid, stored, None, buggy=buggy)
    else:
        out["maker"] = maker_checks(PART, RP, Fd, a0, a1, pn, UNI_BN, sid, MAKER[PART], MAKER5[PART])
    save(); sys.exit(0)

# ------------------------------------------------------------------------------------------------ Hyperliquid
if PART == "hyperliquid":
    import study as S, neutral as N, strat4 as T4, blong as L
    RP = N.extend(S.Panel("native", "4h")); T = len(RP.idx); a0 = np.nonzero(RP.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * RP.bpd; a1 = T
    Fd, _ = N.load_funding(RP)
    ds = json.load(open(os.path.join(ROOT, "specs", "data", "hl_4h_research.json")))
    pn = PP.build(store, ds); assert np.array_equal(pn.times, RP.idx.as_unit("ns").asi8)
    sid = put_scores("out/predL_C_pooled.npz", "hyperliquid")
    name = "hyperliquid_2025_2026"
    out["stops"] = stop_checks(name, RP, Fd, a0, a1, pn, ds, UNI_HL, sid, DD2[name])
    out["maker"] = maker_checks("hyperliquid", RP, Fd, a0, a1, pn, UNI_HL, sid, MAKER[name], MAKER5[name])
    # event engine = vectorized engine without path rules (top-5 book, from a0+H as in T4.run)
    s = top5_strategy(UNI_HL, sid); frm = iso(RP.idx[a0 + 18])
    v = api.backtest(s, ds, EXEC, store, frm, None, panel=pn, engine="vector"); e = api.backtest(s, ds, EXEC, store, frm, None, panel=pn, engine="event")
    cols = ["gross", "fees", "slippage", "funding", "net", "gross_exposure", "net_exposure", "turnover"]
    dv = float(np.nanmax(np.abs(v["ledger"].bars[cols].to_numpy() - e["ledger"].bars[cols].to_numpy())))
    zc = np.load("out/predL_C_pooled.npz", allow_pickle=False)
    ro, rnf, _ = T4.run(RP, N.book_top5(RP, N.bucket_demean(RP, L.to_wide(RP, zc["t"], zc["sym"], zc["pred"]))), 18, a0, a1, Fd)
    out["vector"] = {"bars": len(v["ledger"].bars), "max_abs_diff_per_bar": dv, "net": {"vector": round(v["metrics"]["net"], 1), "event": round(e["metrics"]["net"], 1), "research": ro["net"]},
                     "event_vs_research_per_bar": diff(measured(e["ledger"]), rnf)}
    checks["vector_equals_event"] = dv < 1e-12 and out["vector"]["event_vs_research_per_bar"] < 1e-12 and round(e["metrics"]["net"], 1) == ro["net"] == 98.6
    log(f"vector: {json.dumps(out['vector'])}")
    # poison: the maker engine with fallback 2, and the lookahead variant of the fallback
    s = ST.load(reversal_strategy(UNI_HL, 1, 3)); cx = Context(pn, universe_mask(s, pn), "hl:perp:BTC"); Wt = ST.decisions(s, cx, store)
    A = {"close": pn["close"], "high": pn["high"], "low": pn["low"], "ret": cx.get("ret"), "funding": pn["funding"], "sigma": cx.get("sigma"), "Wt": Wt}
    out["poison"] = {}
    for cut in (a0 + 300, a0 + 1500, a1 - 300):
        Z = poison(A, cut, np.random.default_rng(cut)); row = {}
        for lab, fbk in (("engine", None), ("lookahead_fallback", lookahead_fallback(0.5, 5e-4, 2))):
            x, _ = maker_engine(pn, cx, Wt, 3, a0, a1, maker_spec(0.5, 2), fallback=fbk, arrays=A)
            y, _ = maker_engine(pn, cx, Wt, 3, a0, a1, maker_spec(0.5, 2), fallback=fbk, arrays=Z)
            row[lab] = {"before_cut": first_difference(x, y, int(pn.times[cut])) or "identical", "after_cut_changed": first_difference(x, y, int(pn.times[-1])) is not None}
        out["poison"][iso(RP.idx[cut])] = row
        checks[f"poison_engine_{cut}"] = row["engine"]["before_cut"] == "identical" and row["engine"]["after_cut_changed"]
        checks[f"poison_catches_lookahead_{cut}"] = row["lookahead_fallback"]["before_cut"] != "identical"
    log(f"poison: {json.dumps(out['poison'])}")
    save(); sys.exit(0)

# ------------------------------------------------------------------------------------------------ speed
if PART == "speed":
    rng = np.random.default_rng(0); T, N_ = 5 * 365 * 6, 100
    times = (pd.Timestamp("2021-01-01", tz="UTC").value + np.arange(T) * 4 * 3600 * 10**9).astype(np.int64)
    ins = [f"x:perp:C{i:03d}" for i in range(N_)]
    r = rng.normal(0, 0.02, (T, N_)); close = 100 * np.exp(np.cumsum(r, axis=0))
    high = close * np.exp(np.abs(rng.normal(0, 0.01, (T, N_)))); low = close * np.exp(-np.abs(rng.normal(0, 0.01, (T, N_))))
    ret = pd.DataFrame(close).pct_change(fill_method=None).to_numpy(); fund = rng.normal(0, 1e-4, (T, N_)); sig = np.full((T, N_), 0.02)
    score = rng.normal(size=(T, N_)); o = np.argsort(score, axis=1); Wt = np.zeros((T, N_))
    np.put_along_axis(Wt, o[:, -5:], 0.1, axis=1); np.put_along_axis(Wt, o[:, :5], -0.1, axis=1)

    def rebook(t, banned):
        oo = np.argsort(score[t]); bl = {i for i, s in banned if s > 0}; bs = {i for i, s in banned if s < 0}
        lo = [i for i in oo[::-1] if i not in bl][:5]; sh = [i for i in oo if i not in bs and i not in lo][:5]
        row = np.zeros(N_); row[lo] = 0.1; row[sh] = -0.1; return row
    from bt.engine.event import parse_rules
    rules = parse_rules([{"rule": "stop", "side": "both", "sigma": 2.5, "cooloff_bars": 42}, {"rule": "vol_target", "annual_vol": 0.2}], 18)
    res = {}
    for lab, ex in (("taker_stops", {"type": "taker_flat"}), ("maker_stops", maker_spec(0.25, 2))):
        t0 = time.time()
        led, x = simulate_event(Wt, 18, times, ins, close, high, low, ret, fund, sig, np.full(N_, 4.5e-4), np.full(N_, 3e-4), 100, T, rules=rules, rebook=rebook,
                                execution=ex, maker_fee=np.full(N_, 1.5e-4))
        res[lab] = {"seconds": round(time.time() - t0, 1), "bars": T, "instruments": N_, "stops": x["stops"], "maker_fill_share": x["maker_fill_share"]}
        checks[f"speed_{lab}"] = res[lab]["seconds"] < 120
    out["speed"] = res; log(json.dumps(res))
    save(); sys.exit(0)
raise SystemExit(f"unknown part {PART!r}; parts: {', '.join(PARTS)}")
