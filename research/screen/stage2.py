"""IC screen, stage 2 (stage2_protocol.json, frozen before any of this ran): the members, their side predictions, the
composite book and the blend with the ranking model. Modes:
  members CFG SCREEN_DIR       members from judge.json; first-round members get a mechanism and a condition from Opus
                               -> SCREEN_DIR/stage2/members.json
  side CFG SCREEN_DIR PASS     side check and each member's signed rank, for one pass (acct, cnet, cflow, rest)
                               -> stage2/side_PASS.json, stage2/ranks/<name>.npy
  book CFG SCREEN_DIR          duplicates, clusters, the composite; S2 variants and the walk-forward choice; S3 blend
                               against the baseline -> stage2/books.json"""
import copy, glob, json, os, re, sys, time, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import screen as S

warnings.simplefilter("ignore", RuntimeWarning)
P2 = json.load(open(os.path.join(HERE, "stage2_protocol.json")))
W2 = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in P2["windows"].items()}
HEAVY = {"hl_acct": "acct", "hl_aflow": "acct", "hl_conc": "acct", "hl_cnet": "cnet", "hl_cflow": "cflow"}
DAY = 86400 * 10**9
log = S.log

COND = """For each input below (a formula over Hyperliquid perpetuals data, 4-hour bars, the 100 most traded coins), you are given its horizon and the sign of its PARTIAL IC: its rank correlation across coins with the coin's next 1-day or 3-day return after BTC and alt-index betas, net of funding, volatility-scaled and demeaned within volatility buckets, after removing what a ranking model on price, volume and taker-flow inputs already predicts. Window: 25 Nov 2025 to 25 Nov 2026.

For each input write (1) its mechanism in two sentences: who is forced or biased into the trade, who takes the other side, and why the effect lasts days; and (2) a condition, a formula that is true or false per coin and bar, under which the effect should be STRONGER if that mechanism is right. The condition will be checked: the partial IC among the coins meeting it against the rest, so it must split the coins (not hold for all or none), and it must follow from the mechanism, not from the numbers.

ANSWER with one JSON object {{"inputs": [{{"name": "<as given>", "mechanism": "<two sentences>", "stronger_where": "<condition formula>"}}]}}.

THE INPUTS (name | formula | horizon | partial IC sign, mean, t):
{inputs}

EXTERNAL TABLES (ext(name='<table>', field='<field>')):
{ext_tables}

{reference}"""


def pass_of(m):
    t = S.tables_for([{"expr": m["expr"] + " " + (m.get("stronger_where") or "")}])
    h = {HEAVY[x[4:]] for x in t if x.startswith("ext:") and x[4:] in HEAVY}
    return next(iter(h)) if len(h) == 1 else ("rest" if not h else "mixed")


def members(cfg_path, sdir):
    from bt.strategy import expr as EX
    j = json.load(open(os.path.join(sdir, "judge.json"))); cand = {}
    for r in j["passes"]:
        be = (r.get("book") or {}).get("breakeven_bps")
        if r["h"] in (6, 18) and ((be is not None and be >= 13) or (r["h"] == 18 and be is None)):
            if r["name"] not in cand or abs(r["pic"]["t"]) > abs(cand[r["name"]]["pic"]["t"]):
                cand[r["name"]] = r
    props = {}
    for f in glob.glob(os.path.join(sdir, "*", "proposals.json")):
        props.update({p["name"]: p for p in json.load(open(f))["proposals"]})
    out = []
    for k, r in sorted(cand.items(), key=lambda kv: -abs(kv[1]["pic"]["t"])):
        p = props.get(k)
        out.append({"name": k, "expr": r["expr"], "h": r["h"], "sign": 1 if r["pic"]["main"] > 0 else -1, "round": r["round"], "pic": r["pic"], "ic_t": r["ic"]["t"],
                    "book": r.get("book"), "mechanism": (p or {}).get("why"), "stronger_where": (p or {}).get("stronger_where"), "condition_by": (p or {}).get("member")})
    need = [m for m in out if not m["stronger_where"]]
    if need:
        sys.path.insert(0, HERE); import propose as PR
        from pilot import catalog as C, llm
        from pilot.loop import load_config
        cfg = load_config(cfg_path); ref = C.reference(None); ref = ref[ref.find("Formula language"):ref.find("\n\nPortfolio (")]
        hz = {6: "1 day", 18: "3 days"}
        lines = "\n".join(f"{m['name']} | {m['expr']} | {hz[m['h']]} | {'+' if m['sign'] > 0 else '-'}, {m['pic']['main']:+.4f}, t {m['pic']['t']:+.2f}" for m in need)
        system = COND.format(inputs=lines, ext_tables=PR.ext_text(os.path.expanduser(cfg["store"])), reference=ref)
        cl = llm.Client(dict(PR.MEMBERS[2], key_file=cfg["model"]["key_file"]))       # Claude Opus 5.5
        r = cl.chat(system, "Give the mechanism and the condition for every input.")
        open(os.path.join(sdir, "stage2", "conditions_opus.txt"), "w").write(r["text"]); log(f"conditions: ${r['cost']:.2f}")
        got = {a["name"]: a for a in PR.parse_answer(r["text"]) if isinstance(a, dict) and a.get("name")}
        for m in need:
            a = got.get(m["name"]) or {}
            m["mechanism"], m["stronger_where"], m["condition_by"] = a.get("mechanism"), a.get("stronger_where"), "opus (stage 2)"
    for m in out:
        if m["stronger_where"]:
            try:
                EX.parse(m["stronger_where"], 6)
            except Exception as e:                                            # noqa: BLE001
                m["condition_error"] = str(e)[:200]; m["stronger_where"] = None
        m["pass"] = pass_of(m)
        if m["pass"] == "mixed":                                              # one pass loads one account table (memory)
            m["condition_error"] = "the condition reads a different account table than the input"; m["stronger_where"] = None; m["pass"] = pass_of(m)
    json.dump(out, open(os.path.join(sdir, "stage2", "members.json"), "w"), indent=1)
    log(f"MEMBERS {len(out)}: " + ", ".join(f"{m['name']}({m['h']},{m['pass']})" for m in out))


def side(cfg_path, sdir, which):
    from bt import labels as LB, train as TR
    from bt.strategy import expr as EX
    ms = [m for m in json.load(open(os.path.join(sdir, "stage2", "members.json"))) if m["pass"] == which]
    rd = os.path.join(sdir, "stage2", "ranks"); os.makedirs(rd, exist_ok=True); res = []
    if ms:
        tables = S.tables_for([{"expr": m["expr"] + " " + (m["stronger_where"] or "")} for m in ms]); log("tables", tables)
        cx = S.context(cfg_path, tables); pn = cx.panel; times = np.asarray(pn.times, np.int64); uni = np.asarray(cx.universe, bool)
        for f, p in (("sigma", {}), ("lret", {}), ("beta_factor", {}), ("vol_bucket", {"n": 5}), ("dollar_volume", {})):
            cx.get(f, **p)
        Y = {h: np.asarray(LB.compute(cx, {**S.PROT["label"], "bars": h}), float) for h in sorted({m["h"] for m in ms})}
        z = np.load(os.path.join(sdir, "model.npz"))
        ti = pd.Index(z["times"]).get_indexer(times); ii = pd.Index(z["insts"]).get_indexer([str(i) for i in pn.instruments])
        mdl = np.full(uni.shape, np.nan); r_ok, c_ok = np.flatnonzero(ti >= 0), np.flatnonzero(ii >= 0)
        mdl[np.ix_(r_ok, c_ok)] = z["sig"][np.ix_(ti[r_ok], ii[c_ok])]
        np.save(os.path.join(rd, "times.npy"), times); np.save(os.path.join(rd, "uni.npy"), uni)
        np.save(os.path.join(rd, "insts.npy"), np.asarray([str(i) for i in pn.instruments]))
        main = (times >= W2["main"][0]) & (times < W2["main"][1]); base_keys = set(cx.cache)
        for m in ms:
            r = {"name": m["name"]}
            try:
                x = np.asarray(TR.values(cx, "expr", {"expr": m["expr"]}), float).copy(); x[~np.isfinite(x)] = np.nan
                ok = uni & np.isfinite(x)
                rk = pd.DataFrame(np.where(ok, x, np.nan)).rank(axis=1, pct=True).to_numpy() - 0.5
                np.save(os.path.join(rd, f"{m['name']}.npy"), (m["sign"] * rk).astype(np.float32))
                if not m["stronger_where"]:
                    r["side"] = "unmeasured (no condition)"
                else:
                    c = EX.truth(np.asarray(TR.values(cx, "expr", {"expr": m["stronger_where"]}), float))
                    y = Y[m["h"]]
                    pin = S.pic_series(x, y, mdl, uni & c, min_coins=10); pout = S.pic_series(x, y, mdl, uni & ~c, min_coins=10)
                    both = np.isfinite(pin) & np.isfinite(pout) & main
                    r["share_inside"] = round(float(c[uni & main[:, None]].mean()), 3); r["bars"] = int(both.sum())
                    if both.sum() < 60:
                        r["side"] = "unmeasured"
                    else:
                        d = m["sign"] * (pin - pout); t = S.nw_t(d[both], 2 * m["h"] + 6)
                        im, om = float(np.mean(pin[both])), float(np.mean(pout[both]))
                        holds = m["sign"] * im > 0 and abs(im) > abs(om) and t is not None and t >= 1.0
                        r.update(side="holds" if holds else "fails", inside=round(im, 4), outside=round(om, 4), t=t)
            except Exception as e:                                            # noqa: BLE001
                r["side"] = "error"; r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            log(json.dumps(r)); res.append(r)
            for q in [q for q in cx.cache if q not in base_keys]:
                del cx.cache[q]
    json.dump(res, open(os.path.join(sdir, "stage2", f"side_{which}.json"), "w"), indent=1)
    log(f"SIDE DONE {which}: {len(res)} members")


def clusters(names, C, cut):
    """Average linkage on |correlation|: merge while the two closest clusters correlate at `cut` or more."""
    cl = [[i] for i in range(len(names))]
    while len(cl) > 1:
        best, pair = -1.0, None
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                v = float(np.mean([abs(C[i, j]) for i in cl[a] for j in cl[b]]))
                if v > best:
                    best, pair = v, (a, b)
        if best < cut:
            break
        a, b = pair; cl[a] = cl[a] + cl[b]; del cl[b]
    return [[names[i] for i in c] for c in cl]


def stats(d, w):
    a, b = W2[w]; t = pd.to_datetime(d.index).values.astype("datetime64[ns]").astype(np.int64); x = d[(t >= a) & (t < b)]
    if len(x) < 20:
        return None
    cum = x.cumsum(); dd = float((cum.cummax() - cum).max())
    return {"net": round(float(x.mean()) * 365 * 100, 1), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if x.std() > 0 else None,
            "maxdd": round(dd * 100, 1), "days": int(len(x))}


def walk(daily: dict) -> pd.Series:
    """At each month's start, the variant with the best t of daily net over the trailing 182 days (60 or more) trades the month."""
    df = pd.DataFrame(daily).sort_index(); idx = pd.to_datetime(df.index); out = []; picks = {}
    for m in pd.period_range(idx.min(), idx.max(), freq="M"):
        m0 = m.start_time; past = df[(idx >= m0 - pd.Timedelta(days=182)) & (idx < m0)]
        if len(past) < 60:
            continue
        tt = {k: (v.mean() / v.std() * np.sqrt(len(v)) if v.std() > 0 else -np.inf) for k, v in past.items()}
        k = max(tt, key=tt.get); picks[str(m)] = k
        out.append(df[k][(idx >= m0) & (idx < m.end_time)])
    s = pd.concat(out) if out else pd.Series(dtype=float); s.attrs["picks"] = picks
    return s


def book(cfg_path, sdir):
    sys.path[:0] = [os.path.join(HERE, "..", "modelc"), os.path.join(HERE, "..", "design")]
    import improve2 as I2, run as R1
    from pilot.loop import Pilot
    from bt import api
    st2 = os.path.join(sdir, "stage2"); rd = os.path.join(st2, "ranks")
    ms = {m["name"]: m for m in json.load(open(os.path.join(st2, "members.json")))}
    side_res = {}
    for f in glob.glob(os.path.join(st2, "side_*.json")):
        side_res.update({r["name"]: r for r in json.load(open(f))})
    kept = [n for n in ms if side_res.get(n, {}).get("side") in ("holds", "unmeasured", "unmeasured (no condition)")]
    dropped = {n: side_res.get(n, {}).get("side", "not run") for n in ms if n not in kept}
    times = np.load(os.path.join(rd, "times.npy")); uni = np.load(os.path.join(rd, "uni.npy")); insts = np.load(os.path.join(rd, "insts.npy"))
    main = (times >= W2["main"][0]) & (times < W2["main"][1]); um = uni & main[:, None]
    R = {n: np.load(os.path.join(rd, f"{n}.npy")).astype(float) for n in kept}
    V = np.vstack([np.nan_to_num(R[n][um]) for n in kept]); C = np.corrcoef(V)
    order = sorted(kept, key=lambda n: -abs(ms[n]["pic"]["t"])); keep2, dup = [], {}
    for n in order:
        hit = next((k for k in keep2 if abs(C[kept.index(n), kept.index(k)]) >= 0.98), None)
        (dup.__setitem__(n, hit) if hit else keep2.append(n))
    idx = [kept.index(n) for n in keep2]; CL = clusters(keep2, C[np.ix_(idx, idx)], 0.5)
    comp = np.mean([np.mean([np.where(uni, np.nan_to_num(R[n]), np.nan) for n in c], axis=0) for c in CL], axis=0)
    log("kept", len(keep2), "dropped", dropped, "duplicates", dup); log("clusters", CL)

    c = dict(I2.config(cfg_path, "hl")); c["name"] = c["campaign"] = "screen-stage2"; c["out"] = "~/algopipe-runs/pilots/screen-stage2"
    P = Pilot(c, None, log=log); P.use("4h"); ref = json.load(open("specs/strategies/ref_modelC_top5_council.json")); P.refit = dict(P.refit, seeds=R1.SEEDS)
    base = P.ml_fill(I2.variant(ref, "c5_netfund_stop", {})); msig = np.asarray(P.ml_signal(base), float)
    pn = P.sess.panel(P.dk); mv = pn.main_view() if hasattr(pn, "main_view") else pn
    ti = pd.Index(times).get_indexer(np.asarray(mv.times, np.int64)); ii = pd.Index(insts).get_indexer([str(i) for i in mv.instruments])
    cb = np.full(mv.shape, np.nan); r_ok, c_ok = np.flatnonzero(ti >= 0), np.flatnonzero(ii >= 0); cb[np.ix_(r_ok, c_ok)] = comp[np.ix_(ti[r_ok], ii[c_ok])]
    cx = P.sess.context(P.dk, {"universe": {k: v for k, v in base["universe"].items() if k not in ("venue", "kind")}}); ub = np.asarray(cx.universe, bool)
    log("composite on", round(float(np.isfinite(cb[ub]).mean()), 3), "of the backtest's universe coin-bars")
    FRM = P2["windows"]["before"][0]; END = P2["windows"]["main"][1]

    def daily(spec, sig):
        o = api.backtest(spec, P.datas[P.dk], P.ex, P.store, FRM, END, panel=pn, signal=sig); b = o["ledger"].bars; b = b[b["phase"] == "measure"]
        return I2.daily(b)["net"]
    res = {"members": len(ms), "kept": keep2, "dropped_by_side": dropped, "duplicates": dup, "clusters": CL, "side": side_res}
    base_d = daily(base, msig); res["baseline"] = {w: stats(base_d, w) for w in W2}; log("baseline", res["baseline"])
    var = {}
    for N in (5, 10):
        for H in (6, 18):
            s = copy.deepcopy(base); s["portfolio"] = dict(s["portfolio"], n_long=N, n_short=N, hold_bars=H); s["name"] = f"composite N{N} H{H}"
            var[f"N{N}_H{H}"] = daily(s, cb); log(f"S2 N{N} H{H}", {w: stats(var[f"N{N}_H{H}"], w) for w in W2})
    wf = walk(var); res["S2"] = {"variants": {k: {w: stats(v, w) for w in W2} for k, v in var.items()}, "walk_forward": {w: stats(wf, w) for w in W2},
                                 "picks": wf.attrs["picks"]}
    rk = lambda a: pd.DataFrame(np.where(ub & np.isfinite(a), a, np.nan)).rank(axis=1, pct=True).to_numpy() - 0.5
    blend = rk(msig) + np.nan_to_num(rk(cb)); blend = np.where(ub & np.isfinite(msig), blend, np.nan)
    bl_d = daily(base, blend); dd = (bl_d - base_d).dropna()
    res["S3"] = {w: stats(bl_d, w) for w in W2}
    res["S3_vs_baseline"] = {}
    for w in W2:
        a, b = W2[w]; t = pd.to_datetime(dd.index).values.astype("datetime64[ns]").astype(np.int64); x = dd[(t >= a) & (t < b)]
        res["S3_vs_baseline"][w] = {"diff_pct_yr": round(float(x.mean()) * 365 * 100, 1), "paired_t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if x.std() > 0 else None}
    s2, s3 = res["S2"]["walk_forward"], res["S3_vs_baseline"]
    res["S2_candidate"] = bool(s2["main"] and s2["main"]["net"] > 0 and (s2["main"]["t"] or 0) >= 2 and s2["last6"] and s2["last6"]["net"] > 0 and s2["before"] and s2["before"]["net"] > 0)
    res["S3_candidate"] = bool((s3["main"]["paired_t"] or 0) >= 2 and s3["main"]["diff_pct_yr"] > 0 and s3["before"]["diff_pct_yr"] >= 0)
    res["daily"] = {"baseline": {str(k)[:10]: float(v) for k, v in base_d.items()}, "S2_walk": {str(k)[:10]: float(v) for k, v in wf.items()},
                    "S3": {str(k)[:10]: float(v) for k, v in bl_d.items()}, **{f"S2_{k}": {str(a)[:10]: float(b) for a, b in v.items()} for k, v in var.items()}}
    json.dump(res, open(os.path.join(st2, "books.json"), "w"), indent=1)
    log("S2 walk-forward", res["S2"]["walk_forward"], "picks", res["S2"]["picks"]); log("S3", res["S3"], "vs baseline", res["S3_vs_baseline"])
    log("BOOKS DONE", "S2 candidate" if res["S2_candidate"] else "S2 not a candidate", "|", "S3 candidate" if res["S3_candidate"] else "S3 not a candidate")


if __name__ == "__main__":
    mode, cfg, sd = sys.argv[1], sys.argv[2], os.path.expanduser(sys.argv[3]); os.makedirs(os.path.join(sd, "stage2"), exist_ok=True)
    members(cfg, sd) if mode == "members" else side(cfg, sd, sys.argv[4]) if mode == "side" else book(cfg, sd)
