"""Model design round 4: supply inputs (token unlocks) and a Binance delisting filter (round4_protocol.json, frozen
before any run). Usage: round4.py pilots/council_tf_11.json bn|hl filter|supply|compare OUT_DIR
filter: the baseline (its cached predictions) and the filtered book; supply: the model with four unlock inputs."""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import features as F
import improve2 as I2
import binance as BN
import run as R1
from pilot.loop import Pilot
from bt import api, train as TR
from bt.data import panel as PN, snapshot as SN
from bt.data.store import Store

NEED_T = 1.96; KEYS = R1.KEYS; DAY = 86400 * 10**9
SUPPLY = [["unl_size_14d", "unlock_size", {"days": 14}], ["unl_size_30d", "unlock_size", {"days": 30}],
          ["unl_days", "unlock_days", {"min_size": 0.01}], ["unl_past_30d", "expr", {"expr": "delay(unlock_size(days=30), 180)"}]]
NOTICE = ("spot_delist_token", "perp_delist", "monitoring_add"); NOTICE_DAYS = 30


def config(cfg_path, which, unlocks):
    c = R1.bn_config(cfg_path) if which == "bn" else dict(I2.config(cfg_path, "hl"))
    c["name"] = c["campaign"] = f"model-design-4-{which}"; c["out"] = f"~/algopipe-runs/pilots/model-design-4-{which}"
    if unlocks:
        for k, d in c["data"].items():
            if "funding" in d.get("tables", []) and "unlocks" not in d["tables"]:
                d["tables"] = list(d["tables"]) + ["unlocks"]
    return c


def baseline(P, which):
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    if which == "bn":
        ref["universe"] = dict(ref["universe"], venue="binance")
    P.refit = dict(P.refit, seeds=R1.SEEDS)
    return I2.variant(ref, "c5_netfund_stop", {})


def record(which, name, o):
    m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; d = I2.daily(b)
    r = {"set": which, "variant": name, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
         "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "by_year": F.by_year(b),
         "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
    if which == "bn":
        r["design_period"] = BN.window(b, BN.START, BN.SPLIT); r["after_design"] = BN.window(b, BN.SPLIT, F.END)
    return r


def notice_mask(store_root, snapshot_id, times, instruments):
    """True where a coin is under a Binance delisting or monitoring notice: from its publication (when it became known)
    until NOTICE_DAYS later. Also the list of notices read."""
    st = Store(store_root); man = SN.load(st, snapshot_id)
    df, _ = PN._read(st, man, ["ext_bn_announce"], "ext", None, None, False, key=("time", "instrument", "field"))
    df = df[df["field"].isin(NOTICE) & (df["value"] > 0)]
    sym = PN._symbols(st, man); sym = dict(zip(sym["instrument"], sym["asset"])); a2j = {}
    for j, i in enumerate(instruments):
        a2j.setdefault(PN.asset_of(i, sym).upper(), []).append(j)
    T = np.asarray(times, np.int64); m = np.zeros((len(T), len(instruments)), bool); used = []
    for a, t in zip(df["instrument"].astype(str).str.upper(), df["avail_time"].astype(np.int64)):
        js = a2j.get(a)
        if not js:
            continue
        k = (T >= t) & (T < t + NOTICE_DAYS * DAY)
        if k.any():
            m[np.ix_(k, js)] = True; used.append((a, int(t)))
    return m, sorted(set(used))


def run_filter(cfg_path, which, out_dir):
    cfg = config(cfg_path, which, False); P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = P.ml_fill(baseline(P, which)); sig = np.asarray(P.ml_signal(base), float)
    pn = P.sess.panel(P.dk); mv = pn.main_view() if hasattr(pn, "main_view") else pn
    mask, used = notice_mask(P.store.root, P.datas[P.dk]["snapshot"], mv.times, list(mv.instruments))
    uni = P.sess.context(P.dk, {"universe": {k: v for k, v in base["universe"].items() if k not in ("venue", "kind")}}).universe
    meas = (np.asarray(mv.times) >= pd.Timestamp(R1.W0[which]).value) & (np.asarray(mv.times) < pd.Timestamp(F.END).value)
    out = {}
    for name, sg in (("base", sig), ("delist_filter", np.where(mask, np.nan, sig))):
        o = api.backtest(base, P.datas[P.dk], P.ex, P.store, R1.W0[which], F.END, panel=pn, signal=sg); r = record(which, name, o)
        if name == "base":
            pos = o["ledger"].positions; pos = pos[pos["weight"] != 0]
            ti = pd.Index(np.asarray(mv.times, np.int64)).get_indexer(np.asarray(pos["time"], np.int64)); ci = pd.Index(list(mv.instruments)).get_indexer(pos["instrument"].astype(str))
            ok = (ti >= 0) & (ci >= 0) & meas[np.clip(ti, 0, None)]; held = mask[ti[ok], ci[ok]]
            r["diag"] = {"notices_read": len(used), "universe_coin_bars_under_notice": int((mask & uni & meas[:, None]).sum()), "universe_coin_bars": int((uni & meas[:, None]).sum()),
                         "baseline_position_bars": int(ok.sum()), "of_which_under_notice": int(held.sum()),
                         "coins_held_under_notice": sorted({str(c).split(":")[-1] for c in np.asarray(pos["instrument"].astype(str))[ok][held]})}
            print("diag", r["diag"], flush=True)
        json.dump(r, open(os.path.join(out_dir, f"{which}_{name}.json"), "w")); out[name] = r; print(which, name, {k: r[k] for k in KEYS}, flush=True)
    print("SET DONE", which, "filter", flush=True)


def run_supply(cfg_path, which, out_dir):
    cfg = config(cfg_path, which, True); P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    s = baseline(P, which); ms = s["signal"]["model_spec"]; ms["features"] = dict(ms["features"], columns=[list(c) for c in SUPPLY])
    s = P.ml_fill(s); cols = s["signal"]["model_spec"]["features"]["columns"]; names = [c[0] for c in cols]; new = [names.index(c[0]) for c in SUPPLY]
    print("columns", len(cols), "new at", new, flush=True)
    uni_spec = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}; cx = P.sess.context(P.dk, {"universe": uni_spec})
    t = np.asarray(cx.panel.times); meas = (t >= pd.Timestamp(R1.W0[which]).value) & (t < pd.Timestamp(F.END).value); u = cx.universe & meas[:, None]
    v30 = np.asarray(TR.values(cx, "unlock_size", {"days": 30}), float)
    diag = {"universe_coin_bars": int(u.sum()), "with_documented_schedule": round(float(np.isfinite(v30[u]).mean()), 3), "with_1pct_or_more_due_in_30d": round(float((v30[u] >= 0.01).mean()), 4)}
    print("coverage", diag, flush=True); del cx, v30; P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()
    sig = np.asarray(P.ml_signal(s), float)
    try:
        import lightgbm as lgb
        from bt.validation import prediction_path
        pc = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas))); fit = [b["fit"] for b in pc["blocks"] if b.get("fit")][-1]
        d = os.path.join(P.store.root, "models", "fits", fit); g = sum(lgb.Booster(model_file=os.path.join(d, f)).feature_importance("gain") for f in sorted(os.listdir(d)) if f.endswith(".txt"))
        diag["last_fit_gain_share_of_new_inputs"] = round(float(g[new].sum() / g.sum()), 4)
        diag["last_fit_gain_share_each"] = {names[k]: round(float(g[k] / g.sum()), 4) for k in new}
    except Exception as e:                                                    # noqa: BLE001 - a diagnostic only
        diag["importance_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    o = api.backtest(s, P.datas[P.dk], P.ex, P.store, R1.W0[which], F.END, panel=P.sess.panel(P.dk), signal=sig); r = record(which, "supply", o); r["diag"] = diag
    json.dump(r, open(os.path.join(out_dir, f"{which}_supply.json"), "w")); print(which, "supply", {k: r[k] for k in KEYS}, diag, flush=True)
    print("SET DONE", which, "supply", flush=True)


def compare(out_dir):
    load = lambda w, n: json.load(open(os.path.join(out_dir, f"{w}_{n}.json"))) if os.path.exists(os.path.join(out_dir, f"{w}_{n}.json")) else None
    base = {w: load(w, "base") for w in ("bn", "hl")}
    res = {"rule": f"Binance: net higher and paired t >= {NEED_T}; Hyperliquid: net not lower", "base": {w: ({k: b[k] for k in KEYS} if b else None) for w, b in base.items()}, "candidates": {}, "adopted": []}
    for n in ("supply", "delist_filter"):
        row = {}; ok = True
        for w in ("bn", "hl"):
            v, b = load(w, n), base[w]
            if not v or not b:
                row[w] = {"error": "not run"}; ok = False; continue
            dd = (pd.Series(v["daily_net"], index=v["days"]) - pd.Series(b["daily_net"], index=b["days"])).dropna(); pt = float(dd.mean() / dd.std() * np.sqrt(len(dd))) if dd.std() > 0 else 0.0
            row[w] = {**{k: v[k] for k in KEYS}, "diff_pct_yr": round(float(dd.mean()) * 365 * 100, 1), "paired_t": round(pt, 2), "diag": v.get("diag") or b.get("diag")}
            ok = ok and ((v["net"] > b["net"] and pt >= NEED_T) if w == "bn" else v["net"] >= b["net"])
        row["adopted"] = bool(ok); res["candidates"][n] = row
        if ok:
            res["adopted"].append(n)
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cfg, which, mode, out = sys.argv[1:5]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if mode == "compare" else run_filter(cfg, which, out) if mode == "filter" else run_supply(cfg, which, out)
