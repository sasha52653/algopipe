"""Model C round 4: the pieces that came out ahead in rounds 2-3 together (k1_combined), judged against the recipe of the
paper book top5_stop (ref_stop); rules in improve4_protocol.json (frozen before any run).
Usage: improve4.py pilots/council_tf_11.json hl|bn|compare OUT_DIR [NAMES]"""
import gc, json, os, sys
import numpy as np, pandas as pd
import features as F
import improve2 as I2
import improve3 as I3
from pilot.loop import Pilot
from bt import api

ORDER = ("base", "ref_stop", "r4_voltarget", "x_c5_seeds16", "k1_combined")
SIXTEEN = ("x_c5_seeds16", "k1_combined")
STOP = {"rule": "stop", "side": "short", "sigma": 2.5, "horizon_bars": 18, "check": "close"}
VT = {"rule": "vol_target", "annual_vol": 0.35, "lookback_days": 30, "max_scale": 1.5}
CAP = {"rule": "max_weight", "per_instrument": 0.1}
KEYS = ("net", "t", "sharpe_daily", "vol", "maxdd", "cost", "funding", "gross", "gross_exposure")
ROUND3 = {"base": {"hl": 54.9, "bn": 23.2}, "r4_voltarget": {"hl": 66.0, "bn": 28.7}, "x_c5_seeds16": {"hl": 66.1, "bn": 26.6}}


def variant(base, name, listed):
    if name == "ref_stop":
        s = I2.variant(base, "base", listed); s["risk"] = list(s.get("risk") or []) + [dict(STOP)]
    elif name == "k1_combined":
        s = I3.variant(base, "x_c5_seeds16", listed); s["risk"] = [dict(CAP)] + list(s.get("risk") or []) + [dict(VT)]
    else:
        s = I3.variant(base, name, listed)
    s["name"] = base["name"] + " / " + name
    return s


def dstats(d: pd.Series) -> dict:
    sd = d.std(); cum = np.concatenate([[0.0], d.cumsum().to_numpy()])
    return {"sharpe_daily": round(float(d.mean() / sd * np.sqrt(365)), 2) if sd > 0 else None, "vol": round(float(sd * np.sqrt(365) * 100), 1),
            "maxdd_daily": round(float((np.maximum.accumulate(cum) - cum).max() * 100), 1)}


def nwt(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); e = x - x.mean(); s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else 0.0


def maxdd(x):
    cum = np.concatenate([[0.0], np.cumsum(x)]); return float((np.maximum.accumulate(cum) - cum).max() * 100)


def run_set(cfg_path, which, out_dir, order=ORDER):
    cfg = I2.config(cfg_path, which); cfg["name"] = cfg["campaign"] = f"modelc-improve4-{which}"; cfg["out"] = f"~/algopipe-runs/pilots/modelc-improve4-{which}"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    if which == "bn":
        base["universe"] = dict(base["universe"], venue="binance")
    listed = I2.listing_times(P)
    mv = P.sess.panel(P.dk); mv = mv.main_view() if hasattr(mv, "main_view") else mv
    mask = I2.hl_mask(P, base, mv) if which == "bn" else None
    refit0 = dict(P.refit, seeds=I2.SEEDS); print("refit", refit0, flush=True)
    for name in order:
        path = os.path.join(out_dir, f"{which}_{name}.json")
        if os.path.exists(path):
            continue
        s = P.ml_fill(variant(base, name, listed)); print(name, "risk", s.get("risk"), flush=True)
        P.refit = dict(refit0, seeds=list(range(16))) if name in SIXTEEN else refit0
        P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()             # a training job builds its own panels: this process holds none meanwhile
        try:
            sig = np.asarray(P.ml_signal(s), float)
        finally:
            P.refit = refit0
        if mask is not None:
            sig = np.where(mask, sig, np.nan)
        o = api.backtest(s, P.datas[P.dk], P.ex, P.store, I2.SET[which]["w0"], I2.END, panel=P.sess.panel(P.dk), signal=sig)
        m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; d = I2.daily(b)
        r = {"set": which, "variant": name, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
             "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1),
             "gross_exposure": round(float(b["gross_exposure"].mean()), 3) if "gross_exposure" in b else None, "turnover": float(b["turnover"].mean()) if "turnover" in b else None,
             **dstats(d["net"]), "by_year": F.by_year(b), "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
        json.dump(r, open(path, "w")); print(which, name, {k: r.get(k) for k in KEYS}, flush=True)
    print("SET DONE", which, flush=True)


def against(v, ref):
    a = pd.Series(v["daily_net"], index=v["days"]); b = pd.Series(ref["daily_net"], index=ref["days"]); j = pd.concat([a, b], axis=1, keys=["v", "r"]).dropna()
    k = j["r"].std() / j["v"].std(); dv = j["v"] * k - j["r"]
    return {"scale_to_reference_vol": round(float(k), 3), "maxdd_at_reference_vol": round(maxdd(j["v"] * k), 1), "reference_maxdd": round(maxdd(j["r"]), 1),
            "diff_pct_yr_equal_vol": round(float(dv.mean()) * 365 * 100, 1), "nw_t_equal_vol": round(nwt(dv), 2), "days": int(len(j))}


def compare(out_dir):
    res = {"rule": json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve4_protocol.json")))["pass_rule"], "sets": {}, "reproduced": {}}
    ok = []
    for which in ("hl", "bn"):
        got = {n: json.load(open(os.path.join(out_dir, f"{which}_{n}.json"))) for n in ORDER if os.path.exists(os.path.join(out_dir, f"{which}_{n}.json"))}
        rows = {n: {k: v.get(k) for k in (*KEYS, "maxdd_daily", "turnover", "by_year")} for n, v in got.items()}
        for n, ref in (("k1_combined", "ref_stop"), ("k1_combined", "base"), ("k1_combined", "x_c5_seeds16"), ("r4_voltarget", "base"), ("ref_stop", "base"), ("x_c5_seeds16", "base")):
            if n in got and ref in got:
                rows[n]["vs_" + ref] = against(got[n], got[ref])
        if "k1_combined" in got and "ref_stop" in got:
            k, r, a = got["k1_combined"], got["ref_stop"], rows["k1_combined"]["vs_ref_stop"]
            c1 = k["sharpe_daily"] > r["sharpe_daily"]; c2 = a["maxdd_at_reference_vol"] <= a["reference_maxdd"]
            rows["k1_combined"]["verdict"] = {"sharpe_higher": bool(c1), "maxdd_not_larger_at_equal_vol": bool(c2), "passes_on_this_set": bool(c1 and c2)}; ok.append(bool(c1 and c2))
        else:
            ok.append(False)
        res["sets"][which] = rows
        res["reproduced"][which] = {n: {"round3_net": v[which], "now": got[n]["net"] if n in got else None} for n, v in ROUND3.items()}
    res["passes"] = len(ok) == 2 and all(ok)
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1)); print("PASSES", res["passes"])


if __name__ == "__main__":
    cfg, which, out = sys.argv[1:4]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if which == "compare" else run_set(cfg, which, out, tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ORDER)
