"""Model C improvement round 3: changes meant to lower cost and noise, each judged on what it is meant to change; rules
in improve3_protocol.json (frozen before any run). Usage: improve3.py pilots/council_tf_11.json hl|bn|compare OUT_DIR [NAMES]
x_c5_seeds16 (after the round, no verdict): the funding-aware version with 16 seeds, the two pieces that came out ahead."""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
import features as F
import improve2 as I2
from pilot.loop import Pilot
from bt import api

ORDER = ("base", "r2_band", "r4_voltarget", "c5_netfund_stop", "r3_c5_band", "r1_seeds16")
REF = {"r1_seeds16": "base", "r2_band": "base", "r3_c5_band": "c5_netfund_stop", "r4_voltarget": "base"}
KEYS = ("net", "t", "maxdd", "cost", "funding", "gross")


def variant(base, name, listed):
    s = I2.variant(base, "c5_netfund_stop" if name in ("c5_netfund_stop", "r3_c5_band", "x_c5_seeds16") else "base", listed); s["name"] = base["name"] + " / " + name
    if name in ("r2_band", "r3_c5_band"):
        s["portfolio"] = dict(s["portfolio"], keep=5)
    if name == "r4_voltarget":
        s["risk"] = list(s.get("risk") or []) + [{"rule": "vol_target", "annual_vol": 0.35, "lookback_days": 30, "max_scale": 1.5}]
    return s


def run_set(cfg_path, which, out_dir, order=ORDER):
    cfg = I2.config(cfg_path, which); cfg["name"] = cfg["campaign"] = f"modelc-improve3-{which}"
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
        s = P.ml_fill(variant(base, name, listed))
        P.refit = dict(refit0, seeds=list(range(16))) if name in ("r1_seeds16", "x_c5_seeds16") else refit0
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
             "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "turnover": float(b["turnover"].mean()) if "turnover" in b else None,
             "by_year": F.by_year(b), "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
        json.dump(r, open(path, "w")); print(which, name, {k: r[k] for k in KEYS}, flush=True)
    print("SET DONE", which, flush=True)


def compare(out_dir):
    res = {"sets": {}, "adopted": []}; ok = {n: [] for n in REF}
    for which in ("hl", "bn"):
        got = {n: json.load(open(os.path.join(out_dir, f"{which}_{n}.json"))) for n in ORDER if os.path.exists(os.path.join(out_dir, f"{which}_{n}.json"))}
        rows = {n: {k: v[k] for k in (*KEYS, "turnover")} for n, v in got.items()}
        for n, ref in REF.items():
            if n not in got or ref not in got:
                ok[n].append(False); continue
            v, b = got[n], got[ref]; dd = (pd.Series(v["daily_net"], index=v["days"]) - pd.Series(b["daily_net"], index=b["days"])).dropna()
            rows[n].update(against=ref, diff_pct_yr=round(float(dd.mean()) * 365 * 100, 1), paired_t=round(float(dd.mean() / dd.std() * np.sqrt(len(dd))), 2) if dd.std() > 0 else 0.0)
            if n == "r1_seeds16":
                w = v["net"] >= b["net"]
            elif n == "r4_voltarget":
                w = v["t"] > b["t"] and v["maxdd"] < b["maxdd"]
            else:
                w = abs(v["cost"]) < abs(b["cost"]) and v["net"] >= b["net"]
            rows[n]["wins"] = bool(w); ok[n].append(bool(w))
        res["sets"][which] = rows
    res["adopted"] = [n for n, w in ok.items() if len(w) == 2 and all(w)]
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cfg, which, out = sys.argv[1:4]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if which == "compare" else run_set(cfg, which, out, tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ORDER)
