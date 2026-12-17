"""Model design round 3: the model class (round3_protocol.json, frozen before any run).
Usage: round3.py pilots/council_tf_11.json bn|hl|compare OUT_DIR"""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import features as F
import improve2 as I2
import binance as BN
import run as R1
from pilot.loop import Pilot
from bt import api

NEED_T = 2.13; KEYS = R1.KEYS; FITS = ("base", "rank", "tails", "mlp"); JUDGED = ("rank", "tails", "blend")


def spec_of(filled, name):
    s = copy.deepcopy(filled); ms = s["signal"]["model_spec"]; s["name"] = s["name"] + " / " + name
    if name in ("rank", "tails"):
        ms["objective"] = name
    if name == "mlp":
        ms["type"] = "mlp"; ms["params"] = {}
    return s


def zbar(x):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning); m = np.nanmean(x, axis=1, keepdims=True); sd = np.nanstd(x, axis=1, keepdims=True)
    return (x - m) / np.where(sd > 0, sd, np.nan)


def run_set(cfg_path, which, out_dir):
    cfg = R1.bn_config(cfg_path) if which == "bn" else dict(I2.config(cfg_path, "hl"))
    cfg["name"] = cfg["campaign"] = f"model-design-3-{which}"; cfg["out"] = f"~/algopipe-runs/pilots/model-design-3-{which}"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    if which == "bn":
        ref["universe"] = dict(ref["universe"], venue="binance")
    base = I2.variant(ref, "c5_netfund_stop", {}); P.refit = dict(P.refit, seeds=R1.SEEDS); filled = P.ml_fill(copy.deepcopy(base)); sigs = {}
    for name in (*FITS, "blend"):
        path = os.path.join(out_dir, f"{which}_{name}.json"); s = spec_of(filled, "base" if name == "blend" else name)
        try:
            if name == "blend":
                for k in ("base", "mlp"):
                    if k not in sigs:
                        sigs[k] = np.asarray(P.ml_signal(spec_of(filled, k)), float)
                sig = (zbar(sigs["base"]) + zbar(sigs["mlp"])) / 2
            else:
                P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()
                sig = np.asarray(P.ml_signal(s), float)
                if name in ("base", "mlp"):
                    sigs[name] = sig
            if os.path.exists(path):
                continue
            o = api.backtest(s, P.datas[P.dk], P.ex, P.store, R1.W0[which], F.END, panel=P.sess.panel(P.dk), signal=sig)
        except MemoryError:
            raise
        except Exception as e:                                                # noqa: BLE001
            json.dump({"set": which, "variant": name, "error": f"{type(e).__name__}: {str(e)[:400]}"}, open(path, "w")); print(which, name, "ERROR", str(e)[:300], flush=True); continue
        m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; d = I2.daily(b)
        r = {"set": which, "variant": name, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
             "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "by_year": F.by_year(b),
             "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
        if which == "bn":
            r["design_period"] = BN.window(b, BN.START, BN.SPLIT); r["after_design"] = BN.window(b, BN.SPLIT, F.END)
        json.dump(r, open(path, "w")); print(which, name, {k: r[k] for k in KEYS}, flush=True)
    print("SET DONE", which, flush=True)


def compare(out_dir):
    load = lambda w, n: json.load(open(os.path.join(out_dir, f"{w}_{n}.json"))) if os.path.exists(os.path.join(out_dir, f"{w}_{n}.json")) else None
    base = {w: load(w, "base") for w in ("bn", "hl")}
    res = {"rule": f"Binance: net higher and paired t >= {NEED_T}; Hyperliquid: net not lower", "base": {w: ({k: b[k] for k in KEYS} if b else None) for w, b in base.items()}, "candidates": {}, "adopted": []}
    for n in ("rank", "tails", "blend", "mlp"):
        row = {}; ok = n in JUDGED
        for w in ("bn", "hl"):
            v, b = load(w, n), base[w]
            if not v or not b or "error" in v or "error" in b:
                row[w] = {"error": (v or {}).get("error", "not run")}; ok = False; continue
            dd = (pd.Series(v["daily_net"], index=v["days"]) - pd.Series(b["daily_net"], index=b["days"])).dropna(); pt = float(dd.mean() / dd.std() * np.sqrt(len(dd))) if dd.std() > 0 else 0.0
            row[w] = {**{k: v[k] for k in KEYS}, "diff_pct_yr": round(float(dd.mean()) * 365 * 100, 1), "paired_t": round(pt, 2)}
            ok = ok and ((v["net"] > b["net"] and pt >= NEED_T) if w == "bn" else v["net"] >= b["net"])
        row["judged"] = n in JUDGED; row["adopted"] = bool(ok); res["candidates"][n] = row
        if ok:
            res["adopted"].append(n)
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cfg, which, out = sys.argv[1:4]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if which == "compare" else run_set(cfg, which, out)
