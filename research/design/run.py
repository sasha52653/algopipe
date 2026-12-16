"""Model design round: the baseline and the selected candidates on the two sets, and the verdicts (protocol.json).
Usage: run.py pilots/council_tf_11.json bn|hl|compare OUT_DIR"""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import features as F
import improve2 as I2
import binance as BN
import common as CM
from pilot.loop import Pilot, load_config
from bt import api

SEEDS = list(range(8)); KEYS = ("net", "t", "maxdd", "cost", "funding", "gross"); NEED_T = 2.4
W0 = {"bn": BN.START, "hl": I2.SET["hl"]["w0"]}


def bn_config(cfg_path):
    c = load_config(cfg_path); c["name"] = c["campaign"] = "model-design-1-bn"; c["out"] = "~/algopipe-runs/pilots/model-design-1-bn"
    for k in ("kb", "paper_enroll", "memory", "reference"):
        c.pop(k, None)
    bn = dict(c["data"]["bn_dev"], snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32"); bn["from"] = "2020-12-01 00:00"
    c["data"] = {"bn_dev": bn, "bn_tail": dict(bn, **{"from": "2025-06-15 00:00"})}
    t = c["timeframes"]["4h"]; c["timeframes"] = {"4h": t}
    t["dev"] = {"data": "bn_dev", "from": BN.START, "to": F.END}
    t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "bn_tail", "from": F.END, "to": "2026-12-01 00:00"}]}
    t["tradable_check"] = False
    t["ml"] = dict(t["ml"], refit={"every": "90d", "from": BN.START}, seeds=SEEDS, compute={"vps_workers": 1}, train_extra=[], train_note="Binance rows before each refit")
    return c


def run_set(cfg_path, which, out_dir):
    cfg = bn_config(cfg_path) if which == "bn" else dict(I2.config(cfg_path, "hl"), name="model-design-1-hl", campaign="model-design-1-hl")
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    if which == "bn":
        ref["universe"] = dict(ref["universe"], venue="binance")
    base = I2.variant(ref, "c5_netfund_stop", {}); P.refit = dict(P.refit, seeds=SEEDS); print("refit", P.refit, flush=True)
    sel = json.load(open(os.path.join(out_dir, "candidates.json")))["selected"]
    for name, ch in [("base", None)] + [(c["name"], c["change"]) for c in sel]:
        path = os.path.join(out_dir, f"{which}_{name}.json")
        if os.path.exists(path):
            continue
        try:
            s = CM.fill(P, CM.apply(base, ch) if ch else dict(copy.deepcopy(base), _drop=[])); s["name"] = base["name"] + " / " + name
            P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()         # a training job builds its own panels: this process holds none meanwhile
            sig = np.asarray(P.ml_signal(s), float)
            o = api.backtest(s, P.datas[P.dk], P.ex, P.store, W0[which], F.END, panel=P.sess.panel(P.dk), signal=sig)
        except MemoryError:
            raise
        except Exception as e:                                                # noqa: BLE001 - a candidate that cannot run used its slot
            json.dump({"set": which, "variant": name, "error": f"{type(e).__name__}: {str(e)[:400]}"}, open(path, "w")); print(which, name, "ERROR", str(e)[:200], flush=True); continue
        m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; d = I2.daily(b)
        r = {"set": which, "variant": name, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
             "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "by_year": F.by_year(b),
             "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
        if which == "bn":
            r["design_period"] = BN.window(b, BN.START, BN.SPLIT); r["after_design"] = BN.window(b, BN.SPLIT, F.END)
        json.dump(r, open(path, "w")); print(which, name, {k: r[k] for k in KEYS}, flush=True)
    print("SET DONE", which, flush=True)


def compare(out_dir):
    sel = json.load(open(os.path.join(out_dir, "candidates.json")))["selected"]; res = {"rule": f"Binance: net higher and paired t >= {NEED_T}; Hyperliquid: net not lower", "candidates": {}, "adopted": []}
    load = lambda w, n: json.load(open(os.path.join(out_dir, f"{w}_{n}.json"))) if os.path.exists(os.path.join(out_dir, f"{w}_{n}.json")) else None
    base = {w: load(w, "base") for w in ("bn", "hl")}; res["base"] = {w: ({k: b[k] for k in KEYS} if b else None) for w, b in base.items()}
    for c in sel:
        row = {"member": c["member"], "idea": c["idea"]}; ok = True
        for w in ("bn", "hl"):
            v, b = load(w, c["name"]), base[w]
            if not v or not b or "error" in v:
                row[w] = {"error": (v or {}).get("error", "not run")}; ok = False; continue
            dd = (pd.Series(v["daily_net"], index=v["days"]) - pd.Series(b["daily_net"], index=b["days"])).dropna()
            pt = float(dd.mean() / dd.std() * np.sqrt(len(dd))) if dd.std() > 0 else 0.0
            row[w] = {**{k: v[k] for k in KEYS}, "diff_pct_yr": round(float(dd.mean()) * 365 * 100, 1), "paired_t": round(pt, 2)}
            if w == "bn":
                for part in ("design_period", "after_design"):
                    row[w][part] = v.get(part)
                ok = ok and v["net"] > b["net"] and pt >= NEED_T
            else:
                ok = ok and v["net"] >= b["net"]
        row["adopted"] = bool(ok); res["candidates"][c["name"]] = row
        if ok:
            res["adopted"].append(c["name"])
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cfg, which, out = sys.argv[1:4]; out = os.path.expanduser(out)
    compare(out) if which == "compare" else run_set(cfg, which, out)
