"""One fit of a model C book's own recipe on rows before THROUGH, stored as a frozen bundle (refit_protocol.json).
Usage: refit.py council|k1 pilots/council_tf_11.json THROUGH SNAPSHOT DATA_TO OUT.json [COMPARE_MODEL_ID]
With COMPARE_MODEL_ID it stores nothing: it only says whether the trees equal that model's."""
import json, os, sys
import pandas as pd
import improve2 as I2
import improve4 as I4
from pilot.loop import Pilot, load_config
from bt import models
from bt.validation import prediction_path


def council(cfg_path, through, snap, to, end):
    end = through; w0 = str(pd.Timestamp(through) - pd.Timedelta(days=85))      # as Pilot.freeze: the last fit, made at a block after the development end, so on every row whose label is known by THROUGH
    c = load_config(cfg_path)
    for k in ("kb", "paper_enroll", "memory", "reference"): c.pop(k, None)
    d = c["data"]; one = lambda x, **k: dict(x, snapshot=snap, to=to, **k); t = c["timeframes"]["4h"]; c["timeframes"] = {"4h": t}
    c["data"] = {"hl_dev": one(d["hl_dev"]), "bn_dev": one(d["bn_dev"]), "tail": one(dict(d["hl_dev"], **{"from": "2025-06-15 00:00"}))}
    t["dev"] = {"data": "hl_dev", "from": w0, "to": end}; t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "tail", "from": end, "to": to}]}; t["tradable_check"] = False
    t["ml"] = dict(t["ml"], refit={"every": "90d", "from": w0}, compute={"vps_workers": 1}); return c, json.load(open("specs/strategies/ref_tf11_16.json"))


def k1(cfg_path, through, snap, to, end):
    I2.F.SNAP, I2.END = snap, end; I2.SET["hl"] = {"w0": through}; c = I2.config(cfg_path, "hl")
    for x in c["data"].values(): x["to"] = to
    c["timeframes"]["4h"]["validation"]["windows"][0]["to"] = to; return c, json.load(open("specs/strategies/ref_modelC_top5_council.json"))


def trees(p):
    """The booster's trees without the parameter dump and other text that is not the model."""
    s = open(p).read(); return s[s.index("Tree=0"):s.index("end of trees")]


def main(kind, cfg_path, through, snap, to, out, compare=None):
    end = str(pd.Timestamp(through) + pd.Timedelta(days=3)); c, base = {"council": council, "k1": k1}[kind](cfg_path, through, snap, to, end); tag = f"refit-{kind}-{through[:10]}"; c["name"] = c["campaign"] = tag; c["out"] = f"~/algopipe-runs/pilots/{tag}"
    P = Pilot(c, None, log=lambda m: print(m, flush=True)); P.use("4h"); full = I4.variant(base, "k1_combined", I2.listing_times(P)) if kind == "k1" else base; s = P.ml_fill(full)
    if kind == "k1": P.refit = dict(P.refit, seeds=list(range(16)))
    P.sess.panels.clear(); P.sess.ctx.clear(); print("refit", P.refit, flush=True); P.ml_signal(s); b = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas)))["blocks"]; fits = [x["fit"] for x in b if x.get("fit")]; print("blocks", [{k: v for k, v in x.items() if k != "pred"} for x in b][:3]); fits = fits[-1:] if kind == "council" else fits; assert len(set(fits)) == 1, fits
    d = os.path.join(P.store.root, "models", "fits", fits[0]); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt")); assert len(files) == len(P.refit["seeds"]), files
    if compare:
        o = os.path.join(P.store.root, "models", compare); B = json.load(open(f"{o}/bundle.json")); new = sorted(trees(f) for f in files); old = sorted(trees(os.path.join(o, f)) for f in B["boosters"]); print("COMPARE", compare, "boosters", len(new), len(old), "the same trees" if new == old else f"DIFFERENT: {sum(a in old for a in new)} equal", "| fit", fits[0]); return
    cols = s["signal"]["model_spec"]["features"]["columns"]; mid = models.put(P.store, files, {"columns": cols}, f"{kind} refit through {through} (fit {fits[0]}, research/modelc/refit.py)", trained_through=through)
    json.dump({"model_id": mid, "fit": fits[0], "boosters": len(files), "trained_through": through, "snapshot": snap, "model_src": P.store.root, "strategy": dict(full, signal={"type": "model", "model_id": mid, "post": full["signal"].get("post", [])}), "model_spec": s["signal"]["model_spec"]}, open(os.path.expanduser(out), "w"), indent=1, default=float); print("FROZEN", mid)


if __name__ == "__main__": main(*sys.argv[1:])
