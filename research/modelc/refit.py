"""One fit of a model C book's own recipe on rows before THROUGH, stored as a frozen bundle (refit_protocol.json).
Usage: refit.py council|k1 pilots/council_tf_11.json THROUGH SNAPSHOT DATA_TO OUT.json [COMPARE_MODEL_ID]
With COMPARE_MODEL_ID it stores nothing: it only says whether the trees equal that model's."""
import json, os, sys
import numpy as np, pandas as pd
import improve2 as I2
import improve4 as I4
from pilot.loop import Pilot, load_config
from bt import models
from bt.validation import prediction_path


def council(through, snap, to):
    """council-tf-11#16's own spec (its enrolment file), its training data cut at THROUGH as it was, one fit on every row whose label is known by then."""
    from bt import train as TR, api
    from bt.data.store import Store
    from bt.util import to_ns, BAR_NS
    e = json.load(open(os.path.expanduser("~/algopipe-paper/enroll/council-tf-11-16.json"))); ms = json.loads(json.dumps(e["model_spec"])); D = json.load(open("pilots/council_tf_11.json"))["data"]; store = Store(os.path.expanduser("~/algopipe-research/btstore")); B = BAR_NS["4h"]; cols = TR.columns(ms["features"], 86400 * 10**9 // B); parts = []
    for r in ms["train"]:
        r["rows_to"] = r["labels_to"] = through; ds = dict(D[r["data"]], snapshot=snap, to=through); parts.append(TR.rows(store, ds, r["universe"], cols, ms["label"], None, through, ds.get("factor") or api.DEFAULT_FACTOR[ds["venue"]], labels_to=through)); print("training rows", r["data"], len(parts[-1]["t"]), flush=True)
    train = {k: np.concatenate([q[k] for q in parts]) for k in ("X", "y", "t", "ins")}; hv = dict(D["hl_v"], snapshot=snap, to=to); u = {k: v for k, v in e["strategy"]["universe"].items() if k not in ("venue", "kind")}; test = TR.rows(store, hv, u, cols, None, str(pd.Timestamp(to) - pd.Timedelta(days=6)), None, hv["factor"]); far = to_ns(to)
    _, info = TR.walk_forward(store, ms, train, test, TR.blocks(far - 6 * 86400 * 10**9, far + B, 90 * 86400 * 10**9), (ms["label"]["bars"] + 1) * B, ms.get("subsample_every_bars"), B, tuple(ms["seeds"]), ms.get("min_train_rows", 5000), print); print("blocks", info); f = info[-1]["fit"]; d = os.path.join(store.root, "models", "fits", f); return store, f, sorted(os.path.join(d, x) for x in os.listdir(d) if x.endswith(".txt")), e["strategy"], ms


def k1(cfg_path, through, snap, to, end):
    I2.F.SNAP, I2.END = snap, end; I2.SET["hl"] = {"w0": through}; c = I2.config(cfg_path, "hl")
    for x in c["data"].values(): x["to"] = to
    c["timeframes"]["4h"]["validation"]["windows"][0]["to"] = to; return c, json.load(open("specs/strategies/ref_modelC_top5_council.json"))


def trees(p):
    """The booster's trees without the parameter dump and other text that is not the model."""
    s = open(p).read(); return s[s.index("Tree=0"):s.index("end of trees")]


def main(kind, cfg_path, through, snap, to, out, compare=None):
    if kind == "council": store, fit, files, full, ms = council(through, snap, to); n = len(ms["seeds"])
    else:
        c, base = k1(cfg_path, through, snap, to, str(pd.Timestamp(through) + pd.Timedelta(days=3))); tag = f"refit-{kind}-{through[:10]}"; c["name"] = c["campaign"] = tag; c["out"] = f"~/algopipe-runs/pilots/{tag}"
        P = Pilot(c, None, log=lambda m: print(m, flush=True)); P.use("4h"); full = I4.variant(base, "k1_combined", I2.listing_times(P)); s = P.ml_fill(full); P.refit = dict(P.refit, seeds=list(range(16))); P.sess.panels.clear(); P.sess.ctx.clear(); print("refit", P.refit, flush=True); P.ml_signal(s)
        b = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas)))["blocks"]; fits = {x["fit"] for x in b if x.get("fit")}; print("blocks", [{k: v for k, v in x.items() if k != "pred"} for x in b]); assert len(fits) == 1, fits; store, fit, ms, n = P.store, fits.pop(), s["signal"]["model_spec"], 16; d = os.path.join(store.root, "models", "fits", fit); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt"))
    assert len(files) == n, files
    if compare:
        o = os.path.join(store.root, "models", compare); B = json.load(open(f"{o}/bundle.json")); new = sorted(trees(f) for f in files); old = sorted(trees(os.path.join(o, f)) for f in B["boosters"]); print("COMPARE", compare, "boosters", len(new), len(old), "the same trees" if new == old else f"DIFFERENT: {sum(a in old for a in new)} equal", "| fit", fit); return
    mid = models.put(store, files, {"columns": ms["features"]["columns"]}, f"{kind} refit through {through} (fit {fit}, research/modelc/refit.py)", trained_through=through)
    json.dump({"model_id": mid, "fit": fit, "boosters": n, "trained_through": through, "snapshot": snap, "model_src": store.root, "strategy": dict(full, signal={"type": "model", "model_id": mid, "post": full["signal"].get("post", [])}), "model_spec": ms}, open(os.path.expanduser(out), "w"), indent=1, default=float); print("FROZEN", mid)


if __name__ == "__main__": main(*sys.argv[1:])
