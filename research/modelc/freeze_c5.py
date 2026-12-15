"""The funding-aware version of model C (label net of the funding paid over its 18 bars, stop on shorts) frozen for paper
trading: ONE fit on Hyperliquid and Binance rows before THROUGH, 8 seeds, the spec that rounds 2 and 3 backtested
(specs/strategies/ref_modelC_top5_council.json + c5). Writes the model bundle to the research store and prints the
strategy with its model_id. THROUGH matches the date the paper test's first model (85466f86780892e5) was trained to.
Usage: freeze_c5.py pilots/council_tf_11.json OUT.json"""
import json, os, sys
import improve2 as I2
from pilot.loop import Pilot
from bt import models
from bt.validation import prediction_path

THROUGH = "2026-11-22 08:00"


def main(cfg_path, out):
    I2.SET["hl"] = {"w0": THROUGH}
    cfg = I2.config(cfg_path, "hl"); cfg["name"] = cfg["campaign"] = "modelc-freeze-c5"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    full = I2.variant(base, "c5_netfund_stop", I2.listing_times(P)); s = P.ml_fill(full)
    P.refit = dict(P.refit, seeds=I2.SEEDS); print("refit", P.refit, flush=True)
    P.sess.panels.clear(); P.sess.ctx.clear()
    P.ml_signal(s)
    c = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas)))
    fits = [b["fit"] for b in c["blocks"] if b.get("fit")]; print("blocks", [{k: v for k, v in b.items() if k != "pred"} for b in c["blocks"]][:3], flush=True)
    assert len(set(fits)) == 1, fits
    d = os.path.join(P.store.root, "models", "fits", fits[0]); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt"))
    assert len(files) == len(I2.SEEDS), files
    mid = models.put(P.store, files, {"columns": s["signal"]["model_spec"]["features"]["columns"]},
                     f"model C, label net of funding, frozen for the paper test (fit {fits[0]}, research/modelc/freeze_c5.py)", trained_through=THROUGH)
    strat = dict(full, name="Model C top-5, label net of funding, 2.5-sigma stop on shorts (paper model)",
                 signal={"type": "model", "model_id": mid, "post": full["signal"].get("post", [])})
    json.dump({"model_id": mid, "fit": fits[0], "boosters": len(files), "trained_through": THROUGH, "model_src": P.store.root, "strategy": strat,
               "model_spec": s["signal"]["model_spec"]}, open(out, "w"), indent=1, default=float)
    print("FROZEN", mid, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
