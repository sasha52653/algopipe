"""Model C round 4's combined version frozen for paper trading, as improve4_protocol.json says to do if it passes: ONE fit on
Hyperliquid and Binance rows before THROUGH, 16 seeds, the spec round 4 backtested (ref_modelC_top5_council.json + label net
of funding + stop on shorts + 35% volatility target + 10% cap). Refuses unless round 4's compare.json says it passed. Writes the
model bundle to the research store and prints the strategy with its model_id. THROUGH matches the other paper models.
Usage: freeze_k1.py pilots/council_tf_11.json ROUND4_DIR OUT.json"""
import json, os, sys
import improve2 as I2
import improve4 as I4
from pilot.loop import Pilot
from bt import models
from bt.validation import prediction_path

THROUGH = "2026-11-22 08:00"
SEEDS = list(range(16))


def main(cfg_path, round4, out):
    r = json.load(open(os.path.join(os.path.expanduser(round4), "compare.json")))
    assert r["passes"] is True, "round 4 did not pass: nothing to freeze"
    I2.SET["hl"] = {"w0": THROUGH}
    cfg = I2.config(cfg_path, "hl"); cfg["name"] = cfg["campaign"] = "modelc-freeze-k1"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    full = I4.variant(base, "k1_combined", I2.listing_times(P)); s = P.ml_fill(full)
    P.refit = dict(P.refit, seeds=SEEDS); print("refit", P.refit, "risk", full.get("risk"), flush=True)
    P.sess.panels.clear(); P.sess.ctx.clear()
    P.ml_signal(s)
    c = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas)))
    fits = [b["fit"] for b in c["blocks"] if b.get("fit")]; print("blocks", [{k: v for k, v in b.items() if k != "pred"} for b in c["blocks"]][:3], flush=True)
    assert len(set(fits)) == 1, fits
    d = os.path.join(P.store.root, "models", "fits", fits[0]); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt"))
    assert len(files) == len(SEEDS), files
    mid = models.put(P.store, files, {"columns": s["signal"]["model_spec"]["features"]["columns"]},
                     f"model C round 4 combined version, frozen for the paper test (fit {fits[0]}, research/modelc/freeze_k1.py)", trained_through=THROUGH)
    strat = dict(full, name="Model C top-5, label net of funding, short stop, 16 seeds, 35% volatility target (paper model)",
                 signal={"type": "model", "model_id": mid, "post": full["signal"].get("post", [])})
    json.dump({"model_id": mid, "fit": fits[0], "boosters": len(files), "trained_through": THROUGH, "model_src": P.store.root, "strategy": strat,
               "model_spec": s["signal"]["model_spec"]}, open(out, "w"), indent=1, default=float)
    print("FROZEN", mid, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
