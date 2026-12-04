"""Walk-forward prediction jobs: the expensive part of a model strategy, run on this machine or another.

A job holds everything Session.model_signal needs: the strategy with its model_spec, the data key it predicts, the data
specs of that key and of its training sources, and the refit block. Running it fills the store's prediction cache
(cache/predictions/<key>.json, the scores file and the fitted models). A validation or a recorded run then reads the
predictions from the cache. The cache key is a pure function of the inputs, the snapshot contents and the training
code's fingerprint, so a job run on another machine with the same code and snapshot yields the predictions this machine
would make; the job refuses to run when the code differs.

  python -m bt.jobs run   SPEC.json --store S        run one job, print what it wrote
  python -m bt.jobs files SPEC.json --store S        the store files a finished job wrote (to copy back)
"""
from __future__ import annotations
import argparse, json, os, sys
from . import train as TR, registry as R
from .data import snapshot as snap
from .data.store import Store


def spec(datas: dict, s: dict, key: str, refit: dict) -> dict:
    ms = s["signal"]["model_spec"]
    keys = {key} | {src["data"] for src in ms["train"]}
    return {"schema": "job/1", "kind": "predictions", "strategy": s, "key": key, "refit": refit,
            "datas": {k: datas[k] for k in sorted(keys)}, "code": TR.code_fingerprint(), "libs": TR.lib_versions(), "commit": R.code_state()["commit"]}


def path(store: Store, sp: dict) -> str:
    from .validation import prediction_path
    return prediction_path(store, sp["strategy"], sp["key"], sp["refit"], sp["datas"])


def done(store: Store, sp: dict) -> bool:
    return os.path.exists(path(store, sp))


def files(store: Store, sp: dict) -> list[str]:
    """Store-relative files a finished job wrote: the cache entry, the scores, the fitted models."""
    p = path(store, sp); c = json.load(open(p))
    out = [os.path.relpath(p, store.root), os.path.join("scores", f"{c['scores_id']}.parquet")]
    out += sorted({os.path.join("models", "fits", b["fit"]) for b in c["blocks"] if b.get("fit")})
    return out


def snapshot_files(store: Store, sp: dict) -> list[str]:
    """Store-relative paths a machine needs to run the job: each snapshot's manifest and its frozen copy (or, for a
    snapshot without one, the store files it lists)."""
    out = []
    for i in sorted({d["snapshot"] for d in sp["datas"].values()}):
        out.append(os.path.join("snapshots", f"{i}.json"))
        if os.path.isdir(os.path.join(store.root, "snapshots", i)):
            out.append(os.path.join("snapshots", i))
        else:
            out += sorted(snap.load(store, i)["files"])
    return out


def vault_check(sp: dict):
    """With BT_GOVERNANCE set, a job may read reserved data only under a recorded, unused release (checked where the job
    is made too, before it is sent to another machine, which has no vault)."""
    gov = os.environ.get("BT_GOVERNANCE")
    if not gov:
        return
    from .validation import governance as GV
    from . import api
    V = GV.Vault(gov); w = [x for d in sp["datas"].values() for x in api.vault_windows(d, *api.read_span(d))]
    open_ = {x["vault_id"] for x in V.list()["releases"] if x["used_by"] is None}
    miss = [h for h in V.touches(w) if h["id"] not in open_]
    if miss:
        raise R.GovernanceError(f"the job's data touches the holdout vault {miss[0]['id']} and no release is recorded")


def run(store: Store, sp: dict, log=None) -> dict:
    if sp["code"] != TR.code_fingerprint():
        raise RuntimeError(f"training code differs from the job's ({TR.code_fingerprint()} here, {sp['code']} in the job): "
                           "predictions would not be the ones the job's machine expects")
    if sp.get("libs") and sp["libs"] != TR.lib_versions():
        diff = {k: (TR.lib_versions().get(k), v) for k, v in sp["libs"].items() if TR.lib_versions().get(k) != v}
        raise RuntimeError(f"library versions differ from the job's (here, job): {diff}: floating-point results could differ")
    from .validation import Session
    vault_check(sp)
    for d in sp["datas"].values():
        snap.load(store, d["snapshot"])                                  # the snapshot must be here
    Session(store, sp["datas"], log or (lambda m: None)).model_signal(sp["strategy"], sp["key"], sp["refit"])
    return {"done": True, "files": files(store, sp), "commit": R.code_state()["commit"]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bt.jobs"); ap.add_argument("cmd", choices=["run", "files"]); ap.add_argument("spec")
    ap.add_argument("--store", required=True)
    a = ap.parse_args(argv)
    st = Store(os.path.expanduser(a.store)); sp = json.load(open(a.spec))
    if a.cmd == "files":
        print(json.dumps(files(st, sp))); return 0
    print(json.dumps(run(st, sp, log=lambda m: print(m, file=sys.stderr, flush=True)))); return 0


if __name__ == "__main__":
    sys.exit(main())
