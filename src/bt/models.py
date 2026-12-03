"""Stored models: LightGBM text files grouped in a bundle, referenced by a strategy as model_id.

<store>/models/<model_id>/bundle.json   {"type": "lightgbm", "features": {"set": "portable64"} or {"columns": [[name, feature, params], ...]},
                                         "boosters": ["seed0.txt", ...], "combine": "mean", "note": ...}
<store>/models/<model_id>/<booster>.txt  LightGBM model text (never pickles)
model_id = first 16 hex of sha256 over bundle.json (canonical) and the booster files.
Inference: one row per (bar, universe member); features as float64 with non-finite values set to NaN; prediction =
mean over boosters. Training (walk-forward refits from a model_spec) comes with validation in phase 4.
"""
from __future__ import annotations
import json, os, shutil, uuid
import numpy as np
from .util import canonical_json, sha256_bytes, sha256_file
from .features import Context
from .features.library import SETS


def put(store, booster_files: list[str], features: dict, note: str = "", trained_through: str | None = None) -> str:
    """trained_through: last time whose label the training saw. A run measured before it is in-sample for this model
    and gets an alarm (phase 4 adds walk-forward refits, which never are)."""
    names = [f"booster{i}.txt" for i in range(len(booster_files))]
    bundle = {"type": "lightgbm", "features": features, "boosters": names, "combine": "mean", "note": note}
    if trained_through:
        bundle["trained_through"] = trained_through
    h = sha256_bytes((canonical_json(bundle) + "".join(sha256_file(f) for f in booster_files)).encode())[:16]
    d = os.path.join(store.root, "models", h)
    if not os.path.exists(d):
        tmp = f"{d}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"            # concurrent writers never share a directory
        os.makedirs(tmp)
        for src, n in zip(booster_files, names):
            shutil.copyfile(src, os.path.join(tmp, n))
        with open(os.path.join(tmp, "bundle.json"), "w") as f:
            f.write(json.dumps(bundle, sort_keys=True, indent=1))
        try:
            os.replace(tmp, d)
        except OSError:                                                   # another writer made the same bundle first
            shutil.rmtree(tmp, ignore_errors=True)
    return h


def load(store, model_id: str) -> dict:
    from .registry import safe_id
    d = os.path.join(store.root, "models", safe_id(model_id, "model id"))
    if not os.path.isdir(d):
        raise FileNotFoundError(f"model {model_id!r} not found in {store.root}")
    b = json.load(open(os.path.join(d, "bundle.json")))
    h = sha256_bytes((canonical_json(b) + "".join(sha256_file(os.path.join(d, n)) for n in b["boosters"])).encode())[:16]
    if h != model_id:
        raise ValueError(f"model {model_id}: files changed since import")
    b["dir"] = d
    return b


def columns(bundle: dict) -> list:
    f = bundle["features"]
    if "set" in f:
        return SETS[f["set"]](**f.get("params", {}))
    return [tuple(c) for c in f["columns"]]


def predict(store, model_id: str, cx: Context) -> np.ndarray:
    import lightgbm as lgb
    b = load(store, model_id)
    cols = columns(b)
    from .train import values
    feats = [values(cx, f, p) for _, f, p in cols]
    ti, ii = np.nonzero(cx.universe)
    out = np.full(cx.panel.shape, np.nan)
    if not len(ti):
        return out
    X = np.column_stack([a[ti, ii] for a in feats]).astype(np.float64); X[~np.isfinite(X)] = np.nan
    boosters = [lgb.Booster(model_file=os.path.join(b["dir"], n)) for n in b["boosters"]]
    out[ti, ii] = np.mean([bo.predict(X, num_threads=1) for bo in boosters], axis=0)
    return out
