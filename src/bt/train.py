"""Training: rows from data specs, and walk-forward refits of registered model types.

rows(): one row per (bar, universe member) in [rows_from, rows_to): features as float32 (non-finite -> NaN), label as
  float32, bar time, instrument. Rows are cached in <store>/cache/rows/<hash>.npz (a pure function of their inputs).
walk_forward(): for each test block [s, e): train on pooled rows with time <= s - purge (and every k-th bar when
  subsample_every_bars is set, and a finite label), fit one model per seed, predict the block's rows, average the seeds.
  Fitted boosters are saved as text under <store>/models/fits/<hash>/ and listed in the result.
"""
from __future__ import annotations
import gc, hashlib, json, os, shutil, threading
import numpy as np, pandas as pd
from .util import canonical_json, hash_obj, to_ns, BAR_NS
from .data import panel as P
from .features import Context
from .features.library import SETS
from . import labels as LB

MODEL_TYPES = {"lightgbm", "ridge", "mlp"}
OBJECTIVES = {"regression", "rank", "tails"}                  # lightgbm only: the value of the label; its order within each bar (LambdaRank); top or bottom fifth of the bar
MLP_PARAMS = {"hidden", "epochs", "lr", "weight_decay", "dropout", "batch"}
RIDGE_PARAMS = {"alpha"}
DEFAULT_LGB = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
                   subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=1)


_FP = None
SEED_KEYS = {"random_state", "seed", "random_seed", "bagging_seed", "feature_fraction_seed", "data_random_seed", "extra_seed", "drop_seed", "objective_seed"}


def check_model(ms: dict) -> None:
    """Refuse an unregistered model type, and model params that would fight the seeds list (every seed would fit the
    same model)."""
    if ms.get("type", "lightgbm") not in MODEL_TYPES:
        raise ValueError(f"model type {ms.get('type')!r} is not registered ({', '.join(sorted(MODEL_TYPES))})")
    bad = SEED_KEYS & set(ms.get("params") or {})
    if bad:
        raise ValueError(f"model params {sorted(bad)}: seeds are set by the seeds list (one model per seed), not in params")
    if ms.get("objective", "regression") not in OBJECTIVES or (ms.get("objective", "regression") != "regression" and ms.get("type", "lightgbm") != "lightgbm"):
        raise ValueError(f"model objective is one of {sorted(OBJECTIVES)}, and rank / tails are for lightgbm")


def code_fingerprint() -> str:
    """Hash of the source of everything training rows and predictions depend on (features, labels, panel building,
    universe filters, training). Part of the cache keys, so a changed feature or label is never served from cache."""
    global _FP
    if _FP is None:
        root = os.path.dirname(os.path.abspath(__file__)); h = hashlib.sha256()
        files = [os.path.join("features", f) for f in sorted(os.listdir(os.path.join(root, "features"))) if f.endswith(".py")]
        files += ["labels.py", "train.py", "models.py", os.path.join("data", "panel.py"), os.path.join("data", "universe.py"),
                  os.path.join("strategy", "build.py"), os.path.join("strategy", "expr.py"), "util.py",
                  os.path.join("validation", "__init__.py"), os.path.join("validation", "splits.py")]   # walk-forward blocks, purge
        for f in files:
            h.update(f.encode()); h.update(open(os.path.join(root, f), "rb").read())
        _FP = h.hexdigest()[:16]
    return _FP


_LIBS = None


def lib_versions() -> dict:
    """Versions of the libraries training rows and predictions depend on. Different versions can give different
    floating-point results, so they are part of the cache keys and a job refuses to run under other versions."""
    global _LIBS
    if _LIBS is None:
        import numpy, pandas, pyarrow
        v = {"numpy": numpy.__version__, "pandas": pandas.__version__, "pyarrow": pyarrow.__version__}
        for mod, name in (("lightgbm", "lightgbm"), ("sklearn", "scikit-learn")):
            try:
                v[name] = __import__(mod).__version__
            except ImportError:
                v[name] = None
        _LIBS = v
    return dict(_LIBS)


def columns(features: dict, bpd: int = 6) -> list:
    """[(name, feature, params)]. A column whose feature is "expr" is a formula in the strategy language
    (params {"expr": "..."}), evaluated causally like a strategy's signal. bpd: bars per day of the strategy's bar
    (the formula's lookback limits are in days)."""
    if "set" in features:
        return SETS[features["set"]](**features.get("params", {}))
    out = [tuple(c) for c in features["columns"]]
    from .strategy import expr as E
    for c in out:
        if len(c) != 3 or not isinstance(c[2], dict):
            raise ValueError(f"a feature column is [name, feature, {{params}}], got {list(c)!r}")
        name, f, p = c
        if f == "expr":
            E.parse(p["expr"], bpd)                                # refuse a bad formula before any training
        else:                                                      # a registered feature: its signature and lookback limits
            E.parse(f"{f}(" + ", ".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in p.items()) + ")", bpd)
    return out


def values(cx: Context, f: str, p: dict) -> np.ndarray:
    """One feature column on a Context: a registered feature, or a formula (f == "expr")."""
    if f == "expr":
        from .strategy import expr as E
        x = np.asarray(E.evaluate(E.parse(p["expr"], cx.bpd), cx), float)
        return np.broadcast_to(x, cx.panel.shape) if x.ndim == 0 else x
    v = cx.get(f, **p)
    return np.broadcast_to(np.asarray(v)[:, None], cx.panel.shape) if np.ndim(v) == 1 else v     # per-bar features (factor_ret, alt_ret)


def _universe(panel, uni: dict):
    from .strategy.build import universe_mask
    return universe_mask({"universe": uni}, panel)


def rows(store, data_spec: dict, universe: dict, cols: list, label_spec: dict | None, rows_from: str | None, rows_to: str | None,
         factor: str, panel=None, cache: bool = True, labels_to: str | None = None) -> dict:
    """labels_to: no label may read a price at or after this time (the end of the data the model may learn from,
    e.g. the end of the development period when the panel runs on into a confirmation window). rows_to alone only
    selects rows: consecutive chunks of one history (rows_to = the next chunk's rows_from) keep labels that look across
    the boundary, as the research did."""
    from .data import snapshot as snap
    key = hash_obj({"data": data_spec, "universe": universe, "cols": cols, "label": label_spec, "from": rows_from, "to": rows_to, "factor": factor,
                    **({"labels_to": labels_to} if labels_to else {}),
                    "snapshot": snap.load(store, data_spec["snapshot"])["content_hash"], "code": code_fingerprint(),
                    "libs": {k: v for k, v in lib_versions().items() if k in ("numpy", "pandas", "pyarrow")}, "v": 3})[:16]
    path = os.path.join(store.root, "cache", "rows", f"{key}.npz")
    if cache and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        try:
            os.utime(path)                                         # read now: the cache drops the files unread longest
        except OSError:
            pass
        return {k: z[k] for k in z.files}
    pn = panel if panel is not None else P.build(store, data_spec)
    mv = pn.main_view()
    cx = Context(mv, _universe(mv, universe), factor)
    m = cx.universe.copy()
    t = mv.times
    if rows_from:
        m &= (t >= to_ns(rows_from))[:, None]
    if rows_to:
        m &= (t < to_ns(rows_to))[:, None]
    ti, ii = np.nonzero(m)
    X = np.empty((len(ti), len(cols)), dtype=np.float32)
    shared = {"ret", "lret", "sigma", "beta", "beta_btc2", "beta_alt2", "alt_ret", "factor_ret"}   # cheap bases many columns are built from
    for j, (_, f, p) in enumerate(cols):
        X[:, j] = values(cx, f, p)[ti, ii]
        # the column is taken: neither its full array nor those it was built from (a rank is built from its raw input)
        # stay cached with the 60 others; a later column that needs one computes it again, identically
        for k in [k for k in cx.cache if k[0] not in shared]:
            del cx.cache[k]
    X[~np.isfinite(X)] = np.nan
    out = {"X": X, "t": t[ti], "ins": np.array(mv.instruments)[ii].astype(str)}
    out["y"] = LB.compute(cx, label_spec)[ti, ii].astype(np.float32) if label_spec else np.full(len(ti), np.nan, np.float32)
    if labels_to and label_spec:                                   # no label reads a price from labels_to on, whatever the panel holds
        h = int(label_spec.get("bars", 1)) * BAR_NS[mv.bar]
        out["y"][out["t"] + h >= to_ns(labels_to)] = np.nan
    del cx; gc.collect()
    if cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.npz"      # workers computing the same rows never share a temporary file
        np.savez(tmp, **out); os.replace(tmp, path)
        prune_rows(os.path.dirname(path))
    return out


ROWS_CACHE_GB = float(os.environ.get("BT_ROWS_CACHE_GB", "40"))


def prune_rows(d: str, cap_gb: float | None = None) -> int:
    """Keep the training-row cache under a size cap (default 40 GB, BT_ROWS_CACHE_GB): the files read or written longest
    ago go first. The cache only saves recomputation; anything dropped is rebuilt on demand. Returns the files removed."""
    cap = (ROWS_CACHE_GB if cap_gb is None else cap_gb) * 1e9; fs = []
    try:
        for f in os.listdir(d):
            if f.endswith(".npz") and ".tmp." not in f:
                st = os.stat(os.path.join(d, f)); fs.append((st.st_mtime, st.st_size, f))
    except OSError:
        return 0
    tot = sum(x[1] for x in fs); n = 0
    for _, size, f in sorted(fs):
        if tot <= cap:
            break
        try:
            os.remove(os.path.join(d, f)); tot -= size; n += 1
        except OSError:                                            # another worker removed it
            pass
    return n


def blocks(start_ns: int, end_ns: int, every_ns: int) -> list[tuple[int, int]]:
    if every_ns <= 0:
        raise ValueError("refit.every must be a positive duration")
    out, s = [], start_ns
    while s < end_ns:
        out.append((s, min(s + every_ns, end_ns))); s += every_ns
    return out


def _bar_groups(t: np.ndarray):
    """Rows ordered by bar, and each bar's row count (LightGBM's ranking groups)."""
    o = np.argsort(t, kind="stable"); _, counts = np.unique(t[o], return_counts=True)
    return o, counts


def _bar_quantile(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each row's position of its label within its bar, in (0, 1]."""
    return pd.Series(y).groupby(t).rank(pct=True).to_numpy()


def _fit_mlp(model: dict, Xtr, ytr, seeds) -> tuple[list, list[str]]:
    """A small fully connected network on standardised inputs (a missing value is the training mean; inputs clipped at
    5 deviations), Huber loss on the label. Stored as plain lists; predicted with numpy."""
    import torch
    extra = set(model.get("params", {})) - MLP_PARAMS
    if extra:
        raise ValueError(f"mlp takes only {sorted(MLP_PARAMS)}, not {sorted(extra)}")
    pr = {"hidden": [64, 32], "epochs": 5, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1, "batch": 4096, **model.get("params", {})}
    X = np.asarray(Xtr, np.float32); y = np.asarray(ytr, np.float32)
    mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0); mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32); sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype(np.float32)
    Z = torch.from_numpy(np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -5, 5)); Y = torch.from_numpy(y); ms, texts = [], []
    torch.set_num_threads(2)
    for seed in seeds:
        torch.manual_seed(int(seed)); g = torch.Generator().manual_seed(int(seed)); dims = [Z.shape[1], *pr["hidden"], 1]; layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.append(torch.nn.Linear(a, b))
            if b != 1:
                layers += [torch.nn.ReLU(), torch.nn.Dropout(pr["dropout"])]
        net = torch.nn.Sequential(*layers); opt = torch.optim.AdamW(net.parameters(), lr=pr["lr"], weight_decay=pr["weight_decay"]); loss = torch.nn.HuberLoss()
        for _ in range(int(pr["epochs"])):
            net.train(); perm = torch.randperm(len(Z), generator=g)
            for i in range(0, len(Z), int(pr["batch"])):
                j = perm[i:i + int(pr["batch"])]; opt.zero_grad(); loss(net(Z[j]).squeeze(1), Y[j]).backward(); opt.step()
        lin = [l for l in net if isinstance(l, torch.nn.Linear)]
        m = {"type": "mlp", "mean": mu.tolist(), "std": sd.tolist(), "layers": [[l.weight.detach().numpy().round(6).tolist(), l.bias.detach().numpy().round(6).tolist()] for l in lin]}
        ms.append(m); texts.append(json.dumps(m))
    return ms, texts


def _fit(model: dict, Xtr, ytr, seeds, t=None) -> tuple[list, list[str]]:
    """Fitted models (one per seed; one for ridge, which has no randomness) and their texts (saved with each fit).
    t: each training row's bar time, needed by the objectives that read a label's place within its bar."""
    bad = SEED_KEYS & set(model.get("params", {}))
    if bad:
        raise ValueError(f"model params {sorted(bad)}: seeds are set by the seeds list (one model per seed), not in params")
    if not len(seeds):
        raise ValueError("at least one seed is needed")
    if model.get("type", "lightgbm") == "ridge":
        extra = set(model.get("params", {})) - RIDGE_PARAMS
        if extra:
            raise ValueError(f"ridge takes only {sorted(RIDGE_PARAMS)}, not {sorted(extra)}")
        X = np.asarray(Xtr, float); y = np.asarray(ytr, float)
        mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0); mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Z = np.nan_to_num((X - mu) / sd, nan=0.0)                  # a missing value is the training mean
        alpha = float(model.get("params", {}).get("alpha", 1.0)) * len(Z)
        b0 = float(y.mean()); coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - b0))
        m = {"type": "ridge", "mean": mu.tolist(), "std": sd.tolist(), "coef": coef.tolist(), "intercept": b0, "alpha": alpha / len(Z)}
        return [m], [json.dumps(m)]
    if model.get("type", "lightgbm") == "mlp":
        return _fit_mlp(model, Xtr, ytr, seeds)
    import lightgbm as lgb
    params = dict(DEFAULT_LGB, **model.get("params", {})); obj = model.get("objective", "regression")
    if obj == "regression":
        ms = [lgb.LGBMRegressor(random_state=s, **params).fit(Xtr, ytr) for s in seeds]
    else:
        if t is None:
            raise ValueError(f"objective {obj!r} needs the bar time of each training row")
        t = np.asarray(t); q = _bar_quantile(t, np.asarray(ytr, float))
        if obj == "rank":                                         # LambdaRank on each bar: relevance = the tenth of the bar the label falls in (0 worst .. 9 best)
            o, counts = _bar_groups(t); rel = np.minimum((q * 10).astype(int), 9)
            ms = [lgb.LGBMRanker(objective="lambdarank", label_gain=list(range(10)), lambdarank_truncation_level=20, random_state=s, **params).fit(Xtr[o], rel[o], group=counts) for s in seeds]
        else:                                                     # three classes: bottom fifth, middle, top fifth of the bar; the score is P(top) - P(bottom)
            cls = np.where(q > 0.8, 2, np.where(q <= 0.2, 0, 1))
            ms = [lgb.LGBMClassifier(objective="multiclass", num_class=3, random_state=s, **params).fit(Xtr, cls) for s in seeds]
    return ms, [m.booster_.model_to_string() for m in ms]


def _predict(models: list, Xte) -> np.ndarray:
    out = np.zeros(len(Xte))
    for m in models:
        if isinstance(m, dict) and m.get("type") == "mlp":
            h = np.clip(np.nan_to_num((np.asarray(Xte, float) - np.array(m["mean"])) / np.array(m["std"]), nan=0.0), -5, 5)
            for i, (W, b) in enumerate(m["layers"]):
                h = h @ np.array(W).T + np.array(b)
                if i < len(m["layers"]) - 1:
                    h = np.maximum(h, 0.0)
            out += h[:, 0]
        elif isinstance(m, dict):
            Z = np.nan_to_num((np.asarray(Xte, float) - np.array(m["mean"])) / np.array(m["std"]), nan=0.0)
            out += Z @ np.array(m["coef"]) + m["intercept"]
        else:
            p = m.booster_.predict(Xte)                            # the raw model: a value, a ranking score, or class probabilities
            out += p[:, -1] - p[:, 0] if p.ndim == 2 else p
    return out / len(models)


def _fit_predict(model: dict, Xtr, ytr, Xte, seeds, t=None) -> tuple[np.ndarray, list[str]]:
    ms, texts = _fit(model, Xtr, ytr, seeds, t)
    return _predict(ms, Xte), texts


def walk_forward(store, model: dict, train: dict, test: dict, blk: list, purge_ns: int, subsample_bars: int | None,
                 bar_ns: int, seeds=(0, 1, 2), min_train_rows: int = 5000, log=None, save_fits: bool = True,
                 train_window_ns: int | None = None, listed: dict | None = None) -> tuple[np.ndarray, list]:
    """Returns (predictions aligned with test rows, [{block, train_rows, test_rows, fit}]).
    listed: {asset: time it was first listed on the venue the model trades} - a fit trains only on rows of coins listed
    there BEFORE that fit's block starts (all of their history), never on coins listed later."""
    if model.get("type", "lightgbm") not in MODEL_TYPES:
        raise ValueError(f"model type {model.get('type')!r} is not registered")
    pred = np.full(len(test["t"]), np.nan); info = []; last = (None, None, None, None)   # (training rows, models, texts, fit id)
    sub = np.isfinite(train["y"])
    if listed is not None:
        from .data.panel import asset_of
        amap = {str(k).upper(): int(v) for k, v in listed.items()}
        uniq, inv = np.unique(train["ins"].astype(str), return_inverse=True)
        lt = np.array([amap.get(asset_of(i, {}).upper(), np.iinfo(np.int64).max) for i in uniq], np.int64)[inv]
    if subsample_bars:
        sub &= (train["t"] // bar_ns) % subsample_bars == 0
    for k, (s, e) in enumerate(blk):
        tr = sub & (train["t"] <= s - purge_ns)
        if listed is not None:
            tr &= lt < s
        if train_window_ns:
            tr &= train["t"] > s - purge_ns - train_window_ns
        te = (test["t"] >= s) & (test["t"] < e)
        if tr.sum() < min_train_rows or te.sum() == 0:
            continue
        key = hashlib.sha256(np.flatnonzero(tr).tobytes()).hexdigest()
        if key == last[0]:                                        # same training rows as the block before: the same models
            pred[te] = _predict(last[1], test["X"][te])
            info.append({"block": [int(s), int(e)], "train_rows": int(tr.sum()), "test_rows": int(te.sum()), "fit": last[3], "reused": True})
            if log:
                log(f"  block {k + 1}/{len(blk)} {pd.Timestamp(s, tz='UTC').date()}: training rows unchanged, previous fit reused")
            continue
        ms, texts = _fit(model, train["X"][tr], train["y"][tr], seeds, train["t"][tr])
        pred[te] = _predict(ms, test["X"][te])
        fit_id = None
        if save_fits:
            fit_id = hashlib.sha256("".join(texts).encode()).hexdigest()[:16]
            d = os.path.join(store.root, "models", "fits", fit_id)
            if not os.path.exists(d):                             # the same fit from two workers: one rename wins, both are identical
                tmp = f"{d}.{os.getpid()}.{threading.get_ident()}.tmp"
                os.makedirs(tmp, exist_ok=True)
                for i, txt in enumerate(texts):
                    open(os.path.join(tmp, f"seed{seeds[i]}.txt"), "w").write(txt)
                try:
                    os.replace(tmp, d)
                except OSError:
                    if not os.path.isdir(d):
                        raise
                    shutil.rmtree(tmp, ignore_errors=True)
        info.append({"block": [int(s), int(e)], "train_rows": int(tr.sum()), "test_rows": int(te.sum()), "fit": fit_id})
        last = (key, ms, texts, fit_id)
        if log:
            log(f"  refit {k + 1}/{len(blk)} {pd.Timestamp(s, tz='UTC').date()} train {int(tr.sum())} test {int(te.sum())}")
    return pred, info
