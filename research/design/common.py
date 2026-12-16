"""Model design rounds: what a candidate may change, and how a change is applied to the baseline."""
import copy, json

LABEL_KEYS = {"bars", "clip", "demean_within"}
PORT_KEYS = {"n_long", "n_short", "hold_bars", "weight"}
CHANGE_KEYS = {"add_columns", "drop_columns", "label", "params", "model_type", "portfolio"}
LGB = {"n_estimators": (10, 500), "learning_rate": (0.005, 0.2), "num_leaves": (2, 63), "max_depth": (1, 8), "min_child_samples": (100, 100000),
       "colsample_bytree": (0.2, 1.0), "subsample": (0.3, 1.0), "subsample_freq": (0, 10), "reg_lambda": (0.0, 1000.0)}
NOT_PORTABLE = ("liq(", "open_flow(", "close_flow(", "ext(", "ls_ratio", "ls_chg", "taker_ls", "oi_chg", "oi_turn", "spread", "prem(", "fund_gap", "px_gap", "unlock", "listing_age")


def apply(base: dict, ch: dict) -> dict:
    """The baseline with one candidate's change; raises ValueError with the reason when the change is not allowed.
    "_drop" (column names) is applied after the harness has written the columns out."""
    if not isinstance(ch, dict) or not ch or set(ch) - CHANGE_KEYS:
        raise ValueError(f"\"change\" takes only {sorted(CHANGE_KEYS)} and needs at least one")
    s = copy.deepcopy(base); ms = s["signal"]["model_spec"]
    add = ch.get("add_columns") or []
    if len(add) > 6:
        raise ValueError("at most 6 added columns")
    for c in add:
        if not (isinstance(c, list) and len(c) == 3 and isinstance(c[2], dict)):
            raise ValueError(f"a column is [name, feature, {{params}}], got {c!r}")
        txt = json.dumps(c[1:])
        bad = [w for w in NOT_PORTABLE if w.rstrip("(") in txt]
        if bad:
            raise ValueError(f"column {c[0]}: {bad[0].rstrip('(')} does not exist on both exchanges (use prices, volume, taker flow and funding)")
    if add:
        ms["features"] = dict(ms["features"], columns=[list(c) for c in add])
    lab = ch.get("label") or {}
    if set(lab) - LABEL_KEYS:
        raise ValueError(f"the label change takes only {sorted(LABEL_KEYS)}")
    if lab:
        new = {**ms["label"], **lab}
        if new.get("demean_within") is None:
            new.pop("demean_within", None)
        if not 6 <= int(new["bars"]) <= 42:
            raise ValueError("label bars 6..42")
        ms["label"] = new
    if ch.get("model_type") not in (None, "lightgbm", "ridge"):
        raise ValueError("model_type is lightgbm or ridge")
    pr = ch.get("params") or {}
    if ch.get("model_type") == "ridge":
        if set(pr) - {"alpha"}:
            raise ValueError("ridge takes only alpha")
        ms["type"] = "ridge"; ms["params"] = {"alpha": float(pr.get("alpha", 1.0))}
    elif pr:
        for k, v in pr.items():
            if k not in LGB or not LGB[k][0] <= v <= LGB[k][1]:
                raise ValueError(f"param {k}={v!r}: allowed {', '.join(f'{a} {lo:g}..{hi:g}' for a, (lo, hi) in LGB.items())}")
        ms["params"] = {**ms["params"], **pr}
    po = ch.get("portfolio") or {}
    if set(po) - PORT_KEYS:
        raise ValueError(f"the portfolio change takes only {sorted(PORT_KEYS)}")
    if po:
        p = {**s["portfolio"], **po}
        if not (3 <= int(p["n_long"]) <= 15 and 3 <= int(p["n_short"]) <= 15 and 6 <= int(p["hold_bars"]) <= 42 and p["weight"] in ("equal", "inverse_vol", "signal")):
            raise ValueError("portfolio: n_long and n_short 3..15, hold_bars 6..42, weight equal | inverse_vol | signal")
        s["portfolio"] = p
    drop = list(ch.get("drop_columns") or [])
    if len(drop) > 30:
        raise ValueError("at most 30 dropped columns")
    s["_drop"] = drop
    return s


def fill(P, s: dict) -> dict:
    """The harness's part (columns written out, training data, seeds), then the dropped columns taken out."""
    s = copy.deepcopy(s); drop = s.pop("_drop", [])
    f = P.ml_fill(s); cols = f["signal"]["model_spec"]["features"]["columns"]; names = [c[0] for c in cols]
    miss = [d for d in drop if d not in names]
    if miss:
        raise ValueError(f"dropped columns not in the model: {miss}")
    f["signal"]["model_spec"]["features"]["columns"] = [c for c in cols if c[0] not in drop]
    if len(f["signal"]["model_spec"]["features"]["columns"]) < 10:
        raise ValueError("fewer than 10 columns left")
    return f
