"""Window generation for validation schemes. Durations: '90d', '12w', '500bars'."""
from __future__ import annotations
import re
import pandas as pd
from ..util import BAR_NS, to_ns

DAY = 86400 * 10**9


def duration_ns(s, bar: str) -> int:
    m = re.fullmatch(r"(\d+)(d|w|bars)", str(s).strip())
    if not m:
        raise ValueError(f"duration {s!r}: use e.g. 90d, 12w or 500bars")
    n, u = int(m.group(1)), m.group(2)
    return n * {"d": DAY, "w": 7 * DAY, "bars": BAR_NS[bar]}[u]


def iso(t: int) -> str:
    return pd.Timestamp(t, tz="UTC").strftime("%Y-%m-%d %H:%M")


def _w(name, data, t0, t1, groups, overrides=None, segments=None):
    return {"name": name, "data": data, "from": iso(t0), "to": iso(t1) if t1 is not None else None, "t0": t0, "t1": t1,
            "groups": groups, "overrides": overrides or {}, "segments": segments or [(t0, t1)]}


def make(split: dict, bar: str) -> tuple[list[dict], dict, str]:
    """Returns (windows, groups {name: [window names]}, primary group name)."""
    kind = split["type"]; out = []
    datas = split.get("data") if isinstance(split.get("data"), list) else [split.get("data")]
    pre = (lambda d, n: f"{d}:{n}") if len(datas) > 1 else (lambda d, n: n)
    for d in datas:
        if kind == "dev_confirm":
            dv = split["dev"]
            out.append(_w(dv.get("name", "dev"), dv.get("data", d), to_ns(dv["from"]), to_ns(dv["to"]) if dv.get("to") else None, ["dev"], dv.get("overrides")))
            for i, c in enumerate(split["confirm"], 1):
                out.append(_w(c.get("name", f"confirm_{i}"), c.get("data", d), to_ns(c["from"]), to_ns(c["to"]) if c.get("to") else None, ["confirm"], c.get("overrides")))
            if len(datas) == 1:
                break
        elif kind == "holdout":
            a, b, c = to_ns(split["from"]), to_ns(split["test_from"]), to_ns(split["to"]) if split.get("to") else None
            out += [_w(pre(d, "train"), d, a, b, ["train"]), _w(pre(d, "test"), d, b, c, ["test"])]
        elif kind == "walk_forward":
            a, z = to_ns(split["from"]), to_ns(split["to"])
            test = duration_ns(split["test"], bar); step = duration_ns(split.get("step", split["test"]), bar)
            if test <= 0 or step <= 0:
                raise ValueError("walk_forward: test and step must be positive durations")
            tr = split.get("train", "expanding")
            first = a + (duration_ns(split["min_train"], bar) if split.get("min_train") else (duration_ns(tr, bar) if tr != "expanding" else test))
            s, k = first, 1
            while s < z:
                e = min(s + test, z)
                t0 = a if tr == "expanding" else max(a, s - duration_ns(tr, bar))     # never before the split starts
                out.append(_w(pre(d, f"train_{k}"), d, t0, s, ["trains", f"step_{k}"]))
                out.append(_w(pre(d, f"test_{k}"), d, s, e, ["tests", f"step_{k}"]))
                s += step; k += 1
        elif kind == "purged_kfold":
            a, z = to_ns(split["from"]), to_ns(split["to"]); k = int(split["k"]); emb = duration_ns(split.get("embargo", "0d"), bar)
            edges = [a + (z - a) * i // k for i in range(k + 1)]
            for i in range(k):
                t0, t1 = edges[i], edges[i + 1]
                segs = [(x0, x1) for x0, x1 in ((a, t0 - emb), (t1 + emb, z)) if x1 > x0]
                out.append(_w(pre(d, f"fold_{i + 1}"), d, t0, t1, ["folds", f"step_{i + 1}"]))
                out.append(_w(pre(d, f"train_{i + 1}"), d, min(s[0] for s in segs), max(s[1] for s in segs), ["trains", f"step_{i + 1}"], segments=segs))
        elif kind == "regimes":
            for n, (f, t) in split["windows"].items():
                out.append(_w(pre(d, n), d, to_ns(f), to_ns(t) if t else None, ["regimes", n]))
        else:
            raise ValueError(f"split type {kind!r}")
    groups = {}
    for w in out:
        for g in w["groups"] + ["windows"]:
            groups.setdefault(g, []).append(w["name"])
    primary = {"dev_confirm": "confirm", "holdout": "test", "walk_forward": "tests", "purged_kfold": "folds", "regimes": "regimes"}[kind]
    return out, groups, primary
