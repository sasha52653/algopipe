"""Short descriptions of a strategy file: the features it uses and its book in one line."""
from __future__ import annotations
import json, re
from bt.features import FEATURES


def _columns(s: dict) -> list:
    ms = ((s or {}).get("signal") or {}).get("model_spec") or {}
    return list((ms.get("features") or {}).get("columns") or [])


def _names(txt: str) -> set:
    """Registered feature names in a formula, written with or without parentheses (sigma, sigma(days=14)); keyword
    names (bars=) and quoted field names are not features."""
    txt = re.sub(r"'[^']*'|\"[^\"]*\"", " ", txt)
    return {m for m in re.findall(r"(?<![A-Za-z_0-9.])([A-Za-z_][A-Za-z_0-9]*)(?!\s*=)", txt) if m in FEATURES}


def features_of(s: dict) -> set:
    sig = (s or {}).get("signal") or {}
    out = _names(str(sig.get("expr") or "") + " " + str(((s or {}).get("portfolio") or {}).get("when") or ""))
    out |= {st["by"] for st in sig.get("post") or [] if isinstance(st, dict) and st.get("by") in FEATURES}
    for c in _columns(s):
        if len(c) >= 2 and c[1] == "expr":
            out |= _names(str((c[2] if len(c) > 2 else {}).get("expr", "")))
        elif len(c) >= 2 and c[1] in FEATURES:
            out.add(c[1])
    return out


def signal_text(s: dict) -> str:
    """The signal in one line: the formula, or for a model its type, label and inputs."""
    sig = (s or {}).get("signal") or {}
    if sig.get("type") == "model" and sig.get("model_spec"):
        ms = sig["model_spec"]; lab = ms.get("label") or {}
        cols = []
        for c in _columns(s):
            p = c[2] if len(c) > 2 else {}
            cols.append(f"{c[0]}={p.get('expr')}" if c[1] == "expr" else f"{c[0]}={c[1]}({', '.join(f'{k}={v}' for k, v in p.items())})")
        ins = ", ".join(cols) or f"feature set {(ms.get('features') or {}).get('set')}"
        return f"model {ms.get('type', 'lightgbm')} {json.dumps(ms.get('params') or {})} predicting {lab.get('name')} over {lab.get('bars')} bars from: {ins}"
    return str(sig.get("expr") or ((s or {}).get("portfolio") or {}).get("when") or "")


def book_of(s: dict) -> str:
    pf = (s or {}).get("portfolio") or {}; u = (s or {}).get("universe") or {}
    if pf.get("type") == "top_bottom":
        b = f"top_bottom {pf.get('n_long')}/{pf.get('n_short')}"
    elif pf.get("type") == "basket":
        b = f"basket {pf.get('side', 'short')}" + (f" hedge {pf['hedge'].get('instrument', 'factor')}" if pf.get("hedge") else "")
    else:
        b = str(pf.get("type"))
    uni = ",".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in u.items() if k not in ("venue", "kind"))
    risk = ",".join(r.get("rule", "?") for r in (s or {}).get("risk") or [])
    return f"{b} hold {pf.get('hold_bars', 1)} | universe {uni}" + (f" | risk {risk}" if risk else "")
