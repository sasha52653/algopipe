"""Short descriptions of a strategy file: the features it uses and its book in one line."""
from __future__ import annotations
import re
from bt.features import FEATURES


def features_of(s: dict) -> set:
    txt = str(((s or {}).get("signal") or {}).get("expr") or "") + " " + str(((s or {}).get("portfolio") or {}).get("when") or "")
    return {m for m in re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", txt) if m in FEATURES}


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
