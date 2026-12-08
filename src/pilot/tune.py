"""Ideas with a parameter grid, tuned walk-forward.

The council proposes an IDEA: a strategy template with named parameters ("$L" placeholders) and a small grid of values
for each. The backtester, not a model, does the tuning:

  variants    every combination of the grid, each run on the development period (unrecorded backtests)
  breadth     the idea must be broadly profitable: at least `breadth` of the variants earn money over development.
              A real effect shows across the grid; a fitted one is a single spike
  walk-forward  every `every_days` the variant with the best t over the trailing `lookback_days` is picked and traded
              until the next pick (a switch pays a full turnover). The stitched returns are out of sample for the
              parameters: this TUNED result is what the development gate and the year rules judge
  the pick    the variant picked at the end of development is the idea's strategy: it has the recorded development
              run, goes to validation (one shot per idea) and, if it passes, to paper trading

An idea can be implemented again (another formula, universe or book under the same idea name) as often as the council
likes on development; once one implementation has been sent to validation the idea is closed."""
from __future__ import annotations
import copy, itertools, math, re
import numpy as np, pandas as pd

PLACE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
DEFAULT = {"min_variants": 4, "max_variants": 16, "max_params": 4, "every_days": 91, "min_history_days": 180, "lookback_days": 365,
           "min_obs": 60, "breadth": 0.6}

ANSWER = """IDEAS AND GRIDS. You propose an IDEA, not a finished strategy: the strategy file with named parameters and a small grid of
values for each. Write a parameter as "$NAME" where its value goes: as a whole JSON value ("hold_bars": "$H") or inside a
formula ("expr": "-mom(bars=$L)"). Give 2 to {max_params} parameters with 2 to 5 values each, {min_variants} to {max_variants} combinations in
all; choose the values an honest researcher would consider before seeing any result (a sensible range, evenly spread), not
values around a known optimum. Parameters are for numbers that could reasonably differ between market regimes (lookbacks,
holding periods, thresholds, the number of names); the idea itself (which inputs, which direction, which book) is fixed.
The backtester then does the tuning, mechanically:
- it runs every combination on development; the idea must be BROADLY profitable (at least {breadth:.0%} of the combinations earn
  money): a real effect shows across the grid, a fitted one is a single spike;
- walk-forward, every {every_days} days it picks the combination with the best t over the trailing {lookback_days} days and trades it until
  the next pick. This TUNED result is out of sample for the parameters, and it is what the development gate and the year
  rules judge. The combination picked at the end of development is the idea's strategy from then on.
A learned model is already retrained walk-forward: give it with plain numbers and no grid.
Name the idea ("idea": a short stable name). To implement an idea again in a different way (another formula for the same
mechanism, another universe or book), reuse its name exactly. An idea gets ONE validation shot: the first implementation that
passes development is sent, and the idea is then closed, whatever the outcome.

Answer with one JSON object and nothing else:
{{"idea": "<short name of the idea>", "hypothesis": "<why this should earn money, 1-3 sentences>",
 "differs_from_earlier": "<how it differs from earlier ideas, or from the earlier implementations of this idea>",
 "strategy": {{<the strategy file, with "$NAME" parameters>}}, "grid": {{"<NAME>": [<values>], ...}}}}
Example of the format: "strategy": {{..., "signal": {{"type": "expression", "expr": "-mom(bars=$L)"}}, "portfolio": {{..., "hold_bars": "$H"}}}},
"grid": {{"L": [6, 18, 42], "H": [6, 18, 42]}}"""


def spec_of(cfg: dict) -> dict:
    t = cfg.get("tune")
    return {**DEFAULT, **(t if isinstance(t, dict) else {})}


def answer_text(cfg: dict) -> str:
    return ANSWER.format(**spec_of(cfg))


def idea_key(name) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()


def places(o) -> set:
    """The parameter names used anywhere in a JSON value."""
    if isinstance(o, str):
        return set(PLACE.findall(o))
    if isinstance(o, dict):
        return set().union(*[places(v) for v in o.values()]) if o else set()
    if isinstance(o, list):
        return set().union(*[places(v) for v in o]) if o else set()
    return set()


def _fmt(v) -> str:
    return str(int(v)) if isinstance(v, float) and v == int(v) else (v if isinstance(v, str) else repr(v))


def _sub(o, combo: dict):
    if isinstance(o, str):
        m = PLACE.fullmatch(o)
        if m and m.group(1) in combo:
            return combo[m.group(1)]                                          # a whole value keeps its type
        return PLACE.sub(lambda m: _fmt(combo[m.group(1)]) if m.group(1) in combo else m.group(0), o)
    if isinstance(o, dict):
        return {k: _sub(v, combo) for k, v in o.items()}
    if isinstance(o, list):
        return [_sub(v, combo) for v in o]
    return o


def check_grid(template: dict, grid, spec: dict) -> str | None:
    if not isinstance(grid, dict) or not grid:
        return "an idea needs a 'grid': {\"NAME\": [values], ...} for the \"$NAME\" parameters of the strategy"
    for k, v in grid.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            return f"grid parameter name {k!r} must be letters, digits and underscores"
        if not isinstance(v, list) or not 2 <= len(v) <= 5 or any(isinstance(x, (dict, list)) or x is None for x in v) or len({_fmt(x) for x in v}) != len(v):
            return f"grid parameter {k}: give 2 to 5 different plain values (numbers or strings)"
    used = places({k: v for k, v in template.items() if k != "name"})
    if used - set(grid):
        return f"the strategy uses parameters that the grid does not define: {', '.join('$' + x for x in sorted(used - set(grid)))}"
    if set(grid) - used:
        return f"the grid defines parameters that the strategy does not use: {', '.join(sorted(set(grid) - used))} (write them as \"$NAME\" in the strategy)"
    if len(grid) > int(spec["max_params"]):
        return f"at most {spec['max_params']} parameters"
    n = math.prod(len(v) for v in grid.values())
    if not int(spec["min_variants"]) <= n <= int(spec["max_variants"]):
        return f"the grid has {n} combinations; it must have {spec['min_variants']} to {spec['max_variants']}"
    if "$" in str(template.get("bar")) or "$" in str((template.get("universe") or {}).get("venue")):
        return "the bar and the venue cannot be parameters"
    return None


def combo_text(combo: dict) -> str:
    return ", ".join(f"{k}={_fmt(v)}" for k, v in combo.items())


def expand(template: dict, grid: dict) -> list[tuple[dict, dict]]:
    """[(combination, strategy)] for every combination of the grid, in the grid's order."""
    out = []
    for vals in itertools.product(*grid.values()):
        combo = dict(zip(grid, vals)); s = _sub(copy.deepcopy(template), combo)
        s["name"] = f"{str(template.get('name', 'idea'))[:60]} [{combo_text(combo)}]"
        out.append((combo, s))
    return out


def _t(x: np.ndarray, min_obs: int) -> float:
    x = x[np.isfinite(x)]
    if len(x) < min_obs or x.std() == 0:
        return -np.inf
    return float(x.mean() / x.std() * math.sqrt(len(x)))


def walk_forward(D: pd.DataFrame, spec: dict, switch_cost: float = 0.0) -> dict:
    """D: daily net returns, one column per variant, indexed by day number. Every every_days the column with the best t
    over the trailing lookback_days (before that day) is picked and its returns are taken until the next pick; a change
    of pick costs switch_cost on its first day. {series, picks: [{day, pick}], switches, final} or {error}. final is
    the pick at the end of the data (it trades nothing here: it is what would trade next)."""
    D = D.sort_index(); idx = D.index.to_numpy(); X = D.to_numpy(float)
    if not len(idx):
        return {"error": "no development returns to tune on"}
    every, look, mino = int(spec["every_days"]), int(spec["lookback_days"]), int(spec["min_obs"])
    b = int(idx[0]) + int(spec["min_history_days"]); end = int(idx[-1]) + 1
    parts, picks, prev, sw = [], [], None, 0

    def pick_at(day):
        w = (idx >= day - look) & (idx < day)
        sc = [_t(X[w, j], mino) for j in range(X.shape[1])]
        j = int(np.argmax(sc))
        return None if not np.isfinite(sc[j]) else (prev if prev is not None and sc[prev] == sc[j] else j)

    while b < end:
        j = pick_at(b); seg = (idx >= b) & (idx < b + every)
        if j is not None and seg.any():
            x = np.nan_to_num(X[seg, j], nan=0.0).copy()
            if prev is not None and j != prev:
                x[0] -= switch_cost; sw += 1
            parts.append(pd.Series(x, index=idx[seg])); picks.append({"day": int(b), "pick": j}); prev = j
        b += every
    if not parts:
        return {"error": f"the development period is too short to tune walk-forward (needs {spec['min_history_days']} days of history "
                         f"with at least {mino} days of returns before the first pick)"}
    final = pick_at(end)
    return {"series": pd.concat(parts), "picks": picks, "switches": sw, "final": prev if final is None else final}


def metrics(x: pd.Series) -> dict:
    """The tuned result in the gate's terms: net %/yr, Sharpe and t from daily returns."""
    x = x.dropna(); n = len(x)
    if n < 2 or x.std() == 0:
        return {"days": n, "net": 0.0, "sharpe": 0.0, "tstat": 0.0, "maxdd": 0.0}
    eq = x.cumsum()
    return {"days": n, "net": round(float(x.mean() * 365 * 100), 2), "sharpe": round(float(x.mean() / x.std() * math.sqrt(365)), 3),
            "tstat": round(float(x.mean() / x.std() * math.sqrt(n)), 2), "maxdd": round(float((eq.cummax() - eq).max() * 100), 1)}


def by_year(x: pd.Series) -> dict:
    y = pd.to_datetime(x.index.to_numpy(), unit="D").year
    return {str(k): round(float(v.mean() * 365 * 100), 1) for k, v in x.groupby(y) if len(v) >= 7}


def as_bars(x: pd.Series) -> pd.DataFrame:
    """Daily returns as a bar frame (time = the day's end in ns), for loop.fold_check with bar '1d'."""
    return pd.DataFrame({"time": (x.index.to_numpy().astype("int64") + 1) * 86400 * 10**9, "net": x.to_numpy(float)})


def summary(per: list[dict], wf: dict, spec: dict, grid: dict) -> dict:
    """What a row keeps of the tuning (all development figures)."""
    nets = [p["net"] for p in per]; ts = [p.get("tstat") or 0.0 for p in per]
    pos = sum(v > 0 for v in nets); best = max(per, key=lambda p: p.get("tstat") or -9); worst = min(per, key=lambda p: p.get("tstat") or 9)
    day = lambda d: str(pd.Timestamp(int(d), unit="D").date())
    picks = [{"from": day(p["day"]), "combo": per[p["pick"]]["combo"]} for p in wf["picks"]]
    return {"grid": grid, "variants": len(per), "positive": pos, "share": round(pos / len(per), 3), "breadth_ok": pos / len(per) >= float(spec["breadth"]),
            "median_net": round(float(np.median(nets)), 1), "median_t": round(float(np.median(ts)), 2),
            "best": {"combo": best["combo"], "net": round(best["net"], 1), "t": best.get("tstat")},
            "worst": {"combo": worst["combo"], "net": round(worst["net"], 1), "t": worst.get("tstat")},
            "picks": picks, "switches": wf["switches"], "final": per[wf["final"]]["combo"], "tuned": metrics(wf["series"]),
            "every_days": int(spec["every_days"]), "lookback_days": int(spec["lookback_days"]), "breadth": float(spec["breadth"])}


def text(t: dict) -> str:
    """The tuning of one row, for the council's table."""
    if not isinstance(t, dict) or not t.get("variants"):
        return ""
    g = "; ".join(f"{k} in {v}" for k, v in t["grid"].items()); tu = t["tuned"]
    broad = "broad enough" if t["breadth_ok"] else "NOT broad enough, needs %.0f%%" % (t["breadth"] * 100)
    seq = []
    for p in t["picks"]:
        c = combo_text(p["combo"])
        if not seq or seq[-1][1] != c:
            seq.append((p["from"], c))
    return (f"\n   grid: {g}: {t['positive']} of {t['variants']} combinations profitable over development "
            f"({broad}); median net {t['median_net']:.1f} %/yr, median t {t['median_t']:.2f}; "
            f"best {combo_text(t['best']['combo'])} (t {t['best']['t']}), worst {combo_text(t['worst']['combo'])} (t {t['worst']['t']})"
            f"\n   TUNED walk-forward (re-picked every {t['every_days']} days on the trailing {t['lookback_days']} days; out of sample for the parameters; "
            f"the judged result): net {tu['net']:.1f} %/yr, Sharpe {tu['sharpe']:.2f}, t {tu['tstat']:.2f}, maxDD {tu['maxdd']:.1f} over {tu['days']} days; "
            + (("by year " + " ".join(f"{y[2:]}:{v:+.0f}" for y, v in t["by_year"].items()) + "; ") if t.get("by_year") else "") + f"{t['switches']} switches; picks " + " -> ".join(f"{d}: {c}" for d, c in seq[-6:]) + f"; pick at the end: {combo_text(t['final'])}")


def ideas_text(rows: list[dict]) -> str:
    """The campaign's ideas: implementations tried, the best tuned result, and whether the validation shot is used."""
    by = {}
    for r in rows:
        k = idea_key(r.get("idea"))
        if k and r.get("status") == "ok":
            by.setdefault(k, []).append(r)
    if not by:
        return ""
    L = ["THE IDEAS SO FAR (an idea gets one validation shot; reuse an open idea's name to implement it another way):"]
    for k, rs in by.items():
        shot = next((r for r in rs if r.get("validation")), None)
        tt = [((r.get("tune") or {}).get("tuned") or {}).get("tstat", (r.get("dev") or {}).get("tstat") or 0.0) for r in rs]
        b = rs[int(np.argmax(tt))]; tb = b.get("tune") or {}
        L.append(f"- {rs[0]['idea']!r}: {len(rs)} implementation{'s' if len(rs) > 1 else ''} (#{', #'.join(str(r['n']) for r in rs)}); best tuned t {max(tt):.2f} (#{b['n']}"
                 + (f", {tb['positive']} of {tb['variants']} combinations profitable" if tb else "") + "); "
                 + (f"CLOSED: #{shot['n']} went to validation, {shot['validation']}" if shot else "open"))
    return "\n".join(L)
