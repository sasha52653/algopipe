"""Proposers: where strategies come from. LLM (one model, one strategy per call, one repair round on an invalid file),
Random (a baseline from the same language, no model), and Scripted (fixed answers, for tests)."""
from __future__ import annotations
import json, re
import numpy as np
from . import catalog
from .llm import Client
from kb.describe import signal_text

SYSTEM = """You are a quantitative researcher searching for systematic trading strategies on crypto perpetual futures.
You write each strategy as a JSON file in the language below; a deterministic backtester runs it. You see the results
of your earlier strategies on a development period only. A strategy that passes the development gate is run on later
validation periods, of which you see only "passed" or "not passed"; one that passes validation is judged, without your
involvement, on the most recent data (the holdout), which nobody sees, with costs doubled and trades delayed by one
bar, and after a correction for how many strategies have been judged on the holdout. Passing the holdout is success. So prefer ideas with an
economic reason (risk premia, flows, behavioural effects, market structure) that should persist, robust to small
parameter changes, with turnover the costs can carry. Fitting the development period closely is worthless. Diverse
ideas are more useful than small variations: only the first strategy of each idea that passes the development gate is
validated. A later
strategy is the same idea when it has the same formula and structure with other numbers, or when its development
daily returns closely track an earlier strategy's (the closest earlier strategy is shown for each). Results that
come mostly from one coin or one short stretch of time do not count.

{timeframes}{reference}

EXAMPLES (formats only, not recommendations):
{examples}

Answer with one JSON object and nothing else:
{{"hypothesis": "<why this should earn money, 1-3 sentences>", "differs_from_earlier": "<how it differs from your earlier strategies>",
 "strategy": {{<the strategy file>}}}}"""


def _book(s: dict) -> str:
    pf = (s or {}).get("portfolio") or {}; u = (s or {}).get("universe") or {}
    if pf.get("type") == "top_bottom":
        b = f"top_bottom {pf.get('n_long')}/{pf.get('n_short')}"
    elif pf.get("type") == "basket":
        b = f"basket {pf.get('side', 'short')} when {pf.get('when')}" + (f" hedge {pf['hedge'].get('instrument', 'factor')}" if pf.get("hedge") else "")
    else:
        b = str(pf.get("type"))
    uni = ",".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in u.items() if k not in ("venue", "kind"))
    risk = ",".join(r.get("rule", "?") for r in (s or {}).get("risk") or [])
    return f"{s.get('bar', '?')} bars | {b} hold {pf.get('hold_bars', 1)} | universe {uni}" + (f" | risk {risk}" if risk else "")


def horizon_text(h) -> str:
    """One line: what a top/bottom-fifth book of the score would net per year at each holding horizon, the best one,
    and the period the strategy held."""
    if not isinstance(h, dict) or not h.get("ic"):
        return ""
    v = h["ic"]
    if any(len(x) < 5 for x in v.values()):                                # (older rows: rank IC only)
        return ""
    cells = " ".join(f"{k}:{x[4]:+.0f}%" for k, x in v.items())
    best = h.get("best")
    at = v.get(str(best), v.get(best)) if best is not None else None
    return (f"\n   horizon profile (a top/bottom-fifth book of this score held h bars, net %/yr after costs of {h.get('cost_bps')} bps a side, development): "
            f"{cells}; best {best} bars" + (f" (IC {at[0]:+.3f}, churn {at[5]:.0%})" if at else "") + f"; this strategy held {h['hold']} bars")


def vs_ref_text(v) -> str:
    if not isinstance(v, dict) or "t" not in v:
        return ""
    return (f"\n   against the reference on the same days: net {v['d_net']:+.1f} %/yr, paired t {v['t']:+.2f} "
            f"(above +2 = better than the reference beyond noise), daily returns correlated {v['corr']:.2f}")


def also_text(a) -> str:
    if not isinstance(a, dict) or not a:
        return ""
    return "\n   same strategy on the other development data: " + "; ".join(
        f"{k}: " + (f"net {v['net']:.1f}, Sharpe {v['sharpe']:.2f} ({'ok' if v.get('ok') else 'check failed'})" if "net" in v else str(v.get("error"))[:120])
        for k, v in a.items())


def reference_text(ref: dict | None, bar: str) -> str:
    """The reference strategy for the prompts: its file, its development results, and how rows are compared with it."""
    if not ref:
        return ""
    d = ref["dev"]; yrs = " ".join(f"{y[2:]}:{v:+.0f}" for y, v in (ref.get("by_year") or {}).items())
    return (f"REFERENCE STRATEGY ({bar}): {ref['name']}. It is the best strategy known on this timeframe and the one to beat. "
            f"Development: net {d['net']:.1f} %/yr, Sharpe {d['sharpe']:.2f}, t {d.get('tstat') or 0:.2f}, maxDD {d['maxdd']:.1f}, cost {d['cost']:.1f}, "
            f"turnover {d['turn_day']:.2f}; by year {yrs}." + also_text(ref.get("also")).replace("\n   ", " ") +
            "\nEvery development result on this timeframe is compared with it on the same days (net difference and paired t). "
            "Its file (a strategy may change any part of it; an identical copy is refused):\n" + json.dumps(ref["strategy"]))


def history_table(rows: list[dict], limit: int = 60) -> str:
    """Earlier proposals with development results only (of validation only passed / not passed; never the holdout)."""
    if not rows:
        return "No strategies tried yet."
    keep = rows if len(rows) <= limit else (sorted(rows, key=lambda r: -(r.get("dev") or {}).get("sharpe", -9))[: limit // 2] + rows[-(limit // 2):])
    out = [f"{len(rows)} tried so far" + (f"; shown: the {limit // 2} best by Sharpe and the {limit // 2} most recent" if len(rows) > limit else "") + ".",
           "net, cost and funding are % of capital per year (cost and funding negative when paid); maxDD in %; turnover = traded gross per day; "
           "by year = net %/yr within each year."]
    if any(r.get("validation") for r in rows):
        out.append("validation = whether a strategy that passed the development gate also passed on the validation periods (its results there are not shown).")
    for r in sorted({x["n"]: x for x in keep}.values(), key=lambda r: r["n"]):
        s = r.get("strategy") if isinstance(r.get("strategy"), dict) else {}; d = r.get("dev")
        try:
            sig = signal_text(s) + ("".join(f" | post {x.get('op')}" for x in (s.get("signal") or {}).get("post") or []))
        except Exception:                                                    # noqa: BLE001  an invalid answer with a malformed signal
            sig = str(s.get("signal"))[:200]
        head = f"#{r['n']} {s.get('name', '')!s}"[:70] + (f" (by the {r['member']})" if r.get("member") else "")
        if d:
            yrs = " ".join(f"{y[2:]}:{v:+.0f}" for y, v in (r.get("by_year") or {}).items())
            near = r.get("nearest"); tt = f", t {d['tstat']:.2f}" if d.get("tstat") is not None else ""
            tu = r.get("tune")
            if tu:
                from . import tune as TU
            out.append(f"{head}" + (f"\n   idea: {r['idea']}" + (f" (builds on {r['source']})" if r.get("source") else "") if r.get("idea") else "") + f"\n   signal: {sig[:300]}\n   book: {_book(s)}"
                       + (TU.text(tu) if tu else "") + f"\n   {'the pick at the end, over all of development (in sample for the pick; not the judged result)' if tu else 'dev'}: net {d['net']:.1f}, Sharpe {d['sharpe']:.2f}{tt}, maxDD {d['maxdd']:.1f}, "
                       f"cost {d['cost']:.1f}, funding {d['funding']:.1f}, turnover {d['turn_day']:.2f}, beta to BTC {d.get('beta_btc') if d.get('beta_btc') is None else round(d['beta_btc'], 2)}; "
                       f"by year {yrs}" + (f"\n   validation: {r['validation']} (only this is shown)" if r.get("validation") else "")
                       + (f"\n   closest earlier strategy: {near[0]} (daily returns correlated {near[1]:.2f})" if near else "")
                       + horizon_text(r.get("horizon")) + vs_ref_text(r.get("vs_ref")) + also_text(r.get("also"))
                       + (f"\n   alarms: {'; '.join(r['alarms'])}" if r.get("alarms") else "") + f"\n   {r.get('stage', '')}")
        else:
            out.append(f"{head}\n   {r.get('status')}: {str(r.get('error', ''))[:300]}" + (f"\n   signal: {sig[:200]}" if sig else ""))
    return "\n".join(out)


def _json(text: str) -> dict:
    """The answer's JSON object: the whole text, else the first decodable object with a 'strategy' key (prose or a
    code fence around it is ignored), else the largest decodable object."""
    try:
        o = json.loads(text)
        if isinstance(o, dict):
            return o
    except ValueError:
        pass
    dec, found = json.JSONDecoder(), []
    for i in [m.start() for m in re.finditer(r"\{", text)]:
        try:
            o, end = dec.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(o, dict):
            if "strategy" in o:
                return o
            found.append((end - i, o))
    if not found:
        raise ValueError("no JSON object in the answer")
    return max(found, key=lambda x: x[0])[1]


def system_prompt(ml: dict | None = None, bar: str = "4h", timeframes: dict | None = None) -> str:
    """The proposers' instructions for strategies on `bar` (the language reference and examples name that bar), or, with
    timeframes {bar: description} of more than one bar, for strategies that each pick their bar."""
    ref = catalog.reference(ml); tf = ""
    if timeframes and len(timeframes) > 1:
        from bt.util import BAR_NS
        bars = list(timeframes); day = 86400 * 10**9
        ref = (ref.replace('"bar": "4h"', '"bar": "' + "|".join(bars) + '"')
               .replace("windows in bars; 6 bars = 1 day", "windows in bars of the strategy's timeframe; 1 day = "
                        + ", ".join(f"{day // BAR_NS[b]} bars at {b}" for b in bars))
               .replace("windows `bars` are 4h bars", "windows `bars` are bars of the strategy's timeframe"))
        ref = re.sub(r"windows up to (\d+) days \(\d+ bars\)", r"windows up to \1 days", ref)
        tf = ("TIMEFRAMES (each strategy picks one with \"bar\"; lookbacks and hold_bars count bars of that timeframe, so the same "
              "idea needs different numbers on different bars; costs are the same per trade, so a faster timeframe must earn more "
              "per bar to cover the turnover; the same-idea rule and the knowledge base compare strategies within a timeframe):\n"
              + "\n".join(f"- {b}: {d}" for b, d in timeframes.items()) + "\n\n")
        ex = list(catalog.EXAMPLES)
    else:
        ex = [dict(e, bar=bar) for e in catalog.EXAMPLES]
        if bar != "4h":
            from bt.util import BAR_NS
            ref = (ref.replace('"bar": "4h"', f'"bar": "{bar}"').replace("windows `bars` are 4h bars", f"windows `bars` are {bar} bars")
                   .replace("windows in bars; 6 bars = 1 day", f"windows in bars; {86400 * 10**9 // BAR_NS[bar]} bars = 1 day"))
            ref = re.sub(r"windows up to (\d+) days \(\d+ bars\)", r"windows up to \1 days", ref)
    return SYSTEM.format(timeframes=tf, reference=ref, examples="\n".join(json.dumps(e) for e in ex))


class LLMProposer:
    kind = "llm"

    def __init__(self, model: dict, brief: str, n_max: int):
        self.client = Client(model); self.brief = brief; self.n_max = n_max
        self.system = system_prompt()

    knowledge = ""                                                        # the knowledge base digest (earlier campaigns), set by the loop

    def user_prompt(self, history: list[dict], note: str = "") -> str:
        return (f"RESEARCH BRIEF\n{self.brief}\n\n" + (f"{self.knowledge}\n\n" if self.knowledge else "")
                + f"YOUR STRATEGIES IN THIS CAMPAIGN (development period only)\n{history_table(history)}\n\n"
                + (note + "\n\n" if note else "") + f"Propose strategy {len(history) + 1} of {self.n_max}.")

    def propose(self, history: list[dict], check) -> dict:
        """check(strategy) -> None or an error message. Returns {strategy, hypothesis, calls, valid, errors, repaired}."""
        calls, errors, note = [], [], ""
        for attempt in range(2):                                          # the first answer, and one repair
            prompt = self.user_prompt(history, note)
            c = self.client.chat(self.system, prompt); c["prompt_chars"] = len(self.system) + len(prompt); calls.append(c)
            if not c["text"].strip():
                ans, s = {}, None
                err = "the answer was empty" + (" (cut off at the token limit: keep the reasoning shorter)" if c.get("finish") == "length" else "")
                errors.append(err); note = f"YOUR LAST ANSWER WAS REJECTED: {err}\nAnswer again in the same JSON format."
                continue
            try:
                ans = _json(c["text"]); err = None
            except Exception as e:                                        # noqa: BLE001
                ans = {}; err = f"answer is not valid JSON: {e}"
            s = ans.get("strategy") if isinstance(ans, dict) else None
            if err is None:                                               # check() outside the try: a governance error stops the campaign
                err = check(s) if isinstance(s, dict) else "no 'strategy' object in the answer"
            if err is None:
                return {"strategy": s, "hypothesis": ans.get("hypothesis"), "differs": ans.get("differs_from_earlier"), "calls": calls, "valid": True,
                        "repaired": attempt > 0, "errors": errors, "error": None}
            errors.append(err)
            note = f"YOUR LAST ANSWER WAS REJECTED: {err}\nFix it and answer again in the same JSON format."
        return {"strategy": s, "hypothesis": ans.get("hypothesis"), "calls": calls, "valid": False, "repaired": True, "errors": errors, "error": err}


class RandomProposer:
    """Random strategies from the same language: the baseline the model has to beat."""
    kind = "random"
    SIGNALS = [("mom", {"bars": [6, 18, 42, 84, 180]}), ("res", {"bars": [6, 18, 42, 84]}), ("cloc", {"bars": [18, 42, 126]}),
               ("funding_ann", {"bars": [6, 18, 42]}), ("tbi", {"bars": [6, 18, 42]}), ("volr", {}), ("vsurge", {}), ("pvcorr", {}),
               ("range", {}), ("logadv_rel", {}), ("logsig", {}), ("beta_factor", {"days": [14, 30]}), ("cnt_z", {}), ("size_z", {})]

    def __init__(self, seed: int = 0, bar: str = "4h"):
        self.rng = np.random.default_rng(seed); self.bar = bar

    def _term(self):
        name, ps = self.SIGNALS[self.rng.integers(len(self.SIGNALS))]
        args = ", ".join(f"{k}={int(self.rng.choice(v))}" for k, v in ps.items())
        t = f"{name}({args})"
        return f"{'-' if self.rng.uniform() < 0.5 else ''}rank({t})"

    def propose(self, history: list[dict], check) -> dict:
        r = self.rng
        expr = " + ".join(self._term() for _ in range(int(r.integers(1, 4))))
        n = int(r.choice([3, 5, 8, 10, 15]))
        s = {"schema": "strategy/1", "name": f"random {len(history) + 1}", "bar": self.bar,
             "universe": {"venue": "binance", "kind": "perp", "min_adv_usd": float(r.choice([1e6, 5e6, 2e7])), "adv_days": 7, "min_history_days": 30},
             "signal": {"type": "expression", "expr": expr},
             "portfolio": {"type": "top_bottom", "n_long": n, "n_short": n, "gross": 1.0, "weight": "equal", "hold_bars": int(r.choice([1, 3, 6, 12, 18, 42])),
                           "min_names": 2 * n + 10}}
        err = check(s)
        return {"strategy": s, "hypothesis": "random baseline", "calls": [], "valid": err is None, "repaired": False, "error": err,
                "errors": [err] if err else []}


class ScriptedProposer:
    """Answers from a list (tests): each item is a strategy dict or a string (an invalid answer)."""
    kind = "scripted"

    def __init__(self, items):
        self.items = list(items); self.prompts = []

    def propose(self, history: list[dict], check) -> dict:
        self.prompts.append(history_table(history))
        s = self.items.pop(0)
        if isinstance(s, str):
            return {"strategy": None, "hypothesis": None, "calls": [], "valid": False, "repaired": False, "error": s, "errors": [s]}
        err = check(s)
        return {"strategy": s, "hypothesis": "scripted", "calls": [{"cost": 0.01, "prompt_tokens": 100, "completion_tokens": 50, "seconds": 0.0}],
                "valid": err is None, "repaired": False, "error": err, "errors": [err] if err else []}
