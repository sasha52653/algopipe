"""Council round of the IC screen (protocol.json: "council_rounds"). The members read the earlier rounds' results and
propose new inputs as formulas, each with a mechanism, a horizon, an expected sign and a condition under which it should
be stronger. Valid proposals become catalogs, split into passes by the heavy tables they read, and are then screened
exactly like the first round; their tests join the count and raise the bar for every input.
Usage: propose.py pilots/council_tf_11.json SCREEN_DIR ROUND_TAG PRIOR_TAG [PRIOR_TAG ...]
Writes SCREEN_DIR/ROUND_TAG/: prompt.txt, answers, proposals.json, and catalog_ROUND_TAG_<pass>.json files."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import screen as S
from pilot import catalog as C, llm
from pilot.loop import load_config
from bt.strategy import expr as EX

MEMBERS = [{"role": "sonnet", "id": "anthropic/claude-sonnet-5.5", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}, "timeout": 900},
           {"role": "astra", "id": "openai/gpt-6.3-astra", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}, "timeout": 900},
           {"role": "opus", "id": "anthropic/claude-opus-5.5", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}, "timeout": 900}]
PER_MEMBER = 15; BUDGET_USD = 12.0
HEAVY = {"hl_acct": "acct", "hl_aflow": "acct", "hl_conc": "acct", "hl_cnet": "cnet", "hl_cflow": "cflow"}

BRIEF = """You propose new INPUTS for a screen that looks for information that predicts crypto returns NOW and is not already in a trading model. A fixed harness measures every input you propose; nothing you write is traded.

THE MARKET. Hyperliquid perpetuals, 4-hour bars, the 100 most traded coins at each bar. Data: Hyperliquid prices, funding, open interest, premium and impact spread; liquidations and aggressive opening and closing from Hyperliquid's fills; Hyperliquid's order book four times a day and minute-level state; positioning reconstructed account by account, with account groups and cohorts; Binance trades, positioning and spot market; Upbit and Coinbase; token unlock schedules (DefiLlama's current schedules). The field list is below.

THE MODEL ALREADY TRADED. A LightGBM model ranks the 100 coins every bar on 64 price, volume and Binance taker-flow inputs (volatility-scaled momentum and residual momentum over 4h to 14d, volatility, range, close location, liquidity, beta, taker imbalance, trade counts and sizes, market context); the book is long the top 5 and short the bottom 5, each held 3 days. Its label: the coin's 3-day return after its BTC and alt-index betas, net of funding, divided by its volatility, demeaned within 5 volatility buckets, clipped at 4. Its own IC with that label over the screen's 12 months: {model_ic}.

HOW AN INPUT IS JUDGED (fixed before any run). Window: 25 Nov 2025 to 25 Nov 2026.
- IC: each bar, the rank correlation across the coins between the input and the label built the same way at 4h, 1d and 3d; averaged over the bars; t by Newey-West.
- PARTIAL IC (the score): the same after removing the model's own ranking from the input (each bar, the input's rank regressed on the model signal's rank across the coins). It is what the input ADDS to the model.
- An input passes at a horizon when |partial IC t| clears the bar AND its sign holds in the last 6 and the last 3 months AND it has values on at least 30% of the coin-bars. The bar is the t that the best of all the worthless tests would reach by luck, from the effective number of independent tests over every round: now {bar} after {tests} tests ({eff} effectively independent). Every input you propose adds 3 tests (its three horizons) and raises the bar for everyone, including the first round's passes. So propose only inputs you have a reason for.
- Also reported: a quintile book on the input (long the top fifth, short the bottom fifth, or the reverse) and its break-even cost per side. Trading costs about 6.5 bps a side; a book that breaks even below about 13 bps cannot be traded alone and only helps inside the model.

WHAT THE EARLIER ROUNDS FOUND ({n_inputs} inputs; for each, its best horizon by |partial IC t|).
Columns: name | horizon | partial IC mean, t | last 6 months, last 3 months | raw IC t | break-even bps a side | formula
{table}

SUMMARY. {summary}

YOUR TASK. Propose up to {k} NEW inputs that you expect to pass at the 1-day or 3-day horizon AND to pay their costs (break-even well above 13 bps a side), or to add clearly to the model at 3 days. Directions that fit what was found:
- combine weak inputs that measure the same mechanism into one composite (2 to 4 cross-sectional ranks or z-scores, e.g. rank(a) + rank(b));
- condition an input on the state in which its mechanism should bite, with where(cond, x, 0), e.g. liquidations after crowded funding, flows when the book is thin;
- normalize an input so it compares coins fairly: per unit of volume, open interest or volatility, or against its own history;
- information the model cannot see (account positioning, liquidations, the order book, spot venues, unlocks) at horizons over which it lasts.
Do not propose short-horizon price reversal (4-hour to 1-day returns, close location, short taker imbalance): it passes at 4 hours but cannot pay its costs, and the model already holds what of it lasts 3 days.
Each input needs a reason: who is forced or biased into a trade, who takes the other side, and why the effect lasts days rather than hours.
A formula may read at most ONE of these account tables: hl_acct or hl_aflow or hl_conc (together they count as one), hl_cnet, hl_cflow.

ANSWER with one JSON object {{"inputs": [...]}}, each input:
{{"name": "<snake_case, unique, not an earlier name>", "expr": "<formula>", "horizon": "1d" or "3d", "sign": "+" or "-" (the sign of the IC you expect),
 "mechanism": "<two sentences: who trades, who takes the other side, why it lasts>", "stronger_where": "<a condition formula, true or false per coin and bar, under which the effect should be stronger>"}}

EXTERNAL TABLES (ext(name='<table>', field='<field>')): "snapshot" tables give the latest value known at the bar, "interval" tables the sum over the bar (4 hours), so sum them over bars for longer periods.
{ext_tables}

{reference}"""

REPAIR = """Some of your inputs could not be used:
{errors}
Give corrections or replacements for those only, in the same JSON format ({{"inputs": [...]}})."""


def ext_text(store_root):
    L = []
    for t in [t[4:] for t in S.PROT["data"]["tables"] if t.startswith("ext:")]:
        m = json.load(open(os.path.join(store_root, "meta", f"ext_{t}.json")))
        L.append(f"- {t} ({m.get('kind')}): {m.get('description', '')[:400]}\n  fields: {', '.join(m['fields'])}")
        if m.get("cohorts"):
            L.append("  cohorts: " + "; ".join(f"{k}: {v.get('who', '')[:140]}" for k, v in m["cohorts"].items()))
    return "\n".join(L)


def results_text(screen_dir, tags):
    rows = []
    for t in tags:
        rows += [r for r in json.load(open(os.path.join(screen_dir, f"{t}.json")))["rows"] if "error" not in r and r["pic"]["t"] is not None]
    best = {}
    for r in rows:
        if r["name"] not in best or abs(r["pic"]["t"]) > abs(best[r["name"]]["pic"]["t"]):
            best[r["name"]] = r
    hz = {1: "4h", 6: "1d", 18: "3d"}
    f = lambda v: "n/a" if v is None else f"{v:+.4f}"
    lines = [f"{r['name']} | {hz[r['h']]} | {f(r['pic']['main'])}, t {r['pic']['t']:+.2f} | {f(r['pic']['last6'])}, {f(r['pic']['last3'])} | "
             f"{r['ic']['t']} | {(r.get('book') or {}).get('breakeven_bps')} | {r['expr']}" for r in sorted(best.values(), key=lambda r: -abs(r['pic']['t']))]
    return "\n".join(lines), len(best)


def summary_text(j):
    p = j["passes"]; ph = {h: sum(1 for r in p if r["h"] == h) for h in (1, 6, 18)}
    pay = sorted({r["name"] for r in j["passes_paying_costs_alone"]})
    at3 = sorted({r["name"] for r in p if r["h"] == 18})
    return (f"{len(p)} of {j['tests']} tests passed (bar {j['bar']}): {ph[1]} at 4h, {ph[6]} at 1d, {ph[18]} at 3d. Most 4-hour passes are short-term reversal whose books break even "
            f"at 1 to 3 bps. At 3 days only {', '.join(at3) or 'none'} add to the model. Passing tests whose book pays its costs alone: {', '.join(pay) or 'none'}. "
            "Liquidation imbalance (longs minus shorts liquidated, 1 day) predicts a rebound over the next day (partial IC t 4.6, stronger in the last 6 months) but breaks even at about 5 bps.")


def tables_of(expr):
    return set(re.findall(r"ext\(name='([a-z_]+)'", expr))


def check(p, taken, allowed):
    if not isinstance(p, dict):
        return "not an object"
    n, e = str(p.get("name", "")), str(p.get("expr", ""))
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", n):
        return f"name {n!r}: snake_case, 3 to 41 characters"
    if n in taken:
        return f"name {n!r} is already used"
    if p.get("horizon") not in ("1d", "3d") or p.get("sign") not in ("+", "-"):
        return "horizon must be '1d' or '3d' and sign '+' or '-'"
    try:
        EX.parse(e, 6)
    except Exception as x:                                                   # noqa: BLE001
        return f"expr: {str(x)[:200]}"
    bad = tables_of(e) - allowed
    if bad:
        return f"expr reads tables not in the screen: {sorted(bad)}"
    if len({HEAVY[t] for t in tables_of(e) if t in HEAVY}) > 1:
        return "expr reads more than one account table (hl_acct/hl_aflow/hl_conc, hl_cnet, hl_cflow)"
    sw = p.get("stronger_where")
    if sw:
        try:
            EX.parse(str(sw), 6)
            if len({HEAVY[t] for t in tables_of(e) | tables_of(str(sw)) if t in HEAVY}) > 1:
                return "stronger_where reads a different account table than expr"
        except Exception as x:                                               # noqa: BLE001
            return f"stronger_where: {str(x)[:200]}"
    return None


def parse_answer(text):
    a = text.strip()
    a = a[a.find("{"):a.rfind("}") + 1]
    v = json.loads(a)["inputs"]
    return v if isinstance(v, list) else []


def main(cfg_path, screen_dir, tag, *prior):
    cfg = load_config(cfg_path); screen_dir = os.path.expanduser(screen_dir); out = os.path.join(screen_dir, tag); os.makedirs(out, exist_ok=True)
    j = json.load(open(os.path.join(screen_dir, "judge.json")))
    model_ic = json.load(open(os.path.join(screen_dir, f"{prior[0]}.json")))["diag"]["model_ic"]
    mic = ", ".join(f"{h} bars mean {v['main']:+.3f} (t {v['t']})" for h, v in model_ic.items())
    table, n_inputs = results_text(screen_dir, prior)
    ref = C.reference(None); ref = ref[ref.find("Formula language"):ref.find("\n\nPortfolio (")]
    system = BRIEF.format(model_ic=mic, bar=j["bar"], tests=j["tests"], eff=j["effective_tests"], n_inputs=n_inputs, table=table, summary=summary_text(j),
                          k=PER_MEMBER, ext_tables=ext_text(os.path.expanduser(cfg["store"])), reference=ref)
    open(os.path.join(out, "prompt.txt"), "w").write(system)
    if os.environ.get("DRY"):
        print("prompt only:", len(system), "characters", flush=True); return
    taken = set()
    for t in prior:
        taken |= {r["name"] for r in json.load(open(os.path.join(screen_dir, f"{t}.json")))["rows"]}
    allowed = {t[4:] for t in S.PROT["data"]["tables"] if t.startswith("ext:")}
    key = cfg["model"]["key_file"]; spent = 0.0; calls, props, seen = [], [], set()
    for m in MEMBERS:
        if spent > BUDGET_USD:
            print("budget reached, skipping", m["role"], flush=True); break
        cl = llm.Client(dict(m, key_file=key)); user = f"Give up to {PER_MEMBER} inputs."; good = 0
        for attempt in range(2):
            try:
                r = cl.chat(system, user)
            except Exception as e:                                            # noqa: BLE001
                print(m["role"], "call failed", str(e)[:200], flush=True); break
            spent += r["cost"]; calls.append({"member": m["role"], "attempt": attempt, **{k: r[k] for k in ("cost", "prompt_tokens", "completion_tokens", "seconds", "finish")}})
            open(os.path.join(out, f"answer_{m['role']}_{attempt}.txt"), "w").write(r["text"])
            try:
                cand = parse_answer(r["text"])
            except Exception as e:                                            # noqa: BLE001
                cand = []; print(m["role"], "unreadable answer", str(e)[:120], flush=True)
            errs = []
            for p in cand:
                if good >= PER_MEMBER:
                    break
                why = check(p, taken, allowed)
                k = re.sub(r"\s+", "", str(p.get("expr", "")))
                if not why and k in seen:
                    why = "the same formula as another input"
                if why:
                    errs.append(f"- {p.get('name') if isinstance(p, dict) else p}: {why}")
                    continue
                seen.add(k); taken.add(p["name"]); good += 1
                props.append({"group": "council", "member": m["role"], "name": p["name"], "expr": p["expr"], "why": p.get("mechanism", ""),
                              "horizon": p["horizon"], "sign": p["sign"], "stronger_where": p.get("stronger_where")})
            print(m["role"], "attempt", attempt, "valid so far", good, "errors", len(errs), f"${r['cost']:.2f}", flush=True)
            if not errs or good >= PER_MEMBER:
                break
            user = "Your earlier answer:\n" + r["text"][:30000] + "\n\n" + REPAIR.format(errors="\n".join(errs))
    passes = {}
    for p in props:
        heavy = {HEAVY[t] for t in tables_of(p["expr"]) | tables_of(p.get("stronger_where") or "") if t in HEAVY}
        passes.setdefault(next(iter(heavy)) if heavy else "rest", []).append(p)
    for k, v in passes.items():
        json.dump(v, open(os.path.join(out, f"catalog_{tag}_{k}.json"), "w"), indent=0)
    json.dump({"spent": round(spent, 2), "calls": calls, "proposals": props, "passes": {k: len(v) for k, v in passes.items()}},
              open(os.path.join(out, "proposals.json"), "w"), indent=1)
    print("PROPOSED", len(props), {k: len(v) for k, v in passes.items()}, f"spent ${spent:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
