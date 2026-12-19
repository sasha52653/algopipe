"""Council formulas (protocol4.json): language models propose new inputs and formulas from their own knowledge, the arXiv
scout's papers and today's previous runs; a fixed harness scores every formula with its PREDICTED sign.
Modes (MINE_PROTOCOL defaults to protocol4.json):
  brief CFG OUT       write OUT/prompt.txt, the brief every model gets
  propose CFG OUT     call the models in parallel, check and compute-check, one repair round -> OUT/proposals.json and
                      OUT/proposals_inputs.json (then: mine.py features CFG 1h|4h OUT computes them on the full panels)
  score OUT           month IC, history and pre-history checks, edge per trade -> OUT/score.json
  books OUT           walk-forward books with taker costs for holders that reach them -> OUT/books.json
  report OUT          per model and per source -> OUT/report.json"""
import concurrent.futures as cf, glob, json, math, os, re, sys, time
from statistics import NormalDist
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol4.json"))
import mine as M
import screen as S
P = M.P; log = M.log
HZ = {"1h": {"1h": 1, "4h": 4, "12h": 12, "1d": 24, "3d": 72}, "4h": {"4h": 1, "12h": 3, "1d": 6, "3d": 18}}
BPD = {"1h": 24, "4h": 6}
NAME = re.compile(r"[a-z][a-z0-9_]{2,40}")
REF = re.compile(r"\{([a-z][a-z0-9_]*)\}")
TAKER, MAKER = 10.4, 1.5

BRIEF = """You propose FORMULAS that predict which Hyperliquid perpetuals will do better than the others, and new INPUTS to build them from. A fixed harness measures every formula you propose; nothing you write is traded directly.

THE MARKET. Hyperliquid perpetuals that trade at least $1M a day (7-day average), listed for 30 days and active in 95% of bars: about 60 to 70 coins at each bar. Bars of 1 hour or 4 hours.

WHAT A FORMULA PREDICTS. At each bar, the rank correlation across the coins (the IC) between the formula's value and each coin's next return over your chosen horizon: the return after the coin's BTC and alt-index betas, net of funding, divided by the coin's volatility, demeaned within 5 volatility buckets, clipped at 4. Horizons on 1h bars: 1h, 4h, 12h, 1d, 3d. On 4h bars: 4h, 12h, 1d, 3d. You state the sign you expect ("+": a higher value predicts a higher return). The harness never flips your sign.

HOW A FORMULA IS JUDGED (fixed before any model was asked).
1. THE MONTH, 17 Nov to 15 Dec 2026: the IC with your sign at your horizon, t by Newey-West. The formula advances if t >= 2.
2. EARLIER DATA: the same IC over 1 Jun 2025 to 17 Nov 2026, and over an earlier window whose results you are not shown. It holds when its t clears a bar that rises with the number of formulas that advance (about 2.6 for 50 of them, 3.0 for 150) and its IC is positive in at least 60% of the months, in both windows. The account-level tables (hl_acct, hl_aflow, hl_conc) and Hyperliquid's fill flow (hl_flow, behind liq, open_flow and close_flow) start in May 2025, so formulas that read them cannot be tested in the earliest window and count as less proven.
3. COST: for each formula that holds, a book long the 5 highest and short the 5 lowest (a new tranche each bar, each held for your horizon) is measured before costs. Its return per unit traded is its break-even cost per side. Trading costs 10.4 bps a side as a taker (4.5 fee + 5.9 slippage) and 1.5 bps as a maker. A formula that breaks even below 10.4 bps cannot be traded alone, however strong its IC; those above it go on to walk-forward books with costs.
{round_rule}So the aim is not a high IC. It is a predicted move larger than about 20 bps round trip within the holding period, in coins that can be traded: in practice, signals that persist for 12 hours to 3 days and rank the extreme coins well.

WHAT TODAY'S PREVIOUS RUNS FOUND (same coins, same month, same label).
- A brute-force search tried every input of the catalogs below alone and every pair under 7 operations (sum or difference of ranks, product of ranks, "a where b is in the top or bottom half"): about 37,000 formulas on 1h and 4h bars. The 100 best per bar size and horizon on the month were checked on 1 Jun 2025 to 17 Nov 2026.
- Held there (of 100): on 1h bars 82 at 1h, 47 at 4h, 48 at 12h, 32 at 1d, 3 at 3d; on 4h bars 74 at 4h, 38 at 12h, 30 at 1d, 5 at 3d. The families that held: short-term reversal (moves over the last 1 to 4 hours reverse, more in less liquid coins and when takers did not drive the move); the Hyperliquid-Binance price gap (px_gap: a coin rich on Hyperliquid underperforms over 4h to 1d); low volatility (volatile coins underperform per unit of risk, 4h to 3d); rebounds after long liquidations.
- What failed: the month's strongest 1d and 3d formulas (ICs of 0.06 to 0.11, from open-interest changes, small accounts' positions, the top-10 holders' tilt, position-size tilt) were near zero over the 17 months before: one-month episodes.
- Edge per trade of the top/bottom-5 books before costs: under 1.5 bps at 5 minutes to 1 hour, 1 to 3.5 bps at 4h, 3 to 19 bps at 12h and 1d, 10 to 28 bps at 3d. Only five formulas cleared 10.4 bps (beta minus volatility at 12h; low volatility among coins with a recent 4-hour crash at 1d and 3d; liquidity minus volatility at 3d; aggressive new longs where the top-10 short concentration is low at 3d), and none passed as a walk-forward book with costs (best +22%/yr, t 0.6).
- On every Hyperliquid coin, with no volume floor, the same families were stronger (ICs up to twice as high), but their books traded the thin coins at 13 to 18 bps a side and none cleared its own cost.
- On Binance 5-minute bars, the reversal of the last 5 to 15 minutes held with t near 100, at about 1 bp per trade.
- Earlier council campaigns (December 2026): 1,796 economic claims; 5 survived a confirmation window and none the final test. Composites of retail-cohort inputs, pairs and spread trading, intraday books and single-coin trade rules all failed.
- The model already traded (model C): LightGBM ranking on about 64 price, volume and Binance taker-flow inputs, long the top 5 and short the bottom 5, each held 3 days. The only strategy that passed walk-forward with costs.

THE MONTH'S BEST FORMULAS IN THE PREVIOUS RUN (a "-" in front: the formula predicts LOWER returns) and how they did over 1 Jun 2025 to 17 Nov 2026:
{month_top}

PAPERS (the arXiv scout's digests; "test" is the scout's suggestion):
{papers}
{feedback}
YOUR TASK. Propose up to {nf} formulas and up to {ni} new inputs. Use your knowledge of markets and of crypto, the papers and the previous runs. Most useful:
- information the brute-force search could not build: new inputs from the available tables (new normalizations, changes, ratios across venues, event flags, states of the market), and formulas with up to 3 inputs, lags (delay), or conditions on a state;
- horizons of 12h to 3d, where the edge per trade can exceed costs;
- improvements of the families that held only where they change what matters (a larger move per trade, less turnover). A near-copy of a formula in the table above adds nothing.
Each formula needs a mechanism: who is forced or biased into a trade, who takes the other side, and why it lasts for your horizon. Every formula you propose is one more test and raises the bar for everyone, so propose only formulas you have a reason for.

ANSWER with one JSON object:
{{"inputs": [{{"name": "<snake_case>", "bar": "1h" or "4h", "expr": "<formula>", "why": "<one sentence>"}}],
 "formulas": [{{"name": "<snake_case>", "bar": "1h" or "4h", "horizon": "<one of the bar's horizons>", "sign": "+" or "-", "expr": "<formula>", "mechanism": "<two or three sentences>", "source": "knowledge" or "paper <arXiv id>" or "previous runs"}}]}}
In "expr" you can write {{name}} for a named input: the catalog's inputs of the same bar size and your own inputs of the same bar size (an input can use catalog names too). Windows in the formula language count bars of the formula's own size: 24 bars are 1 day on 1h bars, 6 bars on 4h bars (the reference below counts 4h bars). Names are snake_case, 3 to 41 characters.{limits}

THE CATALOGS (name: formula, meaning).
1h bars:
{cat_1h}

4h bars:
{cat_4h}

EXTERNAL TABLES (ext(name='<table>', field='<field>')): "snapshot" tables give the latest value known at the bar, "interval" tables the sum over the bar, so sum them over bars for longer periods. Tables in the 1h data: {ext_1h}. In the 4h data: {ext_4h}.
{ext_tables}

{reference}"""

ROUND2_RULE = """THIS IS ROUND 2. You saw round 1's results over 1 Jun 2025 to 17 Nov 2026, so that window no longer counts alone: a round-2 formula holds only if it also holds over the earlier window you are not shown. A formula that reads the account-level tables (hl_acct, hl_aflow, hl_conc) or Hyperliquid's fill flow (liq, open_flow, close_flow) cannot be tested there and cannot hold. The bar counts the formulas that advanced in both rounds.
"""

FEEDBACK = """
THE EARLIER ROUNDS (the same five models and brief; {rounds}). For each formula: round and model | bar, horizon | sign and formula as given | month IC (t) | for the {k} that advanced: IC over 1 Jun 2025 to 17 Nov 2026 (t, months right), the top/bottom-5 book there before costs (break-even bps per side, gross %/yr), and, where that break-even reached the 10.4 bps taker cost, a walk-forward book with costs over the same window. All of these are from the month and 1 Jun 2025 to 17 Nov 2026 only; nothing from the earlier window is shown.
{rows}

WHAT THE EARLIER ROUNDS SHOWED (the month and 1 Jun 2025 to 17 Nov 2026 only):
- Formulas built on the Korean premium, spot leading perps, basis, carry and liquidation cascades failed on the month itself.
- Those that advanced were mostly "quality" (liquid, high-beta coins with low idiosyncratic risk), low volatility, reversal combined with low volatility, lottery demand (recent idiosyncratic spikes, skew, bursts of small trades) and fading new listings.
- Round 2's formulas, written after seeing round 1, had month ICs far above their ICs over 1 Jun 2025 to 17 Nov 2026 (the median formula's month IC was {ratio} times its later one): fitting the month buys nothing.
- Several lottery formulas had a positive IC across all coins while their top/bottom-5 books LOST money before costs: the most extreme coins kept spiking. A formula has to rank the extreme coins right, not just the middle of the cross-section.
- The best edges per trade over 1 Jun 2025 to 17 Nov 2026: {best}. Walk-forward books with costs at those levels were far from reliable (t well under 2, drawdowns of 20 to 30%).
In round 3, the problem to solve is edge per trade with a stable walk-forward result, not IC: a larger and more reliable move at the extremes, less turnover, or a new mechanism. A formula identical to an earlier one is dropped.
"""

REPAIR = """Some of your proposals could not be used:
{errors}
Give corrections or replacements for those only, in the same JSON format ({{"inputs": [...], "formulas": [...]}}). An input you correct replaces the one with the same name."""


# ------------------------------------------------------------------------------------------------ the brief
def store_root(cfg_path):
    from pilot.loop import load_config
    return os.path.expanduser(load_config(cfg_path)["store"])


def ext_tables(tf):
    return [t[4:] for t in P["data"][tf]["tables"] if t.startswith("ext:")]


def ext_text(root):
    L = []
    for t in sorted(set(ext_tables("1h")) | set(ext_tables("4h"))):
        m = json.load(open(os.path.join(root, "meta", f"ext_{t}.json")))
        L.append(f"- {t} ({m.get('kind')}): {m.get('description', '')[:400]}\n  fields: {', '.join(m['fields'])}")
        if m.get("cohorts"):
            L.append("  cohorts: " + "; ".join(f"{k}: {v.get('who', '')[:140]}" for k, v in m["cohorts"].items()))
    return "\n".join(L)


def month_top_text():
    rows = json.load(open(os.path.expanduser("~/algopipe-research/mine2/month_top.json")))
    return "\n".join(f"{r['tf']} bars, {r['horizon']}: {r['text']} | month IC {r['month_ic']:+.3f} (t {r['month_t']:.1f}) | earlier IC {r['hist_ic']:+.3f} "
                     f"(t {r['hist_t']:.1f}), {'held' if r['held'] else 'failed'}" for r in rows if r["tf"] in ("1h", "4h"))


def papers_text():
    seen, L = set(), []
    D = []
    for p in P["literature"]:
        try:
            D += json.load(open(os.path.expanduser(p)))["digest"]
        except Exception:                                                     # noqa: BLE001
            pass
    for p in sorted(D, key=lambda p: -(p.get("relevance") or 0)):
        if p["id"] in seen or (p.get("relevance") or 0) < 2:
            continue
        seen.add(p["id"])
        L.append(f"- [{p['id']}] {p['title']} (relevance {p.get('relevance')}). Mechanism: {str(p.get('mechanism', ''))[:420]} Evidence: {str(p.get('evidence', ''))[:260]} "
                 f"Test: {str(p.get('test', ''))[:260]}")
    return "\n".join(L), len(L)


def feedback_text():
    rows, adv, n_all, k_all, per_round = [], [], 0, 0, []
    for i, d in enumerate(P["prior_rounds"], 1):
        d = os.path.expanduser(d); sc = json.load(open(os.path.join(d, "score.json"))); hf = json.load(open(os.path.join(d, "history_feedback.json")))
        F = [r for r in sc["formulas"] if "error" not in r]; n_all += len(F); k = sum(1 for r in F if r.get("advanced")); k_all += k; per_round.append((len(F), k))
        for r in sorted(F, key=lambda r: -(r["month"]["t"] or -9)):
            line = f"R{i} {r['member']} | {r['bar']}, {r['horizon']} | {'+' if r['sign'] > 0 else '-'} {str(r.get('expr_given'))[:150]} | {r['month']['ic']:+.3f} (t {r['month']['t']:.1f})"
            if r.get("advanced"):
                h = r["history"]; e = hf.get(r["key"], {}); line += f" | {h['ic']:+.3f} (t {h['t']:.1f}, {h['months_right']}/{h['months']})"
                if e.get("breakeven_bps") is not None:
                    line += f" | break-even {e['breakeven_bps']:+.1f} bps, gross {e['gross_pct_yr']:+.0f}%/yr"
                wf = e.get("walk_forward_history")
                if wf:
                    line += f" | walk-forward after costs {wf['net']:+.1f}%/yr (t {wf['t']}, max drawdown {wf['maxdd']}%)"
                adv.append((r, h, e))
            rows.append(line)
    ratio = np.median([r["month"]["ic"] / h["ic"] for r, h, e in adv if h["ic"] and h["ic"] > 0]) if adv else None
    top = sorted([(e.get("breakeven_bps") or -99, r, e) for r, h, e in adv], key=lambda x: -x[0])[:4]
    best = "; ".join(f"{r['name']} ({r['member']}, {r['horizon']}): {b_:.1f} bps" + (f", walk-forward after costs {e['walk_forward_history']['net']:+.1f}%/yr, t {e['walk_forward_history']['t']}"
                     if e.get("walk_forward_history") else "") for b_, r, e in top)
    return FEEDBACK.format(rounds=", ".join(f"round {i}: {n} valid formulas, {k} right on the month" for i, (n, k) in enumerate(per_round, 1)), n=n_all, k=k_all,
                           rows="\n".join(rows), ratio=f"{ratio:.1f}" if ratio else "n/a", best=best)


def catalog(tf):
    return {b["name"]: b for b in M.BASE.TF[tf]()}


def build_brief(cfg_path):
    from pilot import catalog as C
    ref = C.reference(None); ref = ref[ref.find("Formula language"):ref.find("\n\nPortfolio (")]
    cat = {tf: "\n".join(f"{n}: {b['expr']} ({b['why']})" for n, b in catalog(tf).items()) for tf in ("1h", "4h")}
    papers, n_pap = papers_text()
    fb, rr = (feedback_text(), ROUND2_RULE) if P.get("prior_rounds") else ("", "")
    lim = (" The formula language's size limits (the reference below says 40 nodes and depth 6) apply here to each input and each formula AFTER its {name} "
           "references are expanded, and are %d nodes and depth %d." % (P["expr_limits"]["nodes"], P["expr_limits"]["depth"])) if P.get("expr_limits") else ""
    text = BRIEF.format(limits=lim, feedback=fb, round_rule=rr, month_top=month_top_text(), papers=papers, nf=P["per_model"]["formulas"], ni=P["per_model"]["inputs"], cat_1h=cat["1h"], cat_4h=cat["4h"],
                        ext_1h=", ".join(ext_tables("1h")), ext_4h=", ".join(ext_tables("4h")), ext_tables=ext_text(store_root(cfg_path)), reference=ref)
    return text, n_pap


# ------------------------------------------------------------------------------------------------ checks
def tables_of(expr):
    return set(re.findall(r"ext\(name='([a-z_]+)'", expr))


def expand(expr, tf, own):
    cat = catalog(tf)

    def sub(m):
        n = m.group(1)
        if n in own:
            return "(" + own[n] + ")"
        if n in cat:
            return "(" + cat[n]["expr"] + ")"
        raise KeyError(f"unknown name {{{n}}}: not in the {tf} catalog or your {tf} inputs")
    e = str(expr)
    for _ in range(4):
        if not REF.search(e):
            return e
        e = REF.sub(sub, e)
    raise ValueError("references nested too deep")


def static_check(f, own, taken):
    from bt.strategy import expr as EX
    if not isinstance(f, dict):
        return "not an object", None
    n, tf = str(f.get("name", "")), f.get("bar")
    if not NAME.fullmatch(n):
        return f"name {n!r}: snake_case, 3 to 41 characters", None
    if n in taken:
        return f"name {n!r} is used twice", None
    if tf not in HZ:
        return "bar must be '1h' or '4h'", None
    if f.get("horizon") not in HZ[tf]:
        return f"horizon must be one of {sorted(HZ[tf])} on {tf} bars", None
    if f.get("sign") not in ("+", "-"):
        return "sign must be '+' or '-'", None
    try:
        e = expand(f.get("expr", ""), tf, own.get(tf, {}))
        EX.parse(e, BPD[tf])
    except Exception as x:                                                    # noqa: BLE001
        return f"expr: {str(x)[:220]}", None
    bad = tables_of(e) - set(ext_tables(tf))
    if bad:
        return f"expr reads tables not in the {tf} data: {sorted(bad)}", None
    return None, e


def own_inputs(inputs, errs):
    own = {"1h": {}, "4h": {}}
    for i in inputs:
        if not isinstance(i, dict) or not NAME.fullmatch(str(i.get("name", ""))) or i.get("bar") not in HZ or not i.get("expr"):
            errs.append(f"- input {i.get('name') if isinstance(i, dict) else i}: needs a snake_case name, bar '1h' or '4h' and expr"); continue
        if i["name"] in catalog(i["bar"]):
            errs.append(f"- input {i['name']}: the name is a catalog input already"); continue
        own[i["bar"]][i["name"]] = str(i["expr"])
    for tf in own:                                                            # expand own inputs once (they may use catalog names)
        for n in list(own[tf]):
            try:
                own[tf][n] = expand(own[tf][n], tf, {k: v for k, v in own[tf].items() if k != n})
            except Exception as x:                                            # noqa: BLE001
                errs.append(f"- input {n}: {str(x)[:200]}"); del own[tf][n]
    return own


class Checker:
    """Computes formulas on short panels (the month and 90 days before it) to catch runtime errors and empty values."""

    def __init__(self, cfg_path):
        self.cfg, self.cx, self.lock = cfg_path, {}, __import__("threading").Lock()

    def ctx(self, tf):
        if tf not in self.cx:
            spec = dict(M.data_spec(tf)); spec["from"] = "2026-08-15 00:00"
            sess = M.session(self.cfg, spec, "c"); cx = sess.context("c", {"universe": {k: v for k, v in P["universe"].items() if k != "note"}})
            times = np.asarray(cx.panel.times, np.int64); W = M.win(tf); mon = (times >= W["month"][0]) & (times < W["month"][1])
            self.cx[tf] = (cx, set(cx.cache), np.asarray(cx.universe, bool), mon)
        return self.cx[tf]

    def check(self, tf, expr):
        from bt import train as TR
        with self.lock:
            cx, keep, uni, mon = self.ctx(tf)
            try:
                x = np.asarray(TR.values(cx, "expr", {"expr": expr}), float)
                um = uni & mon[:, None]; cov = float(np.isfinite(x[um]).mean())
                sd = np.nanstd(np.where(um, x, np.nan)[mon], axis=1); spread = float(np.mean(np.nan_to_num(sd) > 0))
                err = (f"values on only {cov:.0%} of the month's coin-bars" if cov < 0.5 else
                       "the same value for every coin on most bars: nothing to rank" if spread < 0.5 else None)
            except Exception as e:                                            # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:220]}"
            for k in [k for k in cx.cache if k not in keep]:
                del cx.cache[k]
            return err


def parse(text):
    a = text.strip(); a = a[a.find("{"):a.rfind("}") + 1]; v = json.loads(a)
    return [x for x in (v.get("inputs") or []) if x], [x for x in (v.get("formulas") or []) if x]


# ------------------------------------------------------------------------------------------------ proposing
def run_member(m, system, key, checker, out):
    from pilot import llm
    nf, ni = P["per_model"]["formulas"], P["per_model"]["inputs"]
    cl = llm.Client(dict(m, key_file=key)); user = f"Give up to {nf} formulas and up to {ni} new inputs."; calls = []; inputs, forms = [], []
    for attempt in range(2):
        try:
            r = cl.chat(system, user)
        except Exception as e:                                                # noqa: BLE001
            log(f"{m['role']}: call failed {str(e)[:200]}"); calls.append({"attempt": attempt, "error": str(e)[:300]}); break
        calls.append({"attempt": attempt, **{k: r[k] for k in ("cost", "prompt_tokens", "completion_tokens", "seconds", "finish")}})
        open(os.path.join(out, f"answer_{m['role']}_{attempt}.txt"), "w").write(r["text"])
        try:
            ins, fs = parse(r["text"])
        except Exception as e:                                                # noqa: BLE001
            log(f"{m['role']}: unreadable answer {str(e)[:120]}"); ins, fs = [], []
        if attempt == 0:
            inputs, forms = ins[:ni], fs[:nf]
        else:                                                                 # corrections replace by name, replacements fill free places
            bi = {i.get("name"): i for i in inputs if isinstance(i, dict)}; bi.update({i.get("name"): i for i in ins if isinstance(i, dict)}); inputs = list(bi.values())[:ni]
            bad = {e["name"] for e in forms_err}; keep = [f for f in forms if f.get("name") not in bad]
            forms = (keep + [f for f in fs if isinstance(f, dict)])[:nf]
        errs = []; own = own_inputs(inputs, errs); taken = set(); res = []
        for f in forms:
            why, e = static_check(f, own, taken)
            if not why:
                taken.add(f["name"]); why = checker.check(f["bar"], e)
            res.append({"f": f, "expr": e, "error": why})
        forms_err = [{"name": x["f"].get("name") if isinstance(x["f"], dict) else None, "error": x["error"]} for x in res if x["error"]]
        errs += [f"- formula {x['name']}: {x['error']}" for x in forms_err]
        log(f"{m['role']} attempt {attempt}: {len(forms)} formulas, {sum(1 for x in res if not x['error'])} valid, {len(errs)} errors, ${r['cost']:.2f}")
        if not errs:
            break
        user = "Your earlier answer:\n" + r["text"][:40000] + "\n\n" + REPAIR.format(errors="\n".join(errs))
    valid = [{"key": f"{m['role']}__{x['f']['name']}", "member": m["role"], "model": m["id"], "name": x["f"]["name"], "bar": x["f"]["bar"],
              "horizon": x["f"]["horizon"], "h": HZ[x["f"]["bar"]][x["f"]["horizon"]], "sign": 1 if x["f"]["sign"] == "+" else -1, "expr_given": x["f"].get("expr"),
              "expr": x["expr"], "mechanism": x["f"].get("mechanism", ""), "source": str(x["f"].get("source", ""))} for x in res if not x["error"]]
    invalid = [{"member": m["role"], "name": x["f"].get("name") if isinstance(x["f"], dict) else None, "error": x["error"]} for x in res if x["error"]]
    return {"member": m["role"], "model": m["id"], "calls": calls, "cost": round(sum(c.get("cost", 0) for c in calls), 2), "inputs": inputs, "valid": valid, "invalid": invalid}


def propose(cfg_path, out):
    from pilot.loop import load_config
    os.makedirs(out, exist_ok=True); system, n_pap = build_brief(cfg_path); open(os.path.join(out, "prompt.txt"), "w").write(system)
    log(f"brief: {len(system)} characters, {n_pap} papers")
    key = load_config(cfg_path)["model"]["key_file"]; checker = Checker(cfg_path)
    checker.ctx("1h"); checker.ctx("4h"); log("check panels ready")
    with cf.ThreadPoolExecutor(len(P["proposers"])) as ex:
        R = list(ex.map(lambda m: run_member(m, system, key, checker, out), P["proposers"]))
    spent = sum(r["cost"] for r in R); valid = [v for r in R for v in r["valid"]]
    seen, dup = set(), 0
    for d in P.get("prior_rounds") or []:                                     # round 2: a formula identical to an earlier round's is dropped
        for v in json.load(open(os.path.join(os.path.expanduser(d), "proposals.json")))["formulas"]:
            seen.add((v["bar"], v["h"], re.sub(r"\s+", "", v["expr"])))
    for v in valid:                                                           # identical expressions from two models: keep the first
        k = (v["bar"], v["h"], re.sub(r"\s+", "", v["expr"]))
        v["duplicate_of_earlier"] = k in seen; dup += k in seen; seen.add(k)
    valid = [v for v in valid if not v["duplicate_of_earlier"]]
    json.dump({tf: [{"name": v["key"], "expr": v["expr"], "why": v["mechanism"][:300]} for v in valid if v["bar"] == tf] for tf in ("1h", "4h")},
              open(os.path.join(out, P["inputs_file"]), "w"), indent=1)
    json.dump({"spent": round(spent, 2), "members": [{k: r[k] for k in ("member", "model", "calls", "cost", "inputs", "invalid")} | {"valid": len(r["valid"])} for r in R],
               "formulas": valid, "duplicates_dropped": dup}, open(os.path.join(out, "proposals.json"), "w"), indent=1)
    log(f"PROPOSED {len(valid)} valid formulas ({dup} duplicates dropped), " + ", ".join(f"{r['member']} {len(r['valid'])}" for r in R) + f"; spent ${spent:.2f}")


# ------------------------------------------------------------------------------------------------ scoring
def score(out):
    t0 = time.time(); pr = json.load(open(os.path.join(out, "proposals.json")))["formulas"]; W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in P["windows"].items()}
    from bt.strategy.expr import demean_groups
    res = []
    for tf in ("1h", "4h"):
        F = [f for f in pr if f["bar"] == tf]
        if not F:
            continue
        d = os.path.join(out, tf); times = np.load(f"{d}/times.npy")
        tm, uni, X, Y, info = M.load(tf, out, None, min_cov=0.0); cov = {b["name"]: b.get("month_coverage") for b in info}
        win = {k: (times >= a) & (times < b) for k, (a, b) in W.items()}; mon = pd.to_datetime(times).to_period("M").astype(str)
        for f in F:
            r = {k: f[k] for k in ("key", "member", "model", "name", "bar", "horizon", "h", "sign", "expr_given", "mechanism", "source")}
            if f["key"] not in X or not cov.get(f["key"]) or cov[f["key"]] < 0.5:
                r["error"] = "no values in the month on the full panel"; res.append(r); continue
            x = np.asarray(X[f["key"]], float) * f["sign"]; y = np.asarray(Y[f["h"]], float); ic = S.ic_series(x, y, uni); lag = 2 * f["h"] + 6
            for w, m in win.items():
                s = ic[m]; ms = pd.Series(s).groupby(mon[m]).mean().dropna()
                covw = float(np.isfinite(np.where(uni[m], x[m], np.nan)).sum() / max(1, uni[m].sum()))
                r[w] = {"ic": round(float(np.nanmean(s)), 4) if np.isfinite(s).any() else None, "t": S.nw_t(s, lag), "months": int(len(ms)),
                        "months_right": int((ms > 0).sum()), "coverage": round(covw, 3)}
            r["advanced"] = bool((r["month"]["t"] or -9) >= 2.0); res.append(r)
        log(f"scored {tf}: {len(F)} formulas ({time.time() - t0:.0f}s)")
    K = sum(1 for r in res if r.get("advanced")); K0 = sum(json.load(open(os.path.join(os.path.expanduser(d), "score.json")))["advanced"] for d in P.get("prior_rounds") or [])
    bar = round(max(2.0, NormalDist().inv_cdf(1 - 1 / (2 * (K + K0) + 1))), 3) if K + K0 else None
    for r in res:
        if not r.get("advanced"):
            continue
        ok = lambda w: (r[w]["t"] or -9) >= bar and r[w]["months"] and r[w]["months_right"] >= 0.6 * r[w]["months"]
        r["testable_prehistory"] = r["prehistory"]["coverage"] >= 0.5
        r["holds_history"] = bool(ok("history")); r["holds_prehistory"] = bool(ok("prehistory")) if r["testable_prehistory"] else None
        r["holds"] = bool(r["holds_history"] and (r["holds_prehistory"] is True if P.get("holds_requires_prehistory") else r["holds_prehistory"] is not False))
    for tf in ("1h", "4h"):                                                   # edge per trade: history for every advanced formula, pre-history for holders
        H = [r for r in res if r.get("advanced") and r["bar"] == tf]
        if not H:
            continue
        d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); uni = np.load(f"{d}/uni.npy")
        close = np.load(f"{d}/close.npy").astype(float); fund = np.load(f"{d}/funding.npy").astype(float); vb = np.load(f"{d}/vb.npy").astype(float)
        day = pd.to_datetime(times - 1, unit="ns").floor("D").to_numpy()
        for r in H:
            x = np.load(f"{d}/x_{r['key']}.npy").astype(float) * r["sign"]; dm = demean_groups(M.rank_pct(x, uni), vb); r["edge"] = {}
            for w in ("history", "prehistory"):
                if w == "prehistory" and not (r["testable_prehistory"] and r.get("holds")):
                    continue
                m = (times >= W[w][0]) & (times < W[w][1]); g, fu, tr = M.top_bottom(dm, close, fund, m, r["h"])
                D = pd.DataFrame({"g": g[m], "f": fu[m], "tr": tr[m]}).groupby(day[m]).sum()
                be = float((D.g.sum() + D.f.sum()) / D.tr.sum()) * 1e4 if D.tr.sum() > 0 else None
                r["edge"][w] = {"gross_pct_yr": round(float(D.g.mean()) * 36500, 1), "funding_pct_yr": round(float(D.f.mean()) * 36500, 1),
                                "turnover_per_day": round(float(D.tr.mean()), 2), "breakeven_bps": round(be, 2) if be is not None else None,
                                "net_taker_pct_yr": round(float((D.g + D.f - TAKER * 1e-4 * D.tr).mean()) * 36500, 1),
                                "net_maker_pct_yr": round(float((D.g + D.f - MAKER * 1e-4 * D.tr).mean()) * 36500, 1)}
            log(f"edge {r['key']}: {r['edge']}")
    json.dump({"advanced": K, "advanced_earlier_rounds": K0, "bar": bar, "formulas": res}, open(os.path.join(out, "score.json"), "w"), indent=1)
    log(f"SCORE DONE: {len(res)} formulas, {K} advanced, bar {bar}, {sum(1 for r in res if r.get('holds'))} hold, "
        f"{sum(1 for r in res if r.get('holds') and ((r.get('edge') or {}).get('history') or {}).get('breakeven_bps', -1) >= TAKER)} holders reach taker cost on the history")


# ------------------------------------------------------------------------------------------------ books
def books(out):
    import stage2 as S2
    from bt.strategy.expr import demean_groups
    t0 = time.time(); sc = json.load(open(os.path.join(out, "score.json"))); W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in P["windows"].items()}
    H = [r for r in sc["formulas"] if r.get("holds") and ((r.get("edge") or {}).get("history") or {}).get("breakeven_bps", -1) >= TAKER]; res = []
    for tf in ("1h", "4h"):
        B = [r for r in H if r["bar"] == tf]
        if not B:
            continue
        d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); uni = np.load(f"{d}/uni.npy")
        close = np.load(f"{d}/close.npy").astype(float); fund = np.load(f"{d}/funding.npy").astype(float); vb = np.load(f"{d}/vb.npy").astype(float)
        live = (times >= W["prehistory"][0]) & (times < W["month"][1]); day = pd.to_datetime(times - 1, unit="ns").floor("D").to_numpy()
        for r in B:
            x = np.load(f"{d}/x_{r['key']}.npy").astype(float) * r["sign"]; dm = demean_groups(M.rank_pct(x, uni), vb); var = {}
            for N in (5, 10):
                for Hb in (r["h"], 3 * r["h"]):
                    g, fu, tr = M.top_bottom(dm, close, fund, live, Hb, n=N)
                    var[f"N{N}_H{Hb}"] = pd.Series((g + fu - TAKER * 1e-4 * tr)[live]).groupby(day[live]).sum()
            wf = S2.walk(var); st = {w: M.stats(wf, *W[w]) for w in W}
            hw, pw, mw = st["history"], st["prehistory"], st["month"]
            if P.get("book_rule") == "combined":
                st["prehistory_and_history"] = M.stats(wf, W["prehistory"][0], W["history"][1]); cw = st["prehistory_and_history"]
                hold = bool(pw and hw and mw and pw["net"] > 0 and hw["net"] > 0 and mw["net"] > 0 and cw and (cw["t"] or 0) >= 2)
            else:
                hold = bool(hw and hw["net"] > 0 and (hw["t"] or 0) >= 2 and mw and mw["net"] > 0 and (not r["testable_prehistory"] or (pw and pw["net"] > 0)))
            res.append({"key": r["key"], "member": r["member"], "bar": tf, "horizon": r["horizon"], "expr": r["expr_given"], "walk_forward": st,
                        "variants": {k: {w: M.stats(s, *W[w]) for w in W} for k, s in var.items()}, "picks": wf.attrs["picks"], "holds_as_book": hold})
            log(f"book {r['key']}: WF history {hw} pre-history {pw} month {mw} -> {'HOLDS' if hold else 'no'} ({time.time() - t0:.0f}s)")
    json.dump({"books": res}, open(os.path.join(out, "books.json"), "w"), indent=1)
    log(f"BOOKS DONE: {sum(r['holds_as_book'] for r in res)} of {len(res)} hold")


def history_feedback(out):
    """For the next round's brief, from the history window ONLY, the same for every formula that advanced (whether or not it
    held on the pre-history): its top/bottom-5 book before costs and, where it breaks even at taker cost or more, a walk-forward
    book with costs run from the history's start (so no choice depends on the pre-history)."""
    import stage2 as S2
    from bt.strategy.expr import demean_groups
    sc = json.load(open(os.path.join(out, "score.json"))); W = {k: (pd.Timestamp(a).value, pd.Timestamp(b).value) for k, (a, b) in P["windows"].items()}; res = {}
    for tf in ("1h", "4h"):
        A = [r for r in sc["formulas"] if r.get("advanced") and r["bar"] == tf]
        if not A:
            continue
        d = os.path.join(out, tf); times = np.load(f"{d}/times.npy"); uni = np.load(f"{d}/uni.npy")
        close = np.load(f"{d}/close.npy").astype(float); fund = np.load(f"{d}/funding.npy").astype(float); vb = np.load(f"{d}/vb.npy").astype(float)
        day = pd.to_datetime(times - 1, unit="ns").floor("D").to_numpy(); m = (times >= W["history"][0]) & (times < W["history"][1])
        for r in A:
            x = np.load(f"{d}/x_{r['key']}.npy").astype(float) * r["sign"]; dm = demean_groups(M.rank_pct(x, uni), vb)
            g, fu, tr = M.top_bottom(dm, close, fund, m, r["h"]); D = pd.DataFrame({"g": g[m], "f": fu[m], "tr": tr[m]}).groupby(day[m]).sum()
            be = float((D.g.sum() + D.f.sum()) / D.tr.sum()) * 1e4 if D.tr.sum() > 0 else None
            e = {"breakeven_bps": round(be, 2) if be is not None else None, "gross_pct_yr": round(float(D.g.mean()) * 36500, 1)}
            if be is not None and be >= TAKER:
                var = {}
                for N in (5, 10):
                    for Hb in (r["h"], 3 * r["h"]):
                        g, fu, tr = M.top_bottom(dm, close, fund, m, Hb, n=N)
                        var[f"N{N}_H{Hb}"] = pd.Series((g + fu - TAKER * 1e-4 * tr)[m]).groupby(day[m]).sum()
                e["walk_forward_history"] = M.stats(S2.walk(var), *W["history"])
            res[r["key"]] = e
            log(f"history feedback {r['key']}: {e}")
    json.dump(res, open(os.path.join(out, "history_feedback.json"), "w"), indent=1)


def report(out):
    pr = json.load(open(os.path.join(out, "proposals.json"))); sc = json.load(open(os.path.join(out, "score.json")))
    bk = json.load(open(os.path.join(out, "books.json")))["books"] if os.path.exists(os.path.join(out, "books.json")) else []
    src = lambda s: "paper" if "paper" in s.lower() else "previous runs" if "previous" in s.lower() else "knowledge"
    rows = {}
    for grp, key in (("member", lambda r: r["member"]), ("source", lambda r: src(r["source"]))):
        for r in sc["formulas"]:
            k = (grp, key(r)); a = rows.setdefault(k, {"valid": 0, "advanced": 0, "holds": 0, "reach_taker": 0, "books": 0})
            a["valid"] += 1; a["advanced"] += bool(r.get("advanced")); a["holds"] += bool(r.get("holds"))
            a["reach_taker"] += bool(r.get("holds") and ((r.get("edge") or {}).get("history") or {}).get("breakeven_bps", -1) >= TAKER)
        for b in bk:
            r = next(x for x in sc["formulas"] if x["key"] == b["key"]); rows[(grp, key(r))]["books"] += b["holds_as_book"]
    for m in pr["members"]:
        rows.setdefault(("member", m["member"]), {"valid": 0, "advanced": 0, "holds": 0, "reach_taker": 0, "books": 0}).update(
            proposed=m["valid"] + len(m["invalid"]), invalid=len(m["invalid"]), cost=m["cost"])
    json.dump({"bar": sc["bar"], "advanced": sc["advanced"], "rows": [{"group": g, "name": n, **v} for (g, n), v in rows.items()]},
              open(os.path.join(out, "report.json"), "w"), indent=1)
    for (g, n), v in rows.items():
        print(g, n, v)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "brief":
        t, n = build_brief(sys.argv[2]); o = os.path.expanduser(sys.argv[3]); os.makedirs(o, exist_ok=True)
        open(os.path.join(o, "prompt.txt"), "w").write(t); print(len(t), "characters,", n, "papers")
    elif m == "propose":
        propose(sys.argv[2], os.path.expanduser(sys.argv[3]))
    elif m == "score":
        score(os.path.expanduser(sys.argv[2]))
    elif m == "books":
        books(os.path.expanduser(sys.argv[2]))
    elif m == "history_feedback":
        history_feedback(os.path.expanduser(sys.argv[2]))
    elif m == "report":
        report(os.path.expanduser(sys.argv[2]))
