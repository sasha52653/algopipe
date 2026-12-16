"""The mechanism tree: the council's search, rooted in economic claims and kept across campaigns.

A CLAIM is the root of a branch: who is forced or biased into trading, who takes the other side, why the price has not
adjusted, and where the claim comes from (the venue's own rules, a paper, the model's market knowledge, or an anomaly in
the data). A claim comes with PREDICTIONS, each a test the backtester runs on development at the level of the signal,
before any strategy exists:

  main       the effect itself
  side       what else must be true if the story is right (a dose-response, where it is stronger, who it hits)
  falsifier  a placebo: a case the story says shows NO effect

  cross test   the score ranks the coins; a book long the top and short the bottom fifth, held h bars (loop.ic_profile)
  timing test  the score's sign is a position in each coin (0 or missing: none), held h bars (timing_profile)

Every prediction is measured over its whole small grid (parameters x holding periods) and judged by the MEDIAN variant,
so no variant is selected; measuring a prediction again in another way raises the bar it must clear (z_needed). A claim
whose main prediction holds, whose placebos show nothing and half of whose side predictions hold is COHERENT, and only
a coherent claim may be implemented as a strategy (the idea pipeline: grid, walk-forward tuner, gate, one validation
shot per claim). Each further implementation of a claim raises its bar too.

The search is best-first over the tree, by a deterministic scheduler (no model picks the next step): each round every
member gets one MOVE on one node - propose a new claim, explain an anomaly, measure a claim again, or implement a
coherent claim with a typed change chosen from the last implementation's diagnosis. The tree (claims.json in the
config's tree.path) outlives the campaign: the next one starts from every claim, test and implementation so far."""
from __future__ import annotations
import itertools, json, math, os, re, time
from statistics import NormalDist
import numpy as np, pandas as pd
from . import tune as TU

ORIGINS = ("venue", "literature", "knowledge", "data")
KINDS = ("main", "side", "falsifier")
DEFAULT = {"max_open": 14, "max_impl": 8, "max_measure": 3, "max_variants": 12, "base_p": 0.0228, "weak_t": 1.0, "none_t": 1.5,
           "share": 0.6, "weak_share": 0.5, "near_t": 0.5, "side_share": 0.5, "data_extra_t": 0.5, "anomalies_top": 6, "anomaly_asks": 2,
           "universe": {"min_adv_usd": 2e6, "adv_days": 7, "min_history_days": 60}, "min_trades": 50, "min_clusters": 20,
           "book": {"n": 10, "min": 25, "n_gated": 6, "min_gated": 15},
           "majors": ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE", "SUI"], "max_limit_days": 30,
           "edge_cost": 2.0, "rep_t": 1.0, "rep_share": 0.5, "confirm_t": 0.5, "confirm_t_alone": 1.0, "confirm_share": 0.6, "foci": True}

CLOSED = ("refuted", "unreplicated", "unconfirmed", "shot", "abandoned")       # a claim nobody works on again

# Where a single trade can earn several times what it costs: the areas a new claim is steered to, in rotation
# (tree.foci: true for these, false for none, or a list of {"name", "text"}).
FOCI = [
    {"name": "slow", "text": "a SLOW effect: positions held for days to weeks (a cross test whose shortest hold is at least 3 days of bars, on a score that "
                              "changes slowly), so that trading costs are a small part of what the effect earns"},
    {"name": "event", "text": "a RARE, LARGE dislocation: a timing test on an event that happens at most a few times a month per coin and should move the "
                               "price by well over 50 bps afterwards (a round trip costs about 21 bps)"},
    {"name": "carry", "text": "CARRY: who pays whom to hold a position (funding, the premium over the oracle), when that payment is larger than the risk "
                               "of collecting it, and what forces the payer to keep paying"},
    {"name": "free", "text": ""},
    {"name": "both_venues", "text": "an effect that should exist on EVERY perpetual-futures exchange, because the mechanism is about leverage, funding or "
                                     "liquidation rules they all share: state it with inputs both exchanges have, so that it can be replicated"},
]


def foci_of(spec: dict) -> list[dict]:
    f = spec.get("foci")
    return [] if not f else (FOCI if f is True else [x for x in f if isinstance(x, dict) and x.get("name")])


def gates_text(spec: dict, rep: dict | None, conf: dict | None) -> str:
    """What a claim's author is told about the checks after coherence (the windows' labels come from the config)."""
    L = [f"EDGE AGAINST COST. The main prediction holds only if, at its median variant, the effect before costs is at least {spec['edge_cost']:g} times "
         "the trading costs of the test. An effect that only just covers its costs on development does not survive later data."]
    if rep:
        L.append(f"REPLICATION. When a claim is coherent, its main prediction is measured again, unchanged, on {rep.get('label', 'the other exchange')}. "
                 f"If the effect is absent there (median t below {spec['rep_t']:g}, in the direction you predicted) the claim is CLOSED as unreplicated. "
                 "So write the main prediction with inputs both exchanges have" + (f" ({rep['inputs']})" if rep.get("inputs") else "")
                 + " unless the mechanism is truly specific to one exchange; a formula the other exchange cannot compute is not replicated and "
                 "must clear a higher bar in the confirmation below.")
    if conf:
        L.append(f"CONFIRMATION. A coherent claim's main prediction is then measured ONCE, unchanged, on {conf.get('label', 'a later period')}: "
                 "a period nobody has developed on. You are told only whether it passed. A claim that fails is CLOSED for good: no second "
                 "measurement, no implementation. Most patterns found on development fail here, so do not offer a main prediction that only "
                 "just holds, or holds for a few of its variants; prefer an effect that is large and holds across its whole grid. A claim that "
                 "passes has the book its main prediction was tested as (the same formula, grid and holding periods, tuned walk-forward) "
                 + ("judged once as a strategy on the same hidden months" if conf.get("final") else "sent straight to its one final shot")
                 + ", so the main prediction IS the strategy: state it as you would trade it.")
    return "AFTER A CLAIM IS COHERENT\n" + "\n".join(L)


def gate(p: dict, res: list[dict], t_need: float, share_need: float) -> dict:
    """The main prediction on other data (the other exchange, or the confirmation window): the median variant, in the
    predicted direction. state: holds, fails, or na (most variants could not be measured there)."""
    done = [r for r in res if r.get("t") is not None]
    out = {"variants": len(res), "tested": len(done)}
    if len(done) < max(1, math.ceil(len(res) / 2)):
        return {**out, "state": "na", "why": str(next((r["error"] for r in res if r.get("error")), "too few observations"))[:200]}
    st, sn, _ = signed(p, done)
    out.update(med_t=round(float(np.median(st)), 2), med_net=round(float(np.median(sn)), 1), share=round(float((sn > 0).mean()), 2),
               need=f"median t >= {t_need:g}, median net > 0, {share_need:.0%} of variants positive")
    out["state"] = "holds" if out["med_t"] >= t_need and (out["med_net"] > 0 or t_need < 0) and out["share"] >= share_need else "fails"   # a negative bar switches the check off
    return out


def signed(p: dict, done: list[dict]):
    """(t, net, effect / cost) of each measured variant in the predicted direction, each AFTER that direction's own costs.
    The low side earns the mirror image before costs and pays the same costs, so its t is measured as such (t_low), not
    the high side's t with the sign turned (records measured before t_low existed fall back on that)."""
    lo = p["expect"] == "low"; sgn = -1.0 if lo else 1.0
    cost = lambda r: (r.get("cost", 0.0) if p["test"] == "cross" else r.get("gross", r["net"]) - r["net"])
    st = np.array([(r["t_low"] if r.get("t_low") is not None else -r["t"]) if lo else r["t"] for r in done], float)
    sn = np.array([r["net"] if not lo else r.get("net_low", -r.get("gross", r["net"]) - cost(r)) for r in done], float)
    g = float(np.median([sgn * r.get("gross", r["net"]) for r in done])); c = float(np.median([abs(cost(r)) for r in done]))
    return st, sn, (round(g / c, 2) if c > 1e-9 else None)

CLAIM_ANSWER = """CLAIMS AND PREDICTIONS. Your task this round is a CLAIM, not a strategy. A claim is an economic mechanism stated so that it
can be wrong: who is FORCED or biased into trading, who takes the other side, and why the price has not adjusted. Then the
predictions that follow from it, each one a test the backtester runs on development at the level of the signal:
- exactly one "main" prediction: the effect itself;
- one to three "side" predictions: what else must be true if the story is right and need not be true otherwise (it is stronger
  where the forcing is stronger, it hits the coins the story says, a dose-response, it shows on another timeframe);
- one or two "falsifier" predictions: a placebo. A case that looks similar but where the story says there is NO effect
  ("expect": "none"), such as the same price move without the forcing. A claim without a placebo that could fail is not accepted.
A prediction is a formula in the strategy language (the reference above), with "$NAME" parameters and a small "grid" if a number
could reasonably differ, and one to three holding periods "hold" in bars. Three kinds of test:
- "test": "cross": the formula ranks the coins at each bar; the test is a book long the top fifth and short the bottom fifth by the
  formula, held `hold` bars, after trading costs and funding. "expect": "high" (high values outperform), "low" or "none".
  Restrict a test to a subset with where(condition, score, 0/0); at least 10 coins must have a value at a bar for it to count.
- "test": "timing": the formula's SIGN is a position in each coin at each bar (> 0 long, < 0 short, 0 or missing: none), held
  `hold` bars; the test is the mean net return per trade after costs and funding. "expect": "high" means the positions earn.
  Use where(condition, 1, 0/0) for "buy when the condition holds". This is the test for events and market-wide states.
  Add "hedge": true to a timing prediction to measure each trade AGAINST BITCOIN: the position's return minus its beta times
  BTC's over the same hold, paying costs on the hedge leg too. Use it when the claim is about the coin itself and the event
  comes with a market-wide move (a liquidation cascade, a market selloff) that would otherwise be all the test sees.
  Add "coins": ["BTC", "ETH"] to a timing prediction to trade ONLY the named coins (from {majors}) when the claim is about
  them and not about the average coin; naming coins is a choice, so such a main prediction must clear a higher t.
- "test": "trade": a TRADE RULE WITH MANAGED EXITS, one position per coin at a time. The formula's sign at a bar's close is the
  signal (> 0 long, < 0 short); the trade is entered at the NEXT bar's open and leaves at the first of the exits in
  "exit": {{"stop": s, "target": g, "trail": r, "limit": <bars>, "unit": "pct"|"vol"}} (limit and at least one other): stop = an
  adverse move of s from entry, trail = an adverse move of r from the best price since entry, target = a favourable move of g,
  limit = the most bars held. Distances are fractions of the entry price ("pct": 0.03 = 3%) or multiples of the coin's daily
  volatility at entry ("vol"). Every bar's high and low are checked; a bar that reaches both the target and a loss exit is booked
  as the loss. No "hold". An exit value may be a "$NAME" from the grid. "expect": "high" (the rule earns per trade after costs
  and funding) or "none". Use it for breakouts, trend entries with a trailing stop, mean reversion with a target: claims whose
  edge is in the EXIT, which a fixed holding period cannot test. With "coins" it runs on the named coins only; without, on every
  coin of the universe. Use the finest timeframe available, so that the exits are checked inside the move.
- "test": "spread": A SPREAD BETWEEN TWO LEGS, one position at a time. "legs": {{"a": ["ETH"], "b": ["BTC"]}} names the coins (each leg
  one coin or an equal-weight basket of up to 6; any coin of this exchange). "spread": {{"hedge_bars": H, "z_bars": Z, "entry": e,
  "exit": x, "stop": s, "limit": <bars>, "direction": "revert"|"follow"}}. At each close: s = log A - beta x log B with beta the
  least-squares slope over the last H bars (H = 0: equal dollars on each leg), z = how many deviations s is from its mean over the
  last Z bars. "revert": when |z| >= e, buy the cheap leg and sell the dear one; leave when z is back at x (default 0), at
  |z| >= s (the stop: the relation broke), or after the limit. "follow": trade WITH the gap (buy the leg that is ahead), leave
  when |z| has faded to x or after the limit; no stop. Entered and left at the NEXT bar's open; both legs pay costs (about 21 bps
  of the notional per round trip) and funding. The formula "expr" is the CONDITION for entering (true where > 0, read on leg a's
  first coin; market-wide conditions such as mkt(bars=..) or mkt_volr() are the same for every coin): "1" for no condition. No
  "hold". "expect": "high" or "none". Any number in "spread" may be a "$NAME" from the grid. Naming legs is a choice, so such a
  main prediction must clear a higher t.
A prediction may instead compare itself with another: "vs": "<id>" means its effect is LARGER than that prediction's (same kind
of test): the way to state "stronger when open interest fell more".
COSTS DECIDE. Every test is after trading costs (about 10 bps a side) and funding. A cross book that replaces most of its names
every day pays about 60% a year, every 4 hours about 350%: an effect of a few percent a year needs holding periods of days, or a
score that changes slowly. Choose `hold` and lookbacks so the book turns over slowly unless the effect you claim is large; a
timing trade pays about 21 bps a round trip, so it must be rare and large.
All variants of a prediction (grid x holds, at most {max_variants}) are measured and the MEDIAN is judged, so give honest ranges, not
a tuned value. The main prediction must hold with a median t of at least {t1:.1f}; measuring it again another way raises that bar.
A claim that is coherent (main holds, placebos show nothing, half the side predictions hold) may then be implemented as a
strategy; one that is not stays open for another measurement or is refuted.
"origin" is where the claim comes from: "venue" (it follows from a rule in VENUE MECHANICS: name it, "source": "M<n>"),
"literature" ("source": "arXiv:<id>"), "knowledge" (your knowledge of markets) or "data" (prompted by an anomaly in the data:
held to a higher bar, and its side predictions must use inputs other than the anomaly's own formula).

Answer with one JSON object and nothing else:
{{"claim": "<short stable name>", "origin": "venue|literature|knowledge|data", "source": "<M<n>, arXiv:<id>, or the anomaly's formula; else omit>",
 "mechanism": {{"forced": "<who is forced or biased into trading, and when>", "counterparty": "<who takes the other side and earns>",
               "persists": "<why the price has not adjusted>"}},
 "predictions": [{{"id": "p1", "kind": "main|side|falsifier", "text": "<the prediction in plain words>", "test": "cross|timing|trade|spread",
                  "bar": "<timeframe>", "expr": "<formula, may hold $NAME>", "grid": {{"<NAME>": [<values>]}}, "hold": [<bars>],
                  "expect": "high|low|none", "vs": "<id, optional>", "coins": [<optional names>], "exit": {{<for a trade test>}}, "legs": {{<for a spread test>}}, "spread": {{<for a spread test>}}}}, ...]}}"""

REMEASURE = """This round you MEASURE AGAIN an existing claim whose predictions did not all hold. Keep the claim and its mechanism; give new
formulas only for the predictions you change (same "id"), and you may add a side prediction or a placebo. Change the measurement,
not the story: another input for the same quantity, another timeframe, a cleaner condition. Each new measurement of a prediction
raises the bar it must clear, so do not re-submit a formula with small changes. If you conclude the claim is wrong, answer
{"claim": "<its name>", "abandon": "<why>"}. Otherwise answer in the claim format with the same "claim" name."""

IMPLEMENT = """This round you IMPLEMENT a coherent claim as a strategy: an idea with a grid in the format above, with "idea" set to the claim's
name exactly. Build it from the predictions that held (their formulas, holding periods and conditions are development results you
can use); the move named in your task says what to change relative to the claim's last implementation. Add "move": "<the move>"."""

MOVES = {
    "first": "first implementation: trade the main prediction as it was measured (its formula, the holding periods where it held), in a simple book; no extra conditions yet",
    "change_horizon": "change_horizon: the grid was not broadly profitable; move the holding-period and lookback ranges to where the claim's predictions held, and keep the formula",
    "change_universe": "change_universe: trade the coins the mechanism is about (the side predictions say where the effect is stronger): liquidity floor, number of names, history",
    "add_condition": "add_condition: the result was positive but below the bar; restrict the book with where() to the state in which a side prediction showed the effect is stronger (one condition)",
    "neutralize": "neutralize: remove what the mechanism does not claim: demean the score, rank within liquidity, or subtract the market's move, so the return is the effect and not beta",
    "diversify": "diversify: one coin or one month carried the profit; more names a side, a max_weight rule, a broader universe, a longer staggered hold",
    "regime": "regime: the profit sat in one period; add the market-state condition the mechanism implies (when is the forcing active?) as a where() gate or a timing basket",
    "swap_input": "swap_input: measure the forcing with another input that held in the predictions (a different proxy for the same quantity), keep the book",
    "flip": "flip: the last implementation traded the claim UPSIDE DOWN (its score's top names underperformed, as the claim itself predicts for high values); the score must be the NEGATIVE of the formula so the book is long what the claim says outperforms. Change nothing else",
    "cut_turnover": "cut_turnover: trading costs took most of what the signal earned (see the claim's last implementation: its gross return and its costs). Keep the score and the names; TRADE LESS: add \"keep\": K to the top_bottom book (a no-trade band: a held name stays while it ranks within the top or bottom n + K; put K in the grid, around n), with \"hold_bars\": 1 or a short hold; or smooth the score with ema() so the ranking changes slowly. Do not add conditions",
    "combine": "combine: blend this claim's score with the score of another coherent claim in the tree whose returns should differ (a sum of ranks), same book",
}


NEED = """IF THE TOOLS OR THE DATA CANNOT EXPRESS IT. You are not limited to what this campaign holds. If what the claim really needs is missing,
do not bend the idea to fit silently: do the best version you can AND add to your answer
  "engine_needed": {"kind": "engine|data|venue|timeframe|shape", "what": "<what is missing, one sentence>", "why": "<what it would let this claim do, and how much it matters>"}
kind: engine = a function, a statistic or a kind of test; data = a dataset to download (say which source if you know one that is public);
venue = another exchange or asset class to develop, replicate or trade on; timeframe = bars shorter or longer than this campaign's;
shape = a strategy that is not "rank the coins, long the top, short the bottom" or a timing sign (a pair or spread, a hedged book,
a per-coin trend with its own sizing, a dated event, a combination of weak signals).
A person reads these requests after every campaign, builds or downloads the ones that come up, and tells the next campaign what was added
(the no-trade band, the spot-market tables and the order-book table all came from this). The list below shows what was asked already:
repeat a request ONLY by adding "second": true when your claim needs the same thing, so that it is counted. Ask only for what is truly missing."""


def needs_text(path: str, limit: int = 30) -> str:
    """The engine requests filed so far (engine_requests.jsonl in the tree's folder), newest last."""
    if not os.path.exists(path):
        return ""
    rows = [json.loads(x) for x in open(path)][-limit:]
    if not rows:
        return ""
    return ("REQUESTS ALREADY FILED (to support one, add \"second\": true with the same \"what\"; do not reword it):\n"
            + "\n".join(f"- [{r.get('kind', 'engine')}] {r.get('what', '')[:200]}" for r in rows if not r.get("second")))


def spec_of(cfg: dict) -> dict:
    t = cfg.get("tree") if isinstance(cfg.get("tree"), dict) else {}
    return {**DEFAULT, **t, "universe": {**DEFAULT["universe"], **(t.get("universe") or {})}, "book": {**DEFAULT["book"], **(t.get("book") or {})}}


def luck_bar(trials: int) -> float:
    """The t the best of `trials` worthless ideas reaches by luck alone (about 2.3 at 100, 2.7 at 300, 3.1 at 1,000):
    with tree.trial_bar, a main prediction must beat it, counting every claim the tree has measured."""
    return float(NormalDist().inv_cdf(1.0 - 1.0 / (max(1, int(trials)) + 1.0)))


def main_bar(spec: dict, trials: int, tries: int = 1, pred: dict | None = None) -> float:
    """The t a main prediction needs: its own tries (z_needed), and with tree.trial_bar the tree's luck bar if higher.
    A prediction that names its coins chose them: every name on the list it chose from counts as a try."""
    if pred is not None and (pred.get("coins") or pred.get("legs")):
        tries += len(spec["majors"])
    z = z_needed(tries, spec["base_p"])
    return max(z, luck_bar(trials)) if spec.get("trial_bar") else z


def z_needed(attempts: int, base_p: float = DEFAULT["base_p"]) -> float:
    """The t a result must reach when it is the best of `attempts` tries (Bonferroni on a one-sided p): 2.0, 2.28, 2.43, 2.54..."""
    return float(NormalDist().inv_cdf(1.0 - base_p / max(1, int(attempts))))


# ------------------------------------------------------------------------------------------------ the tests
def forward(close: np.ndarray, funding, h: int) -> np.ndarray:
    """The h-bar simple return of a long from each bar's close, net of the funding it pays over the hold. A coin that
    stops trading during the hold leaves at its last price (as the strategy engine closes it): the trade is kept."""
    px = np.where(close > 0, close, np.nan); f = np.full_like(px, np.nan, dtype=float)
    last = pd.DataFrame(px).ffill().to_numpy().reshape(px.shape)
    f[:-h] = last[h:] / px[:-h] - 1
    if funding is not None:
        cf = np.cumsum(np.nan_to_num(np.asarray(funding, float)), 0); f[:-h] -= cf[h:] - cf[:-h]
    return f


def timing_profile(x: np.ndarray, close: np.ndarray, uni: np.ndarray, rows: np.ndarray, h: int, cost: float, funding=None,
                   bars_per_day: float = 24.0, min_trades: int = 50, min_clusters: int = 20, hedge=None, detail: bool = False) -> dict | None:
    """The sign of x as a position in each coin, held h bars: mean net return per trade (bps) after a round trip's costs and
    funding, with a t clustered by blocks of max(h, one day) bars (trades in a block share their market move). Also the t
    of the same trades before costs (t_gross: what a placebo is judged on, since a trade with no effect loses its costs)
    and of the OPPOSITE positions after their own costs (t_low, net_low: turning a trade round does not hand its costs
    back). None when the hold is longer than the data. detail: also each trade's entry bar (_ti) and net return as taken
    (_net) and turned round (_net_low), kept even when the trades are too few for a t."""
    if h >= len(close) - 1:
        return None
    f = forward(close, funding, h); legs = 1.0
    if hedge is not None:                                                     # (beta known at the bar, the factor's forward return): each position
        beta, ff = hedge; beta = np.where(np.isfinite(beta), beta, np.nan)    # carries an opposite factor leg of beta, which is traded and pays costs too
        f = f - beta * ff[:, None]; legs = 1.0 + np.abs(beta)
    from .loop import exits_inside
    pos = np.sign(np.where(uni & np.isfinite(x), x, 0.0))
    ok = (pos != 0) & np.isfinite(f) & exits_inside(rows, h)[:, None]         # the trade ends inside the window too
    ti, ci = np.nonzero(ok)
    g0 = pos[ti, ci] * f[ti, ci]; paid = 2.0 * cost * (legs[ti, ci] if hedge is not None else 1.0)
    each = {"_ti": ti, "_net": g0 - paid, "_net_low": -g0 - paid} if detail else {}     # every trade: its entry bar and what it earned each way round
    if len(ti) < min_trades:
        return {"n": int(len(ti)), "error": f"only {len(ti)} trades (needs {min_trades})", **each}
    cl = ti // int(max(h, round(bars_per_day)))
    if len(np.unique(cl)) < min_clusters:
        return {"n": int(len(g0)), "error": f"the trades fall in only {len(np.unique(cl))} separate periods (needs {min_clusters})", **each}

    def tc(v):
        m = float(v.mean()); g = pd.Series(v - m).groupby(cl).sum(); se = math.sqrt(float((g ** 2).sum())) / len(v)
        return m, (round(m / se, 2) if se > 0 else 0.0)
    (m, t), (_, tg), (ml, tl) = tc(g0 - paid), tc(g0), tc(-g0 - paid)
    return {"n": int(len(g0)), "clusters": int(len(np.unique(cl))), "net": round(m * 1e4, 1), "gross": round(float(g0.mean()) * 1e4, 1),
            "t": t, "t_gross": tg, "t_low": tl, "net_low": round(ml * 1e4, 1), "coins": int(len(np.unique(ci))), **each}


EXIT_KEYS = ("stop", "target", "trail")


def exit_of(p: dict, combo: dict) -> dict:
    """A trade prediction's exit with its "$NAME" values taken from one grid combination."""
    return {k: (combo[v[1:]] if isinstance(v, str) and v.startswith("$") else v) for k, v in (p.get("exit") or {}).items()}


def check_exit(ex, grid: dict, bars_per_day: float, spec: dict) -> str | None:
    if not isinstance(ex, dict) or set(ex) - {*EXIT_KEYS, "limit", "unit"}:
        return "\"exit\" is an object with \"limit\" (bars) and at least one of \"stop\", \"target\", \"trail\", and optionally \"unit\": \"pct\" or \"vol\""
    if ex.get("unit", "pct") not in ("pct", "vol"):
        return "exit \"unit\" is \"pct\" (fractions of the entry price) or \"vol\" (multiples of the coin's daily volatility at entry)"
    if "limit" not in ex or not any(k in ex for k in EXIT_KEYS):
        return "an exit needs \"limit\" (the most bars a trade is held) and at least one of \"stop\", \"target\", \"trail\""
    for k, v in ex.items():
        if k == "unit":
            continue
        vals = grid.get(v[1:]) if isinstance(v, str) and v.startswith("$") else [v]
        if vals is None:
            return f"exit {k}: the grid does not define {v}"
        for x in vals:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not x > 0:
                return f"exit {k} must be a positive number, got {x!r}"
            if k == "limit" and (x != int(x) or x > float(spec["max_limit_days"]) * bars_per_day):
                return f"exit limit is a whole number of bars, at most {spec['max_limit_days']} days ({int(float(spec['max_limit_days']) * bars_per_day)} bars)"
            if k != "limit" and x > (1.0 if ex.get("unit", "pct") == "pct" else 20.0):
                return f"exit {k} {x!r} is too large (pct: a fraction of the entry price, 0.05 = 5%; vol: multiples of daily volatility)"
    return None


def coin_columns(instruments, coins) -> np.ndarray:
    """Which of the panel's instruments trade the named coins (BTC matches hl:perp:BTC and binance:perp:BTCUSDT)."""
    from bt.data.panel import asset_of
    want = {str(c).upper() for c in coins}
    return np.array([asset_of(i, {}).upper() in want for i in instruments], bool)


def daily_vol(close: np.ndarray, bars_per_day: float, days: int = 30) -> np.ndarray:
    """Each coin's daily volatility as known at each bar: the standard deviation of its bar returns over the last `days`
    days (at least a third of them), scaled to a day."""
    n = max(int(round(days * bars_per_day)), 6)
    r = pd.DataFrame(close).pct_change(fill_method=None)
    return (r.rolling(n, min_periods=max(n // 3, 5)).std() * math.sqrt(bars_per_day)).to_numpy()


def trade_profile(x: np.ndarray, open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, uni: np.ndarray, rows: np.ndarray, ex: dict,
                  cost: float, funding=None, bars_per_day: float = 24.0, vol: np.ndarray | None = None, min_trades: int = 50, min_clusters: int = 20,
                  detail: bool = False) -> dict | None:
    """A trade rule with managed exits, one position per coin at a time. The sign of x at a bar's close is the signal
    (> 0 long, < 0 short); the trade is entered at the NEXT bar's open and leaves at the first of:
      stop    an adverse move of ex["stop"] from the entry price
      trail   an adverse move of ex["trail"] from the best price since entry (highs for a long, lows for a short, up to
              the previous bar: the level is known before the bar starts)
      target  a favourable move of ex["target"] from the entry price
      limit   the close of the limit-th bar held
    Each bar's low and high are checked against the levels: an exit is filled at its level, or at the bar's open if the
    bar opened beyond it. The order of the high and the low inside a bar is not known, so a bar that reaches both a loss
    exit and the target is booked as the loss. unit "pct": the distances are fractions of the entry price; "vol":
    multiples of the coin's daily volatility at the signal bar (vol). A signal while the coin is in a trade is ignored.
    A coin that stops trading leaves at its last price. Result per trade, after a round trip's costs and the funding
    paid while held: mean net and gross (bps), t clustered by blocks of max(limit, one day) bars of entry time, the t
    before costs (t_gross), the share of winners, the mean bars held and how the trades ended. None when the limit is
    longer than the data."""
    T, N = close.shape; L = int(ex["limit"])
    if L + 2 >= T:
        return None
    unit = ex.get("unit", "pct")
    if unit == "vol" and vol is None:
        raise ValueError("unit vol needs the coins' daily volatility")
    cff = pd.DataFrame(np.where(close > 0, close, np.nan)).ffill().to_numpy()                    # a missing bar trades at the last price
    fix = lambda a: np.where(np.isfinite(a) & (a > 0), a, cff)
    O, H, Lw = fix(open_), np.fmax(fix(high), cff), np.fmin(fix(low), cff)
    sig = np.sign(np.where(uni & np.isfinite(x), x, 0.0)); sig[~rows] = 0.0
    ti, ci = np.nonzero(sig[:-1] != 0)
    e = ti + 1; sd = sig[ti, ci]; ep = np.where(np.isfinite(open_[e, ci]) & (open_[e, ci] > 0), open_[e, ci], np.nan)
    u = np.ones(len(ti)) if unit == "pct" else vol[ti, ci]
    inside = np.zeros(T, bool); inside[:T - L] = rows[1:T - L + 1] & rows[L:]   # the entry bar and the last bar a trade may hold are in the window
    ok = np.isfinite(ep) & np.isfinite(u) & (u > 0) & (e + L - 1 <= T - 1) & inside[ti]
    ti, ci, e, sd, ep, u = ti[ok], ci[ok], e[ok], sd[ok], ep[ok], u[ok]
    if not len(e):
        return {"n": 0, "error": f"only 0 trades (needs {min_trades})"}
    stop = ep * (1 - sd * float(ex["stop"]) * u) if "stop" in ex else None
    tgt = ep * (1 + sd * float(ex["target"]) * u) if "target" in ex else None
    best = ep.copy(); alive = np.ones(len(e), bool); xb = e + L - 1; xp = np.full(len(e), np.nan); why = np.zeros(len(e), np.int8)   # 0 time, 1 stop, 2 trail, 3 target
    for k in range(L):
        a = np.flatnonzero(alive)
        if not len(a):
            break
        b = e[a] + k; c = ci[a]; s_ = sd[a]; o, h, l = O[b, c], H[b, c], Lw[b, c]
        adv = np.where(s_ > 0, l, h); fav = np.where(s_ > 0, h, l)
        lvl = np.full(len(a), np.nan); kind = np.zeros(len(a), np.int8)
        if stop is not None:
            lvl = stop[a]; kind[:] = 1
        if "trail" in ex:
            tl = best[a] * (1 - s_ * float(ex["trail"]) * u[a])
            closer = ~np.isfinite(lvl) | (s_ * (tl - lvl) > 0)                                  # the level the price meets first
            lvl = np.where(closer, tl, lvl); kind = np.where(closer, 2, kind).astype(np.int8)
        lose = np.isfinite(lvl) & (s_ * (adv - lvl) <= 0)
        win = ~lose & (s_ * (fav - tgt[a]) >= 0) if tgt is not None else np.zeros(len(a), bool)
        px = np.where(lose, np.where(s_ > 0, np.minimum(lvl, o), np.maximum(lvl, o)), np.where(win, np.where(s_ > 0, np.maximum(tgt[a], o), np.minimum(tgt[a], o)) if tgt is not None else np.nan, np.nan))
        out = lose | win
        if k == L - 1:                                                                          # the time limit: out at this bar's close
            px = np.where(out, px, cff[b, c]); out = np.ones(len(a), bool)
        j = a[out]; xb[j] = b[out]; xp[j] = px[out]; why[j] = np.where(lose, kind, np.where(win, 3, 0))[out]; alive[j] = False
        m = a[~out]; best[m] = np.where(s_[~out] > 0, np.fmax(best[m], h[~out]), np.fmin(best[m], l[~out]))
    keep = np.zeros(len(e), bool)                                                               # one position per coin: a signal during a trade is ignored
    order = np.lexsort((e, ci)); co = ci[order]; st = np.flatnonzero(np.r_[True, co[1:] != co[:-1]]); en = np.r_[st[1:], len(co)]
    for a0, a1 in zip(st, en):
        ids = order[a0:a1]; ee = e[ids]; i = 0
        while i < len(ids):
            keep[ids[i]] = True
            i = int(np.searchsorted(ee, xb[ids[i]], side="right"))
    ci, e, sd, ep, xb, xp, why = ci[keep], e[keep], sd[keep], ep[keep], xb[keep], xp[keep], why[keep]
    g0 = sd * (xp / ep - 1)
    if funding is not None:
        cf = np.cumsum(np.nan_to_num(np.asarray(funding, float)), 0); g0 = g0 - sd * (cf[xb, ci] - cf[e - 1, ci])
    each = {"_ti": e, "_net": g0 - 2.0 * cost} if detail else {}             # every trade: its entry bar and what it earned
    if len(e) < min_trades:
        return {"n": int(len(e)), "error": f"only {len(e)} trades (needs {min_trades})", **each}
    cl = e // int(max(L, round(bars_per_day)))
    if len(np.unique(cl)) < min_clusters:
        return {"n": int(len(e)), "error": f"the trades fall in only {len(np.unique(cl))} separate periods (needs {min_clusters})", **each}

    def tc(v):
        m = float(v.mean()); g = pd.Series(v - m).groupby(cl).sum(); se = math.sqrt(float((g ** 2).sum())) / len(v)
        return m, (round(m / se, 2) if se > 0 else 0.0)
    (m, t), (_, tg) = tc(g0 - 2.0 * cost), tc(g0)
    share = lambda w: round(float((why == w).mean()), 2)
    return {"n": int(len(e)), "clusters": int(len(np.unique(cl))), "net": round(m * 1e4, 1), "gross": round(float(g0.mean()) * 1e4, 1), "t": t, "t_gross": tg,
            "coins": int(len(np.unique(ci))), "win": round(float((g0 - 2.0 * cost > 0).mean()), 2), "bars_held": round(float((xb - e + 1).mean()), 1),
            "ended": {"stop": share(1), "trail": share(2), "target": share(3), "time": share(0)}, **each}


SPREAD_KEYS = ("hedge_bars", "z_bars", "entry", "exit", "stop", "limit")


def spread_of(p: dict, combo: dict) -> dict:
    """A spread test's numbers with this variant's grid values in place."""
    sp = p["spread"]; val = lambda v: combo[v[1:]] if isinstance(v, str) and v.startswith("$") else v
    return {**{k: val(sp[k]) for k in SPREAD_KEYS if sp.get(k) is not None}, "direction": sp.get("direction", "revert")}


def check_spread(p: dict, grid: dict, bars_per_day: float, spec: dict) -> str | None:
    """The shape of a spread test's "legs" and "spread"."""
    lg = p.get("legs")
    if not isinstance(lg, dict) or set(lg) != {"a", "b"}:
        return "a spread test needs \"legs\": {\"a\": [<coins>], \"b\": [<coins>]}"
    names = []
    for k in ("a", "b"):
        v = lg[k]
        if not isinstance(v, list) or not 1 <= len(v) <= 6 or any(not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9]{1,12}", c) for c in v):
            return f"leg {k}: 1 to 6 coin names"
        names += [c.upper() for c in v]
    if len(set(names)) != len(names):
        return "a coin may appear once, in one leg"
    known = spec.get("spread_coins")
    if known:
        miss = [c for c in names if c not in known]
        if miss:
            return f"not traded here: {', '.join(miss)} (a leg names coins of this exchange, e.g. {', '.join(sorted(known)[:12])}, ...)"
    sp = p.get("spread")
    if not isinstance(sp, dict) or set(sp) - set(SPREAD_KEYS) - {"direction"}:
        return f"\"spread\" takes {', '.join(SPREAD_KEYS)} and \"direction\""
    if sp.get("direction", "revert") not in ("revert", "follow"):
        return "\"direction\" is \"revert\" or \"follow\""
    lim = {"hedge_bars": (0, 365 * bars_per_day), "z_bars": (10, 365 * bars_per_day), "entry": (0.5, 6.0), "exit": (-1.0, 3.0), "stop": (1.0, 12.0), "limit": (1, int(float(spec["max_limit_days"]) * bars_per_day))}
    out = {}
    for k in SPREAD_KEYS:
        v = sp.get(k)
        if v is None:
            if k in ("z_bars", "entry", "limit"):
                return f"\"spread\" needs {k}"
            continue
        vals = grid.get(v[1:]) if isinstance(v, str) and v.startswith("$") else [v]
        if vals is None:
            return f"{k}: {v} is not in the grid"
        for x in vals:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not lim[k][0] <= x <= lim[k][1]:
                return f"{k}: a number from {lim[k][0]:g} to {lim[k][1]:g}"
            if k in ("hedge_bars", "z_bars", "limit") and int(x) != x:
                return f"{k}: a whole number of bars"
        out[k] = vals
    if any(0 < h < 20 for h in out.get("hedge_bars", [0])):
        return "hedge_bars: 0 (equal dollars on each leg) or at least 20 bars"
    if sp.get("direction", "revert") == "follow" and sp.get("stop") is not None:
        return "a \"follow\" spread has no stop (it leaves when the gap fades to \"exit\", or at the limit)"
    if min(out["entry"]) <= max(out.get("exit", [0.0])):
        return "entry must be above exit"
    if out.get("stop") and min(out["stop"]) <= max(out["entry"]):
        return "stop must be above entry"
    return None


def leg_columns(instruments, legs: dict) -> tuple[list, list]:
    """The panel columns of each leg's coins; raises when one is not in this data."""
    from bt.data.panel import asset_of
    at = {}
    for i, n in enumerate(instruments):
        at.setdefault(asset_of(n, {}).upper(), i)
    out = []
    for k in ("a", "b"):
        miss = [c for c in legs[k] if c.upper() not in at]
        if miss:
            raise KeyError(f"{', '.join(miss)} not in this data")
        out.append([at[c.upper()] for c in legs[k]])
    return out[0], out[1]


def spread_profile(open_: np.ndarray, close: np.ndarray, ia: list, ib: list, cond: np.ndarray, rows: np.ndarray, sp: dict, cost: float, funding=None,
                   bars_per_day: float = 24.0, min_trades: int = 50, min_clusters: int = 20, detail: bool = False) -> dict | None:
    """A spread between two legs (each one coin or an equal-weight basket), one position at a time.
    Signal, at each bar's close, from data up to that close: s = log A - beta x log B with beta the least-squares slope
    over the last hedge_bars bars (1 when hedge_bars is 0), z = (s - its mean) / its deviation over the last z_bars bars
    at that beta. "revert": when |z| >= entry (and < stop) and the condition holds, buy the cheap leg and sell the dear
    one; leave when z has come back to `exit` (default 0), at |z| >= stop, or after `limit` bars. "follow": trade WITH
    the gap (buy the leg that is ahead) and leave when |z| has faded to `exit` or after `limit` bars.
    Entered and left at the NEXT bar's open; weights 1/(1+beta) and beta/(1+beta) of the notional, quantities fixed while
    held; costs on both legs at entry and exit (2 x cost of the notional) and each leg's funding. Trades must begin and
    end inside `rows`. The t is clustered by the period of entry (the larger of a day and the limit)."""
    T = close.shape[0]; L = int(sp["limit"]); Z = int(sp["z_bars"]); H = int(sp.get("hedge_bars") or 0)
    if L + 2 >= T:
        return None
    with np.errstate(all="ignore"):
        la = pd.Series(np.log(close[:, ia]).mean(1)); lb = pd.Series(np.log(close[:, ib]).mean(1))
    if H:
        beta = (la.rolling(H, min_periods=H).cov(lb) / lb.rolling(H, min_periods=H).var()).to_numpy()
        beta = np.where((beta > 0) & np.isfinite(beta), np.clip(beta, 0.2, 5.0), np.nan)
    else:
        beta = np.ones(T)
    ma, mb = la.rolling(Z, min_periods=Z).mean().to_numpy(), lb.rolling(Z, min_periods=Z).mean().to_numpy()
    va, vb, cab = la.rolling(Z, min_periods=Z).var().to_numpy(), lb.rolling(Z, min_periods=Z).var().to_numpy(), la.rolling(Z, min_periods=Z).cov(lb).to_numpy()
    with np.errstate(all="ignore"):
        var = va - 2 * beta * cab + beta * beta * vb
        z = (la.to_numpy() - beta * lb.to_numpy() - (ma - beta * mb)) / np.sqrt(np.where(var > 0, var, np.nan))
    cf = np.cumsum(np.nan_to_num(np.asarray(funding, float)), 0) if funding is not None else None
    follow = sp.get("direction", "revert") == "follow"; ent = float(sp["entry"]); ext = float(sp.get("exit") or 0.0); stop = sp.get("stop")
    okp = lambda t: bool(np.isfinite(open_[t, ia]).all() and np.isfinite(open_[t, ib]).all() and (open_[t, ia] > 0).all() and (open_[t, ib] > 0).all())
    E_, G_, why = [], [], []; pos = 0; t = 0
    while t < T - 1:
        if not pos:
            zt = z[t]
            if (rows[t] and np.isfinite(zt) and abs(zt) >= ent and (stop is None or abs(zt) < float(stop)) and bool(cond[t]) and t + 1 + L < T and rows[t + 1 + L] and okp(t + 1)):
                pos = (1 if zt > 0 else -1) if follow else (-1 if zt > 0 else 1); e = t + 1; b = float(beta[t])
                wa, wb = pos / (1 + b), -pos * b / (1 + b); pa, pb = open_[e, ia].copy(), open_[e, ib].copy()
            t += 1; continue
        zt = z[t]; sz = pos * zt                                               # held since the open of bar e: look at this bar's close
        if not np.isfinite(zt):
            w = "gone"
        elif follow:
            w = "fade" if sz <= ext else None
        else:
            w = "stop" if stop is not None and sz <= -float(stop) else "revert" if sz >= -ext else None
        if w is None and t - e + 1 >= L:
            w = "time"
        if w is None:
            t += 1; continue
        if okp(t + 1):
            xa, xb, last = open_[t + 1, ia], open_[t + 1, ib], t
        else:                                                                 # a leg stopped trading: out at the last close that has every price
            k = t
            while k > e and not (np.isfinite(close[k, ia]).all() and np.isfinite(close[k, ib]).all()):
                k -= 1
            xa, xb, last = close[k, ia], close[k, ib], k
            if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
                xa, xb = pa, pb
        g = wa * float((xa / pa - 1).mean()) + wb * float((xb / pb - 1).mean())
        if cf is not None:
            g -= wa * float((cf[last, ia] - cf[e - 1, ia]).mean()) + wb * float((cf[last, ib] - cf[e - 1, ib]).mean())
        E_.append(e); G_.append(g); why.append(w); pos = 0; t += 1
    e = np.array(E_, int); g0 = np.array(G_, float)
    each = {"_ti": e, "_net": g0 - 2.0 * cost} if detail else {}
    if len(e) < min_trades:
        return {"n": int(len(e)), "error": f"only {len(e)} trades (needs {min_trades})", **each}
    cl = e // int(max(L, round(bars_per_day)))
    if len(np.unique(cl)) < min_clusters:
        return {"n": int(len(e)), "error": f"the trades fall in only {len(np.unique(cl))} separate periods (needs {min_clusters})", **each}

    def ct(v):
        m = float(v.mean()); s = pd.Series(v - m).groupby(cl).sum().to_numpy(); se = float(np.sqrt((s ** 2).sum())) / len(v)
        return m, (round(m / se, 2) if se > 0 else 0.0)
    net = g0 - 2.0 * cost; mn, t_ = ct(net); mg, tg = ct(g0); wy = pd.Series(why)
    return {"n": int(len(e)), "clusters": int(len(np.unique(cl))), "net": round(mn * 1e4, 1), "gross": round(mg * 1e4, 1), "cost": round(2.0 * cost * 1e4, 1), "t": t_, "t_gross": tg,
            "win": round(float((net > 0).mean()), 3), "coins": len(ia) + len(ib),
            "ended": {k: round(float((wy == k).mean()), 3) for k in ("revert", "fade", "stop", "time", "gone") if (wy == k).any()}, **each}


def rank_range_error(expr: str, grid: dict | None = None) -> str | None:
    """rank(x) and xr(...) run from -0.5 (lowest) to +0.5 (highest), not from 0 to 1. A comparison with a constant of 0.5
    or more in size is always true or always false ("rank(x) < 0.5" keeps every coin): refused, with the fix."""
    grid = grid or {}; s = expr
    for m in re.finditer(r"\b(rank|xr)\(", s):
        i = m.end(); d = 1
        while i < len(s) and d:
            d += s[i] == "("; d -= s[i] == ")"; i += 1
        after = re.match(r"\s*(<=|>=|<|>)\s*(-?\$?[A-Za-z_0-9.]+)", s[i:])
        before = re.search(r"(-?\$?[A-Za-z_0-9.]+)\s*(<=|>=|<|>)\s*$", s[:m.start()])
        for tok in ([after.group(2)] if after else []) + ([before.group(1)] if before else []):
            vals = grid.get(tok.lstrip("-")[1:], []) if tok.lstrip("-").startswith("$") else [tok]
            for v in vals:
                try:
                    c = abs(float(v))
                except (TypeError, ValueError):
                    continue
                if c >= 0.5:
                    return (f"{m.group(1)}(...) is compared with {v}, but it runs from -0.5 (the lowest coin) to +0.5 (the highest), with 0 at the median: this condition is always "
                            f"true or always false. The upper half is {m.group(1)}(x) > 0, the top fifth {m.group(1)}(x) > 0.3, the bottom fifth {m.group(1)}(x) < -0.3")
    return None


def check_prediction(p, bars, spec: dict, parse) -> str | None:
    """A prediction's shape; parse(expr, bar) raises on a bad formula."""
    if not isinstance(p, dict):
        return "a prediction must be an object"
    pid = p.get("id")
    if not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,11}", pid):
        return "each prediction needs a short \"id\" (letters and digits)"
    if p.get("kind") not in KINDS:
        return f"prediction {pid}: \"kind\" must be one of {', '.join(KINDS)}"
    if p.get("test") not in ("cross", "timing", "trade", "spread"):
        return f"prediction {pid}: \"test\" must be \"cross\", \"timing\", \"trade\" or \"spread\""
    spread = p["test"] == "spread"; trade = p["test"] == "trade" or spread          # a spread, like a trade rule, has its own exits and no "hold"
    if spread and p.get("coins") is not None:
        return f"prediction {pid}: a spread names its coins in \"legs\", not \"coins\""
    if (p.get("legs") is not None or p.get("spread") is not None) and not spread:
        return f"prediction {pid}: \"legs\" and \"spread\" belong to a \"spread\" test"
    if p.get("bar") not in bars:
        return f"prediction {pid}: \"bar\" must be one of {', '.join(bars)}"
    if p.get("expect") not in ("high", "low", "none"):
        return f"prediction {pid}: \"expect\" must be \"high\", \"low\" or \"none\""
    if p["kind"] == "falsifier" and p["expect"] != "none":
        return f"prediction {pid}: a falsifier is a placebo, \"expect\": \"none\" (state a comparison as a side prediction with \"vs\")"
    if p["kind"] == "main" and (p["expect"] == "none" or p.get("vs")):
        return f"prediction {pid}: the main prediction states an effect (\"high\" or \"low\"), without \"vs\""
    if trade and not spread and p["expect"] == "low":
        return f"prediction {pid}: a trade rule is stated in the direction it earns (\"expect\": \"high\"); for the opposite trades turn the formula's sign"
    if spread and p["expect"] == "low":
        return f"prediction {pid}: a spread is stated in the direction it earns (\"expect\": \"high\"); the opposite trades are \"direction\": \"follow\" or \"revert\""
    cn = p.get("coins")
    if cn is not None:
        if p["test"] == "cross":
            return f"prediction {pid}: \"coins\" is for timing and trade tests (a cross test ranks the whole universe)"
        maj = [str(m).upper() for m in spec["majors"]]
        if not isinstance(cn, list) or not 1 <= len(cn) <= len(maj) or len(set(map(str, cn))) != len(cn) or any(str(c).upper() not in maj for c in cn):
            return f"prediction {pid}: \"coins\" is a list of different names from {', '.join(maj)}"
    if p.get("vs") and p["expect"] == "none":
        return f"prediction {pid}: a comparison (\"vs\") needs \"expect\": \"high\" or \"low\""
    if not isinstance(p.get("text"), str) or not p["text"].strip():
        return f"prediction {pid}: say the prediction in words (\"text\")"
    h = [1] if trade else p.get("hold")                                      # a trade rule's holding period is its exit's limit
    if not isinstance(h, list) or not 1 <= len(h) <= 3 or any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in h) or len(set(h)) != len(h):
        return f"prediction {pid}: \"hold\" is a list of 1 to 3 different holding periods in bars"
    e, g = p.get("expr"), p.get("grid") or {}
    if not isinstance(e, str) or not e.strip():
        return f"prediction {pid}: no formula (\"expr\")"
    if not isinstance(g, dict):
        return f"prediction {pid}: \"grid\" must be an object"
    for k, v in g.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)) or not isinstance(v, list) or not 2 <= len(v) <= 4 or any(isinstance(x, (dict, list, bool)) or x is None for x in v):
            return f"prediction {pid}: grid parameter {k}: give 2 to 4 plain values"
    rr = rank_range_error(e, g)
    if rr:
        return f"prediction {pid}: {rr}"
    used = TU.places(e)
    if trade:
        if not isinstance(g, dict):
            return f"prediction {pid}: \"grid\" must be an object"
        from bt.util import BAR_NS
        err = check_spread(p, g, 86400e9 / BAR_NS[p["bar"]], spec) if spread else check_exit(p.get("exit"), g, 86400e9 / BAR_NS[p["bar"]], spec)
        if err:
            return f"prediction {pid}: {err}"
        used = used | {v[1:] for v in p["spread" if spread else "exit"].values() if isinstance(v, str) and v.startswith("$")}
    if used - set(g):
        return f"prediction {pid}: the formula uses parameters the grid does not define: {', '.join('$' + x for x in sorted(used - set(g)))}"
    if set(g) - used:
        return f"prediction {pid}: the grid defines parameters neither the formula nor the exit uses: {', '.join(sorted(set(g) - used))}"
    n = math.prod(len(v) for v in g.values()) * len(h)
    if n > int(spec["max_variants"]):
        return f"prediction {pid}: {n} variants (grid x holds); at most {spec['max_variants']}"
    for combo, ex in variants(p):
        try:
            parse(ex, p["bar"])
        except Exception as err:                                              # noqa: BLE001
            return f"prediction {pid}" + (f" ({TU.combo_text(combo)})" if combo else "") + f": {str(err)[:300]}"
    return None


def variants(p: dict) -> list[tuple[dict, str]]:
    g = p.get("grid") or {}
    if not g:
        return [({}, p["expr"])]
    keys = list(g)
    inx = TU.places(p["expr"])                                               # a trade rule's grid may also hold its exit's distances
    return [(dict(zip(keys, vals)), TU._sub(p["expr"], {k: v for k, v in zip(keys, vals) if k in inx})) for vals in itertools.product(*[g[k] for k in keys])]


def check_claim(ans, bars, spec: dict, parse) -> str | None:
    if not isinstance(ans, dict):
        return "the answer must be a JSON object"
    if not isinstance(ans.get("claim"), str) or not TU.idea_key(ans["claim"]):
        return "no \"claim\" name"
    if ans.get("origin") not in ORIGINS:
        return f"\"origin\" must be one of {', '.join(ORIGINS)}"
    m = ans.get("mechanism")
    if not isinstance(m, dict) or any(not isinstance(m.get(k), str) or len(m[k].strip()) < 15 for k in ("forced", "counterparty", "persists")):
        return "\"mechanism\" needs three sentences: \"forced\" (who is forced or biased into trading), \"counterparty\" (who earns on the other side), \"persists\" (why the price has not adjusted)"
    ps = ans.get("predictions")
    if not isinstance(ps, list) or not 3 <= len(ps) <= 6:
        return "give 3 to 6 predictions: one main, at least one side, at least one falsifier"
    for p in ps:
        err = check_prediction(p, bars, spec, parse)
        if err:
            return err
    ids = [p["id"] for p in ps]; kinds = [p["kind"] for p in ps]
    if len(set(ids)) != len(ids):
        return "prediction ids must differ"
    if kinds.count("main") != 1 or "side" not in kinds or "falsifier" not in kinds:
        return "a claim has exactly one main prediction, at least one side prediction and at least one falsifier"
    by = {p["id"]: p for p in ps}
    for p in ps:
        if p.get("vs") and (p["vs"] not in by or p["vs"] == p["id"] or by[p["vs"]]["test"] != p["test"] or by[p["vs"]].get("vs")):
            return f"prediction {p['id']}: \"vs\" must name another prediction of this claim with the same kind of test (and not itself a comparison)"
    return None


def judge(p: dict, res: list[dict], need: float, spec: dict, other: dict | None = None) -> dict:
    """A prediction's state from its variants' results [{t, net, ...} or {error}]: the median variant decides."""
    done = [r for r in res if r.get("t") is not None]
    out = {"variants": len(res), "tested": len(done), "unit": "%/yr" if p["test"] == "cross" else "bps/trade"}
    cv = [r["cover"] for r in res if r.get("cover") is not None]
    if cv:
        out["cover"] = round(float(np.median(cv)), 4); out["cover_coins"] = int(np.median([r.get("cover_coins", 0) for r in res if r.get("cover") is not None]))
    if len(done) < max(1, math.ceil(len(res) / 2)):
        why = next((r["error"] for r in res if r.get("error")), "too few observations")
        return {**out, "state": "untestable", "why": f"{len(res) - len(done)} of {len(res)} variants could not be measured: {why}"}
    sgn = -1.0 if p["expect"] == "low" else 1.0
    ts = np.array([r.get("t_gross", r["t"]) if p["expect"] == "none" else r["t"] for r in done], float)   # a placebo: is there an effect at all, before costs
    nets = np.array([r.get("gross", r["net"]) if p["expect"] == "none" else r["net"] for r in done], float)
    out.update(med_t=round(float(np.median(ts)), 2), med_net=round(float(np.median(nets)), 1), n=int(np.median([r.get("n") or 0 for r in done])))
    if p["expect"] == "none":
        out["state"] = "holds" if abs(out["med_t"]) < float(spec["none_t"]) else "fails"
        out["need"] = f"|median t| < {spec['none_t']}"
        return out
    st, sn, ec = signed(p, done)
    if ec is not None:
        out["edge_cost"] = ec
    out.update(med_t=round(float(np.median(st)), 2), med_net=round(float(np.median(sn)), 1), share=round(float((sn > 0).mean()), 2))
    if p.get("vs"):
        o = (other or {}).get("med_net")
        out["need"] = f"a larger effect than {p['vs']}" + (f" ({o:+.1f} {out['unit']})" if o is not None else "")
        out["state"] = "untestable" if o is None else ("holds" if out["med_net"] > o and out["med_net"] > 0 and out["med_t"] >= float(spec["weak_t"]) else "fails")
        return out
    out["need"] = f"median t >= {need:.2f}, {spec['share']:.0%} of variants positive after costs"
    thin = p["kind"] == "main" and ec is not None and 0.0 < float(spec.get("edge_cost") or 0.0) > ec
    if out["med_t"] >= need and out["share"] >= float(spec["share"]) and thin:
        out["state"] = "weak"; out["why"] = f"the effect is {ec:g} times its trading costs (a main prediction needs {float(spec['edge_cost']):g})"
    elif out["med_t"] >= need and out["share"] >= float(spec["share"]):
        out["state"] = "holds"
    elif out["med_t"] >= float(spec["weak_t"]) and out["share"] >= float(spec["weak_share"]):
        out["state"] = "weak"
    else:
        out["state"] = "fails"
    return out


def coherence(claim: dict, spec: dict) -> dict:
    """Whether the claim hangs together: main holds, no placebo shows an effect, enough side predictions hold."""
    ps = claim["predictions"].values()
    st = lambda p: (p.get("result") or {}).get("state", "untested")
    main = next(p for p in ps if p["kind"] == "main")
    sides = [p for p in ps if p["kind"] == "side"]; fals = [p for p in ps if p["kind"] == "falsifier"]
    s_ok = sum(st(p) in ("holds", "weak") for p in sides); f_bad = sum(st(p) == "fails" for p in fals)
    f_un = sum(st(p) in ("untestable", "untested") for p in fals)
    need_s = max(1, math.ceil(len(sides) * float(spec["side_share"])))
    ok = st(main) == "holds" and f_bad == 0 and f_un < len(fals) and s_ok >= need_s
    mt = (main.get("result") or {}).get("med_t") or 0.0
    why = []
    if st(main) != "holds":
        why.append(f"the main prediction {st(main)}")
    if f_bad:
        why.append(f"{f_bad} placebo{'s' if f_bad > 1 else ''} showed an effect")
    if f_un == len(fals):
        why.append("no placebo could be measured")
    if s_ok < need_s:
        why.append(f"{s_ok} of {len(sides)} side predictions hold (needs {need_s})")
    return {"ok": bool(ok), "score": round(float(mt) + 0.5 * s_ok - 1.0 * f_bad, 2), "main": st(main), "sides": [s_ok, len(sides)], "falsifiers_failed": f_bad,
            "why": "; ".join(why)}


# ------------------------------------------------------------------------------------------------ the tree
class Tree:
    def __init__(self, path: str):
        self.dir = os.path.expanduser(path); os.makedirs(self.dir, exist_ok=True)
        self.p = os.path.join(self.dir, "claims.json")
        d = json.load(open(self.p)) if os.path.exists(self.p) else {}
        self.claims: dict = d.get("claims", {}); self.asked: dict = d.get("anomalies_asked", {})
        self.notes: list = d.get("notes", [])                                 # facts members established from the data, newest last

    def _read(self, path: str):
        """An earlier tree, read only (its claims; nothing is written)."""
        self.dir = os.path.expanduser(path); self.p = os.path.join(self.dir, "claims.json")
        d = json.load(open(self.p)); self.claims = d.get("claims", {}); self.asked = {}; self.notes = []
        return self

    def save(self):
        with open(self.p + ".tmp", "w") as f:
            json.dump({"claims": self.claims, "anomalies_asked": self.asked, "notes": self.notes[-400:], "saved": time.strftime("%Y-%m-%d %H:%M")}, f, indent=1, default=float)
        os.replace(self.p + ".tmp", self.p)

    def find(self, name) -> dict | None:
        k = TU.idea_key(name)
        return next((c for c in self.claims.values() if c["key"] == k), None)

    def add(self, ans: dict, where: dict) -> dict:
        cid = f"C{len(self.claims) + 1}"
        c = {"id": cid, "name": ans["claim"].strip()[:80], "key": TU.idea_key(ans["claim"]), "origin": ans["origin"], "source": str(ans.get("source") or "")[:120] or None,
             "mechanism": {k: str(ans["mechanism"][k]).strip()[:500] for k in ("forced", "counterparty", "persists")},
             "predictions": {}, "status": "open", "impls": [], "created": where, "measured": 0,
             **({"parent": ans["_parent"]} if ans.get("_parent") else {}), **({"looks": int(ans["_looks"])} if ans.get("_looks") else {})}
        self.claims[cid] = c
        return c

    def note(self, texts, who: dict) -> int:
        """Keep a member's notes (one line each, no duplicates)."""
        have = {n["text"].lower() for n in self.notes}; k = 0
        for x in texts if isinstance(texts, list) else []:
            x = re.sub(r"\s+", " ", str(x)).strip()[:300]
            if len(x) >= 12 and x.lower() not in have:
                self.notes.append({"text": x, **who}); have.add(x.lower()); k += 1
        return k

    def children(self, cid: str) -> int:
        return sum(c.get("parent") == cid for c in self.claims.values())

    def closed_formulas(self) -> dict:
        """{(bar, test, blanked main formula): claim} of every claim that was closed by a check on later data or another exchange."""
        from .observe import norm_formula
        out = {}
        for c in self.claims.values():
            if c["status"] in ("shot", "unconfirmed", "unreplicated"):
                m = next(p for p in c["predictions"].values() if p["kind"] == "main")
                out[(m["bar"], m["test"], formula_key(m))] = c
        return out

    def explained(self, formula: str) -> bool:
        return any(formula in (p.get("expr") or "") or formula == c.get("source") for c in self.claims.values() for p in c["predictions"].values())


def formula_key(m: dict) -> str:
    """What makes a main prediction the same one: its formula with numbers blanked; for a spread also its legs and direction."""
    from .observe import norm_formula
    k = norm_formula(m["expr"])
    if m.get("test") == "spread":
        k += "|" + ",".join(sorted(m["legs"]["a"])) + "/" + ",".join(sorted(m["legs"]["b"])) + "|" + str((m.get("spread") or {}).get("direction", "revert"))
    return k


def clean_prediction(p: dict) -> dict:
    return {"id": p["id"], "kind": p["kind"], "text": p["text"].strip()[:400], "test": p["test"], "bar": p["bar"], "expr": p["expr"], "grid": p.get("grid") or {},
            "hold": [1] if p["test"] in ("trade", "spread") else list(p["hold"]), "expect": p["expect"], **({"vs": p["vs"]} if p.get("vs") else {}),
            **({"hedge": True} if p.get("hedge") and p["test"] == "timing" else {}),
            **({"coins": [str(c).upper() for c in p["coins"]]} if p.get("coins") and p["test"] != "cross" else {}),
            **({"exit": dict(p["exit"])} if p["test"] == "trade" else {}),
            **({"legs": {k: [str(c).upper() for c in p["legs"][k]] for k in ("a", "b")}, "spread": dict(p["spread"])} if p["test"] == "spread" else {})}


def tested_book(c: dict, venue: str, universe: dict, min_variants: int = 4, max_variants: int = 16, book: dict | None = None) -> dict | None:
    """A coherent claim's first implementation, written by the pipeline: the book its main prediction was TESTED as (the
    main formula, its grid and its holding periods; long the top and short the bottom of the ranking), so nothing is lost
    between the test and the strategy. Only for a cross test; a timing claim is implemented by a member. An idea answer."""
    m = next(p for p in c["predictions"].values() if p["kind"] == "main")
    if m["test"] != "cross" or m["expect"] not in ("high", "low"):
        return None
    expr = m["expr"] if m["expect"] == "high" else f"0 - ({m['expr']})"
    bk = {**DEFAULT["book"], **(book or {})}
    gated = "where(" in m["expr"]; n = int(bk["n_gated"] if gated else bk["n"])
    grid = {k: list(v) for k, v in (m.get("grid") or {}).items()}
    def free(k):                                                              # the prediction's own parameter names win: H, else HH, ...
        while k in grid:
            k += k[0]
        return k
    H = free("H"); grid[H] = list(m["hold"])
    size = lambda: math.prod(len(v) for v in grid.values())
    pf = {"type": "top_bottom", "n_long": n, "n_short": n, "gross": 1.0, "weight": "equal", "hold_bars": "$" + H, "min_names": int(bk["min_gated"] if gated else bk["min"])}
    if size() < min_variants:
        K = free("K"); grid[K] = [0, n]; pf["keep"] = "$" + K
    if size() < min_variants:
        N = free("N"); grid[N] = [n, n + 4]; pf["n_long"] = pf["n_short"] = "$" + N
    if not min_variants <= size() <= max_variants:
        return None
    return {"idea": c["name"], "hypothesis": f"{c['mechanism']['forced']} {c['mechanism']['counterparty']} {c['mechanism']['persists']}"[:1500],
            "differs_from_earlier": "the book the claim's main prediction was tested as", "move": "tested_book",
            "strategy": {"schema": "strategy/1", "name": f"{c['name'][:60]} (tested book)", "bar": m["bar"],
                         "universe": {"venue": venue, "kind": "perp", **universe}, "signal": {"type": "expression", "expr": expr}, "portfolio": pf},
            "grid": grid}


def confirmed(c: dict) -> bool:
    """The claim passed its confirmation on later data (after replication, where that was possible)."""
    return (c.get("confirmation") or {}).get("state") == "holds"


def last_impl(c: dict) -> dict | None:
    return c["impls"][-1] if c["impls"] else None


def next_move(c: dict) -> str:
    """The typed change for a coherent claim's next implementation, from its last one's diagnosis."""
    im = last_impl(c); tried = [i.get("move") for i in c["impls"]]
    if im is None:
        return "first"
    if len(c["impls"]) == 1 and im.get("move") == "tested_book" and im.get("status") != "ok":
        return "first"                                                        # the pipeline's own book could not be built: a member writes the first one
    stage = str(im.get("stage") or ""); t = im.get("t")
    pick = lambda *names: next((n for n in names if n not in tried[-3:]), names[0])
    if im.get("upside_down") and "flip" not in tried:
        return "flip"
    cs = im.get("cost_share")
    if im.get("status") == "ok" and cs is not None and cs >= 0.4 and "cut_turnover" not in tried and (t is None or t < 2.0):
        return "cut_turnover"
    if im.get("status") != "ok":
        return "first" if all(i.get("status") != "ok" for i in c["impls"]) else pick("swap_input", "change_horizon")
    if "made" in " ".join(im.get("alarms") or []) and (t or 0) >= 1:
        return pick("diversify", "change_universe")
    if "not broadly profitable" in stage:
        return pick("change_horizon", "swap_input", "change_universe")
    if "walk-forward rule" in stage or "across periods" in stage or "concentrated in one year" in stage:
        return pick("regime", "neutralize")
    if t is not None and t >= 1.0:
        return pick("add_condition", "neutralize", "combine")
    return pick("swap_input", "change_universe", "change_horizon", "neutralize")


def prediction_line(p: dict) -> str:
    r = p.get("result") or {}
    head = f"  - {p['id']} [{p['kind']}, {p['test']} on {p['bar']}, expect {p['expect']}" + (f", larger than {p['vs']}" if p.get("vs") else "") + f"] {p['text'][:220]}"
    f = f"\n      formula: {p['expr']}" + (f" grid {json.dumps(p['grid'])}" if p.get("grid") else "") + (f" exit {json.dumps(p['exit'])}" if p["test"] == "trade" else f" legs {'+'.join(p['legs']['a'])} / {'+'.join(p['legs']['b'])} spread {json.dumps(p['spread'])}" if p["test"] == "spread" else f" hold {p['hold']}") + (f" coins {', '.join(p['coins'])}" if p.get("coins") else "")
    if not r:
        return head + f + "\n      result: not measured"
    res = f"\n      result: {r.get('state', '?').upper()}"
    if r.get("med_t") is not None:
        res += (f" - median t {r['med_t']:+.2f}" + (f", median net {r['med_net']:+.1f} {r.get('unit', '')}" if r.get("med_net") is not None else "")
                + (f", {r['share']:.0%} of {r.get('tested')} variants positive" if r.get("share") is not None else (f" over {r['tested']} variants" if r.get("tested") else "")))
    if r.get("cover") is not None:                                            # what the formula selected: a check that it says what the text says
        res += f"; the formula has a value on {r['cover']:.1%} of coin-bars" + (f" in {r['cover_coins']} coins" if r.get("cover_coins") else "")
        if "where(" in p["expr"] and r["cover"] >= 0.9:
            res += " - ITS CONDITION HOLDS ALMOST ALWAYS: is that what the text means?"
        elif r["cover"] < 0.001:
            res += " - ALMOST NEVER: check the thresholds' units"
    if r.get("need"):
        res += f" (needed: {r['need']})"
    if r.get("why"):
        res += f" ({r['why'][:160]})"
    if p.get("attempts", 1) > 1:
        res += f"; measurement {p['attempts']}"
    return head + f + res


def claim_text(c: dict, full: bool = True) -> str:
    co = c.get("coherence") or {}
    st = {"open": "OPEN", "coherent": "COHERENT", "refuted": "REFUTED", "shot": "CLOSED (had its validation shot)", "abandoned": "ABANDONED",
          "unreplicated": "CLOSED (coherent on development, absent on the other exchange)", "unconfirmed": "CLOSED (coherent on development, failed its confirmation on later data)"}.get(c["status"], c["status"])
    L = [f"{c['id']} \"{c['name']}\" [{st}; origin {c['origin']}" + (f" {c['source']}" if c.get("source") else "") + (f"; coherence {co.get('score')}" if co else "")
         + (f"; {co['why']}" if co.get("why") and c["status"] == "open" else "") + (f"; derived from {c['parent']}" if c.get("parent") else "")
         + (f"; found after {c['looks']} counted quer{'y' if c['looks'] == 1 else 'ies'}" if c.get("looks") else "") + "]"]
    m = c["mechanism"]
    if full:
        L.append(f"  forced: {m['forced'][:300]}\n  other side: {m['counterparty'][:300]}\n  persists: {m['persists'][:300]}")
        L += [prediction_line(p) for p in c["predictions"].values()]
    else:
        L.append(f"  {m['forced'][:200]}")
        L.append("  predictions: " + ", ".join(f"{p['id']} {p['kind']} {(p.get('result') or {}).get('state', 'untested')}" + (f" (t {(p.get('result') or {}).get('med_t'):+.1f})" if (p.get("result") or {}).get("med_t") is not None else "") for p in c["predictions"].values()))
    rp, cf = c.get("replication"), c.get("confirmation")
    if rp:
        L.append(f"  replication on {rp.get('on', 'the other exchange')}: " + ("not possible there (" + str(rp.get("why"))[:120] + ")" if rp["state"] == "na" else
                 f"{rp['state'].upper()} - median t {rp['med_t']:+.2f}, median net {rp['med_net']:+.1f}, {rp['share']:.0%} of variants positive"))
    if cf:                                                                    # pass or fail only: the confirmation period stays unseen
        L.append("  confirmation on later data: " + {"holds": "PASSED", "fails": "FAILED", "na": "could not be measured (too few observations)"}[cf["state"]])
    for i in c["impls"][-(6 if full else 2):]:
        L.append(f"  implementation {i.get('campaign')} #{i.get('n')} [{i.get('move')}]: " + (f"tuned t {i['t']:+.2f}, " if i.get("t") is not None else "")
                 + (f"gross {i['gross']:+.1f}%/yr, costs {i['cost']:+.1f}%/yr, " if i.get("gross") is not None and i.get("cost") is not None else "")
                 + str(i.get("stage") or i.get("status"))[:200])
    if c.get("abandoned"):
        L.append(f"  abandoned: {c['abandoned'][:200]}")
    return "\n".join(L)


def tree_text(tree: Tree, focus: str | None = None, chars: int = 14000) -> str:
    """The tree for a prompt: the claim in focus in full, the rest by status, within a size limit."""
    order = {"coherent": 0, "open": 1, "shot": 2, "unconfirmed": 3, "unreplicated": 3, "refuted": 4, "abandoned": 5}
    cs = sorted(tree.claims.values(), key=lambda c: (c["id"] != focus, order.get(c["status"], 9), -((c.get("coherence") or {}).get("score") or 0)))
    head = ("THE TREE (every claim so far, across campaigns; development results only). A claim is CLOSED once an implementation had its "
            "validation shot; REFUTED and other CLOSED claims are listed so they are not proposed again.")
    notes = ("RESEARCH NOTES (facts members established from the data with free queries; newest last)\n" + "\n".join(f"- {n['text']}" for n in tree.notes[-40:]) + "\n\n") if tree.notes else ""
    if not cs:
        return notes + head + "\n(no claims yet)"
    L, used = [notes + head], len(head)
    for c in cs:
        t = claim_text(c, full=(c["id"] == focus or (c["status"] in ("coherent", "open") and used < chars * 0.6)))
        if used + len(t) > chars:
            t = f"{c['id']} \"{c['name']}\" [{c['status']}]"
        L.append(t); used += len(t)
    return "\n".join(L)


def schedule(tree: Tree, roles: list[str], spec: dict, round_no: int, anomalies: list[dict], have: dict) -> dict:
    """The round's moves, best first: {role: {"kind", "claim"?, "move"?, "origin"?, "anomaly"?}}. have: which sources of
    claims exist {"venue": bool, "literature": bool}."""
    cs = list(tree.claims.values())
    def edge(c):                                                              # what the main effect earns over its costs, capped: thin effects wait
        ec = (next(p for p in c["predictions"].values() if p["kind"] == "main").get("result") or {}).get("edge_cost")
        return min(float(ec), 6.0) / 3.0 if ec is not None else 0.0
    impl = sorted([c for c in cs if c["status"] == "coherent" and len(c["impls"]) < int(spec["max_impl"])],
                  key=lambda c: -((c["coherence"]["score"]) + edge(c) + max([i.get("t") or 0 for i in c["impls"]] + [0]) - 0.5 * len(c["impls"])))
    def near(c):
        mt = (next(p for p in c["predictions"].values() if p["kind"] == "main").get("result") or {}).get("med_t")
        return mt if mt is not None else -9.0
    rem = sorted([c for c in cs if c["status"] == "open" and c.get("measured", 0) < int(spec["max_measure"]) and near(c) >= float(spec["near_t"]) and c.get("bad_remeasure", 0) < 2], key=lambda c: -(near(c) - c.get("measured", 0)))
    n_open = sum(c["status"] in ("open", "coherent") for c in cs)
    anom = [a for a in anomalies if not tree.explained(a["formula"]) and tree.asked.get(a["formula"], 0) < int(spec["anomaly_asks"])]
    origins = [o for o in ("venue", "knowledge", "literature") if have.get(o, True)]
    foci = foci_of(spec)
    # nodes worth building on: claims that came close on development (never ones closed by later data: that would mine it)
    parents = sorted([c for c in cs if c["status"] in ("open", "refuted") and near(c) >= float(spec["weak_t"]) and tree.children(c["id"]) < 2], key=lambda c: -near(c)) if spec.get("derive", True) else []
    out, taken = {}, set()

    def take(queue):
        for c in queue:
            if c["id"] not in taken:
                taken.add(c["id"]); return c
        return None

    def new_claim(i):
        if n_open >= int(spec["max_open"]) and (impl or rem):
            return None
        return claim(i)

    def claim(i):
        if parents and (round_no + i) % 3 == 0:                               # one new claim in three grows from a node of the tree
            return {"kind": "claim", "origin": "knowledge", "parent": parents.pop(0)["id"]}
        mv = {"kind": "claim", "origin": origins[(round_no + i) % len(origins)]}
        f = foci[(round_no + 2 * i) % len(foci)] if foci else None
        return {**mv, "focus": f["name"]} if f and f.get("text") else mv
    for i, role in enumerate(roles):
        mv = None
        explores = role == "explorer" and len(roles) > 1                       # one member always widens the tree
        if role == "contrarian" and anom and round_no % 2 == 0:
            mv = {"kind": "explain", "anomaly": anom[0]}; anom = anom[1:]
        elif not explores:
            c = take(impl) if role != "contrarian" or round_no % 2 else None    # the best coherent claim first
            if c:
                mv = {"kind": "implement", "claim": c["id"], "move": next_move(c)}
            else:
                c = take(rem)
                mv = {"kind": "remeasure", "claim": c["id"]} if c else None
        if mv is None:
            mv = new_claim(i)
        if mv is None:                                                        # the frontier is full: work on it
            c = take(impl)
            if c:
                mv = {"kind": "implement", "claim": c["id"], "move": next_move(c)}
            else:
                c = take(rem)
                mv = {"kind": "remeasure", "claim": c["id"]} if c else claim(i)
        out[role] = mv
    return out
