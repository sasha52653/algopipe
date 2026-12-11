"""Account cohorts: the rule language the council writes them in, and the round in which it proposes them.

A cohort is a rule over account statistics, re-applied every day to what was known before that day (the replay is
research/hl_accounts/cohorts.py). Before a campaign on the account data, every council member proposes cohorts - who
these accounts are and why their positions should predict or anti-predict returns - from the account directory (the
statistics' distribution and the leading accounts at the end of development). The cohorts are built into two tables
(net position and flow per coin, every 4 hours) that the campaign's claims and strategies then use."""
from __future__ import annotations
import ast, concurrent.futures as cf, json, os, re, time
import numpy as np

STATS = ("pnl60", "pnl_all", "vol60", "taker", "edge", "win", "mark", "mark_edge", "liq60", "gross", "n_pos", "long_share", "conc", "upnl", "age", "idle")
MAX_COHORTS = 48
STATS_DOC = """Statistics of an account, all as known at 00:00 UTC before the day ("weighted" = exponentially, half-life 60 days):
  pnl60      weighted realised profit, USD              pnl_all    realised profit since first seen, USD
  vol60      weighted mean daily traded notional, USD   taker      share of its notional that took liquidity (0..1; makers are low)
  edge       realised profit per traded notional, bps   win        weighted share of its active days with a realised profit
  mark       weighted 24-hour mark-out, USD: what each day's trades were worth one day later (buying before a rise is > 0);
             it measures TIMING, where realised profit also contains luck, leverage and the market's direction
  mark_edge  mark-out per traded notional, bps          liq60      weighted notional of its own positions liquidated, USD
  gross      value of its open positions now, USD       n_pos      number of open positions
  long_share long value / gross (0..1)                  conc       largest position / gross (0..1)
  upnl       unrealised profit of its open positions / gross (from reconstructed entry prices; < 0 = underwater)
  age        days since first seen (the archive starts 25 May 2025)       idle       days since its last trade"""

_OK = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
       ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Name, ast.Load, ast.Constant)


def parse_rule(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or len(expr) > 400:
        raise ValueError("a condition is a short text")
    tree = ast.parse(expr.strip(), mode="eval")
    for n in ast.walk(tree):
        if not isinstance(n, _OK):
            raise ValueError(f"not allowed in a condition: {type(n).__name__} (use comparisons, and/or/not, + - * /, numbers and statistics)")
        if isinstance(n, ast.Name) and n.id not in STATS:
            raise ValueError(f"unknown statistic {n.id!r}; the statistics are: {', '.join(STATS)}")
        if isinstance(n, ast.Constant) and (isinstance(n.value, bool) or not isinstance(n.value, (int, float))):
            raise ValueError("only numbers are allowed as constants")
    return tree


def eval_rule(node, env: dict):
    if isinstance(node, ast.Expression):
        return eval_rule(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = eval_rule(node.operand, env)
        return ~np.asarray(v, bool) if isinstance(node.op, ast.Not) else -v
    if isinstance(node, ast.BoolOp):
        vs = [np.asarray(eval_rule(v, env), bool) for v in node.values]; out = vs[0]
        for v in vs[1:]:
            out = (out & v) if isinstance(node.op, ast.And) else (out | v)
        return out
    if isinstance(node, ast.BinOp):
        a, b = eval_rule(node.left, env), eval_rule(node.right, env)
        with np.errstate(invalid="ignore", divide="ignore"):
            return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b if isinstance(node.op, ast.Mult) else a / b
    if isinstance(node, ast.Compare):
        left = eval_rule(node.left, env); out = None
        for op, c in zip(node.ops, node.comparators):
            right = eval_rule(c, env)
            with np.errstate(invalid="ignore"):
                r = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}[type(op)](left, right)
            out = r if out is None else out & r; left = right
        return out
    raise ValueError("bad condition")


def check_cohort(c, taken=()) -> str | None:
    if not isinstance(c, dict):
        return "a cohort is an object"
    n = c.get("name")
    if not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,23}", n):
        return "\"name\": 3 to 24 lower-case letters, digits and underscores, starting with a letter"
    if n in taken:
        return f"the name {n!r} is taken"
    if c.get("where") is None and not c.get("top") and not c.get("bottom"):
        return f"{n}: give \"where\", \"top\" or \"bottom\""
    if c.get("top") and c.get("bottom"):
        return f"{n}: \"top\" or \"bottom\", not both"
    if c.get("where") is not None:
        try:
            parse_rule(c["where"])
        except (ValueError, SyntaxError) as e:
            return f"{n}: {str(e)[:200]}"
    for k in ("top", "bottom"):
        t = c.get(k)
        if t is not None and (not isinstance(t, dict) or t.get("by") not in STATS or not isinstance(t.get("n"), int) or isinstance(t.get("n"), bool) or not 1 <= t["n"] <= 5000):
            return f"{n}: \"{k}\" is {{\"by\": <statistic>, \"n\": 1..5000}}"
    return None


SYSTEM = """You are a member of a quantitative research council studying the Hyperliquid perpetual-futures exchange. Hyperliquid is fully
transparent: every fill of every account is public. From the whole fill history the council has reconstructed each account's
position in every perp, hour by hour, and a set of statistics per account. Your task now is to define COHORTS: groups of accounts
whose positions the council will then track per coin and test as predictors of returns.

{stats}

A cohort is a RULE over these statistics. It is re-applied every day at 00:00 UTC to what was known before that day, so its
members change over time and are never chosen with hindsight. A fixed list of addresses is not offered for that reason; to
track particular accounts, write a rule narrow enough to name them (for example the 5 accounts with the largest open
positions, or the 10 with the best mark-out among those trading over $1M a day).
  {{"name": "<3-24 chars: a-z, 0-9, _>", "where": "<condition, optional>", "top": {{"by": "<statistic>", "n": <1..5000>}}}}
"where" is a condition in the statistics with comparisons, and/or/not, + - * / and numbers, e.g. "taker > 0.8 and vol60 > 1e5 and age > 30".
"top" (or "bottom") keeps the n accounts with the highest (lowest) value of a statistic among those passing "where".
A statistic that is undefined for an account (no trades yet for mark_edge, no position for long_share) fails any comparison.

For every cohort the council gets two inputs per coin, every 4 hours:
  net   (cohort longs - cohort shorts) / (all longs + all shorts) in that coin: the cohort's net position as a share of open interest
  flow  the change of that net position over the 4 hours, from the cohort's trades
A strategy can then buy the coins a cohort is long, fade the coins it is long, follow its buying, or use two cohorts against
each other (one's net minus another's).

WHAT MAKES A GOOD COHORT. State who these accounts are and why their positions should predict returns (they are informed,
they move prices when they trade, they are forced sellers later) or anti-predict them (they chase, they are over-leveraged,
they are the liquidity that gets run over). Measure skill by mark-out rather than by realised profit where you mean timing.
A cohort needs enough weight to matter: fewer than about 5 members, or members holding a negligible share of open interest,
give an input that is zero for most coins. Use the quantiles in the ACCOUNT DIRECTORY to set thresholds that select the
group you mean. Make the cohorts DIFFERENT from each other and from the ones already tried.

Answer with one JSON object and nothing else:
{{"cohorts": [{{"name": "...", "where": "...", "top": {{"by": "...", "n": 0}}, "who": "<who these accounts are, one sentence>",
              "why": "<why their net position or flow should predict or anti-predict the coin's return, and over what horizon>"}}, ...]}}"""

ANGLES = {"explorer": "Your angle: behaviours nobody has grouped yet. Think about how an account trades (maker or taker, concentrated or spread over many coins, "
                      "always long, quick or patient, new or old, recently liquidated, sitting on a loss) and what that says about what it knows or will be forced to do.",
          "refiner": "Your angle: skill, measured properly. The council's first try ranked accounts by realised profit and it did not hold up. Define skill by "
                     "mark-out (timing), require enough activity for it to mean something, separate takers from makers and large from small, and include very "
                     "narrow cohorts (the 5, 10, 20 best) next to broad ones so the council can see how concentrated the information is.",
          "contrarian": "Your angle: who to FADE, and who is forced. Accounts that lose, chase, get liquidated, are underwater and concentrated, or have just arrived; "
                        "and the accounts that take the other side of them. Also the largest positions on the venue as particular accounts whose unwinding moves prices."}


def directory_text(d: dict) -> str:
    L = [f"ACCOUNT DIRECTORY (as of {d.get('as_of')}; {d.get('accounts_seen')} accounts seen, {d.get('active_last_60_days')} active in the last 60 days, "
         f"{d.get('with_open_positions')} with open positions). Quantiles of each statistic over the accounts active in the last 60 days:"]
    for k, q in (d.get("quantiles") or {}).items():
        L.append(f"  {k:<10} " + "  ".join(f"p{p}: {v:g}" for p, v in q.items()))
    for k, rows in (d.get("leaders") or {}).items():
        L.append(f"Leading accounts by {k}:")
        L += ["  " + "  ".join(f"{a}: {b:g}" if isinstance(b, float) else f"{a}: {b}" for a, b in r.items()) for r in rows[:8]]
    return "\n".join(L)


def propose(cfg: dict, directory: dict, n_each: int = 12, tried: str = "", taken=(), make_client=None, log=print) -> dict:
    """Every council member proposes cohorts -> {"cohorts": [...], "rejected": [...], "calls": [...]}, at most MAX_COHORTS,
    dealt round-robin so no member crowds the others out."""
    from .proposers import _json
    if make_client is None:
        from .llm import Client
        make_client = Client
    key = (cfg.get("model") or {}).get("key_file")
    members = cfg["council"]["members"]; system = SYSTEM.format(stats=STATS_DOC)

    def ask(m):
        user = "\n\n".join(x for x in (directory_text(directory), tried, ANGLES.get(m["role"], ""),
                                       f"Names already used (choose others): {', '.join(sorted(taken))}." if taken else "",
                                       f"Propose {n_each} cohorts.") if x)
        t0 = time.time()
        try:
            c = make_client(dict(m, key_file=m.get("key_file") or key)).chat(system, user)
        except Exception as e:                                                # noqa: BLE001
            c = {"text": "", "error": str(e)[:300], "cost": 0.0}
        return m, dict(c, role=m["role"], seconds=round(time.time() - t0, 1))
    with cf.ThreadPoolExecutor(len(members)) as pool:
        answers = list(pool.map(ask, members))
    per, rejected, calls = {}, [], []
    names = set(taken); rules = set()
    for m, c in answers:
        calls.append({k: c.get(k) for k in ("role", "cost", "error", "seconds", "tokens_in", "tokens_out")} | {"model": m["id"]})
        try:
            o = _json(c.get("text") or "")
        except Exception:                                                     # noqa: BLE001
            o = {}
        good = []
        for x in (o.get("cohorts") or []) if isinstance(o, dict) else []:
            if isinstance(x, dict) and isinstance(x.get("top"), dict) and not x["top"].get("n"):
                x.pop("top")                                                  # the format's placeholder left in
            err = check_cohort(x, names)
            sig = json.dumps([x.get("where"), x.get("top"), x.get("bottom")], sort_keys=True) if isinstance(x, dict) else ""
            if err is None and sig in rules:
                err = "the same rule as another cohort"
            if err:
                rejected.append({"member": m["role"], "cohort": x, "error": err}); continue
            names.add(x["name"]); rules.add(sig)
            good.append({k: x[k] for k in ("name", "where", "top", "bottom") if x.get(k) is not None} | {"who": str(x.get("who") or "")[:300], "why": str(x.get("why") or "")[:400], "member": m["role"], "model": m["id"]})
        per[m["role"]] = good
        log(f"cohorts: {m['role']} proposed {len(good)} valid" + (f" (call failed: {c['error'][:100]})" if c.get("error") else ""))
    out = []
    for i in range(max((len(v) for v in per.values()), default=0)):
        for r in per:
            if i < len(per[r]) and len(out) < MAX_COHORTS:
                out.append(per[r][i])
    return {"cohorts": out, "rejected": rejected, "calls": calls, "cost": round(float(sum(c.get("cost") or 0 for c in calls)), 4)}


def cohorts_text(cohorts: list[dict], sizes: dict | None = None) -> str:
    """The cohorts for a campaign's brief."""
    L = []
    for c in cohorts:
        rule = " ; ".join(x for x in (f"where {c['where']}" if c.get("where") else "", f"top {c['top']['n']} by {c['top']['by']}" if c.get("top") else "",
                                      f"bottom {c['bottom']['n']} by {c['bottom']['by']}" if c.get("bottom") else "") if x)
        L.append(f"- {c['name']}: {rule}" + (f" [about {sizes[c['name']]:.0f} accounts]" if sizes and c["name"] in sizes else "") + f". {c.get('who', '')} {c.get('why', '')}".rstrip())
    return "\n".join(L)
