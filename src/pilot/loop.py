"""The pilot loop. A proposer (a model, the council, or a scripted baseline) writes strategies one at a time.

  1. development: each strategy is run on the development window, a recorded trial of the campaign; its results are
     shown to the proposers
  2. validation: a strategy that passes the development gate, and is not the same idea (daily returns correlated
     >= same_idea_corr) as one already validated, is run on the validation windows; the proposers see only "passed" or
     "not passed", and an idea is validated once
  3. holdout: a strategy that passes validation is judged on the holdout (the most recent data, reserved in the vault;
     the pilot records a release for each judgement) by a frozen validation with the pass rule, robustness variants and
     the deflated Sharpe at the campaign's number of trials. Passing it is success. Its result is never shown.
  4. every model call and every proposal is logged (calls.jsonl, proposals.jsonl) and a run can be resumed

Timeframes: a config's "timeframes" block ({bar: {dev, validation, holdout, and optionally ml, gate, pass, robustness,
tradable_check}}) lets each strategy pick its bar; every stage then uses that bar's periods (tf_configs: one sub-config
per bar). Daily returns are compared, and the knowledge base is read, within a bar; trials count across the campaign.
A config without the block has one timeframe, the development data's bar.

The backtester (src/bt) is frozen for the search: a config's bt_fingerprint must equal the code's, checked when the
campaign starts and before every proposal.
"""
from __future__ import annotations
import copy, gc, json, os, re, time
import numpy as np, pandas as pd
from bt.data.store import Store
from bt import api, registry as R, strategy as ST, execution as EX
from bt.strategy import expr as E
from bt.validation import Session, validate, apply_overrides, daily, rules, governance as GV
from bt.registry import GovernanceError
from bt.util import to_ns, BAR_NS

VISIBLE = ("n", "status", "error", "strategy", "dev", "by_year", "alarms", "nearest", "stage", "member", "validation", "horizon", "vs_ref", "also", "folds", "idea", "tune", "source", "claim", "move")   # all a proposer ever sees of a row
DEV_KEYS = ("net", "sharpe", "sharpe_daily", "tstat", "maxdd", "cost", "funding", "gross", "turn_day", "gross_exposure", "worst_day", "beta_btc", "alpha", "alpha_t", "years")
SIGNALS = ("expression", "none")
PORTFOLIOS = ("top_bottom", "basket")


def load_config(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        cfg = copy.deepcopy(path_or_dict); base = os.getcwd()
    else:
        cfg = json.load(open(path_or_dict)); base = os.path.dirname(os.path.abspath(path_or_dict))
    rel = lambda x: json.load(open(x if os.path.isabs(x) else os.path.join(base, x))) if isinstance(x, str) else x
    cfg["data"] = {k: rel(v) for k, v in cfg["data"].items()}
    cfg["execution"] = rel(cfg["execution"])
    if cfg.get("reference"):                                  # {bar: strategy file}: the strategy to beat on that timeframe
        cfg["reference"] = {b: rel(v) for b, v in cfg["reference"].items()}
    for k in ("store", "runs", "out"):
        cfg[k] = os.path.abspath(os.path.expanduser(cfg[k]))
    return cfg


TF_KEYS = ("dev", "validation", "holdout", "ml", "gate", "pass", "robustness", "tradable_check", "min_lead_days", "folds")
HEAVY_BARS = ("1m",)                                   # panels too large to keep several of in memory


def tf_configs(cfg: dict) -> dict:
    """{bar: the config as one timeframe sees it}, in the config's order (the first is the default)."""
    if "timeframes" not in cfg:
        return {cfg["data"][cfg["dev"]["data"]]["bar"]: cfg}
    base = {k: v for k, v in cfg.items() if k != "timeframes" and k not in ("dev", "validation", "holdout", "ml")}
    out = {}
    for bar, t in cfg["timeframes"].items():
        bad = set(t) - set(TF_KEYS)
        if bad:
            raise ValueError(f"timeframe {bar}: unknown keys {sorted(bad)}")
        sub = {**base, **copy.deepcopy(t), "name": f"{cfg['name']} {bar}"}
        for w in [sub["dev"]] + list(sub["dev"].get("also") or []) + sub["validation"]["windows"] + sub["holdout"]["windows"]:
            if cfg["data"][w["data"]]["bar"] != bar:
                raise ValueError(f"timeframe {bar}: window {w.get('name', 'dev')} reads {w['data']}, whose bar is {cfg['data'][w['data']]['bar']}")
        out[bar] = sub
    return out


def judge_windows(cfg: dict) -> list[dict]:
    """The windows the final judgement (bt validate with the pass rule) runs on: the holdout windows, or, for a timeframe
    without a holdout, its validation windows (then validation is the final judgement: no separate validation runs)."""
    return cfg["holdout"]["windows"] or cfg["validation"]["windows"]


def final_validation(cfg: dict) -> bool:
    """A timeframe whose validation is its final judgement (no holdout windows)."""
    return not cfg["holdout"]["windows"]


def timeframe_lines(cfg: dict) -> dict:
    """{bar: one line on its periods and coins}, for the proposers' instructions."""
    out = {}
    for bar, sub in tf_configs(cfg).items():
        d = sub["dev"]; dd = cfg["data"][d["data"]]
        coins = f"{len(dd['instruments'])} coins" if dd.get("instruments") else "every listed coin that passes the universe filters"
        val = "; ".join(f"{cfg['data'][w['data']]['venue']} {w['from'][:10]} to {w['to'][:10]}" for w in sub["validation"]["windows"])
        hold = "; ".join(f"{cfg['data'][w['data']]['venue']} {w['from'][:10]} to {(w.get('to') or 'now')[:10]}" for w in sub["holdout"]["windows"])
        out[bar] = (f"development {dd['venue']} {d['from'][:10]} to {d['to'][:10]} ({coins}); validation {val}; "
                    + (f"holdout {hold}" if hold else "no holdout (validation is the final judgement)")
                    + ("; learned models available" if sub.get("ml") and len(tf_configs(cfg)) > 1 else ""))
    return out


def system_for(cfg: dict) -> str:
    """The proposers' instructions for this config (its timeframes and model menu)."""
    from . import proposers as PR
    tfs = tf_configs(cfg)
    ml = next((t.get("ml") for t in tfs.values() if t.get("ml")), None)
    text = PR.system_prompt(ml, next(iter(tfs)), timeframe_lines(cfg))
    if cfg.get("tune"):                                                       # ideas with grids: another answer format
        from . import tune as TU
        head, sep, _ = text.rpartition("Answer with one JSON object and nothing else:")
        text = (head if sep else text + "\n\n") + TU.answer_text(cfg)
    return text


def bt_fingerprint() -> str:
    """The backtester's code: a hash over every file of src/bt. A campaign pins it (config bt_fingerprint), so the search
    never runs on a backtester that changed under it; changing bt means a new version and a new pin."""
    import hashlib
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bt"); h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(root)):
        dn.sort()
        for f in sorted(fn):
            if f.endswith((".py", ".json")):
                q = os.path.join(dp, f); h.update(os.path.relpath(q, root).encode() + b"\0" + open(q, "rb").read() + b"\0")
    return h.hexdigest()[:16]


def check_bt(cfg: dict) -> str:
    fp = bt_fingerprint()
    if cfg.get("bt_fingerprint") and cfg["bt_fingerprint"] != fp:
        raise GovernanceError(f"the backtester's code ({fp}) differs from the version this config pins ({cfg['bt_fingerprint']}): "
                              "bt is frozen during a search; a change to bt needs a new version and a new pin")
    return fp


IC_HORIZONS = (1, 3, 6, 12, 18, 36, 72)


CTX_RE = re.compile(r"\b(oi_chg|oi_turn|spread|spread_chg|prem)\b|portable64_ctx")
ALSO_MIN_INVESTED = 0.5        # the check on other data counts only when the book holds positions there on at least half the bars


NOT_LIVE = {"unlocks": ("unlock_days", "unlock_since", "unlock_size"), "positioning": ("ls_ratio", "ls_chg", "taker_ls"),
            "hl_flow": ("liq", "open_flow", "close_flow")}                  # research tables paper trading has no live feed for


def tables_used(s: dict) -> set:
    """The research-only tables a strategy's formulas read (by their features' names)."""
    txt = json.dumps(s)
    return {t for t, fs in NOT_LIVE.items() if any(re.search(rf"\b{f}\(", txt) for f in fs)}


def uses_ctx(s: dict) -> bool:
    """Whether a strategy reads Hyperliquid asset-context inputs (open interest, premium, impact spread)."""
    return bool(CTX_RE.search(json.dumps({k: s.get(k) for k in ("signal", "portfolio", "risk")})))


def exits_inside(rows: np.ndarray, h: int) -> np.ndarray:
    """The bars of a window whose trade, held h bars, also ENDS inside the window: a measurement of [from, to) reads no
    price or funding from to on, even when the panel goes further."""
    out = np.zeros(len(rows), bool)
    if 0 < h < len(rows):
        out[:-h] = rows[:-h] & rows[h:]
    return out


def ic_profile(x: np.ndarray, close: np.ndarray, uni: np.ndarray, rows: np.ndarray, horizons=IC_HORIZONS, cost: float = 0.0,
               bars_per_year: float = 2190.0, q: float = 0.2, funding: np.ndarray | None = None, detail: bool = False) -> dict:
    """What the score earns per unit of time at each holding horizon h, after costs: a book long the top and short the
    bottom fifth of the universe by score (gross 1), each sub-book held h bars and staggered. For each h:
    [rank IC with the h-bar return, t of the spread BEFORE trading costs (non-overlapping bars), gross %/yr, cost %/yr,
     net %/yr, churn, t of the long-top book AFTER costs, t of the long-bottom book AFTER costs]
    The two net t's are of the book's return per h bars less what replacing its names costs at that bar (both books pay
    the same costs, so one is not the other with its sign turned). A coin that stops trading during a hold leaves the
    book at its last price, as the strategy engine closes it: its trade is not dropped.
    where gross = mean (top - bottom) h-bar simple return / 2 / h per bar, churn = share of the top and bottom names
    replaced after h bars, cost = 2 x churn / h x cost per side per bar. A persistent signal ranks longer-horizon returns
    better (they are bigger), so the IC rises with h; net per year is what to compare across horizons. rows: bars that
    count; cost: fee + slippage per side, as a fraction of traded notional. funding: the funding rate settled in each bar
    (positive: longs pay), same shape as close; with it every return is net of the funding a long pays over the hold, so a
    book long high-funding coins is charged what it pays (and the short side credited). detail: out[("each", h)] also
    holds each non-overlapping period's first bar and the net return of the long-top and of the long-bottom book."""
    import warnings
    X = np.where(uni & np.isfinite(x), x, np.nan)
    rk = pd.DataFrame(X).rank(axis=1, pct=True).to_numpy()
    top, bot = rk > 1 - q, rk <= q                                              # the same number of names on both sides (12 and 12 of 60)
    n_ok = np.isfinite(rk).sum(1)
    px = np.where(close > 0, close, np.nan)                                   # simple returns: what a book earns (a log return
    lc = px                                                                   # understates a short's loss on a rise: -sigma^2/2 drag)
    last = pd.DataFrame(px).ffill().to_numpy()                                # the exit price: the last one seen, if the coin has gone
    cf = np.cumsum(np.nan_to_num(np.asarray(funding, float)), 0) if funding is not None else None
    tstat = lambda v: float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))) if len(v) > 2 and v.std(ddof=1) > 0 else None
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for h in horizons:
            if h >= len(lc) - 1:
                continue
            f = np.full_like(lc, np.nan); f[:-h] = last[h:] / lc[:-h] - 1
            if cf is not None:
                f[:-h] -= cf[h:] - cf[:-h]                                     # funding settled in (t, t + h], paid by a long
            ok = np.isfinite(rk) & np.isfinite(f)
            spread = np.nanmean(np.where(top & ok, f, np.nan), 1) - np.nanmean(np.where(bot & ok, f, np.nan), 1)
            a = pd.DataFrame(np.where(ok, rk, np.nan)).rank(axis=1).to_numpy(); b = pd.DataFrame(np.where(ok, f, np.nan)).rank(axis=1).to_numpy()
            am = a - np.nanmean(a, 1, keepdims=True); bm = b - np.nanmean(b, 1, keepdims=True)
            ic = np.nansum(am * bm, 1) / np.sqrt(np.nansum(am ** 2, 1) * np.nansum(bm ** 2, 1))
            good = exits_inside(rows, h) & (n_ok >= 10) & np.isfinite(spread)
            idx = np.flatnonzero(good)
            if len(idx) < 20:
                continue
            nxt = np.minimum(np.arange(len(lc)) + h, len(lc) - 1)               # names replaced after h bars
            keep = lambda m: np.sum(m & m[nxt], 1) / np.maximum(m.sum(1), 1)
            cr = 1 - (keep(top) + keep(bot)) / 2; ci = idx[idx + h < len(lc)]
            churn = float(np.nanmean(cr[ci])) if len(ci) else 1.0
            si = idx[::h]; sub = spread[si]; paid = 2 * cr[si] * cost            # what replacing the names costs at each of those bars
            t = tstat(sub); tn = tstat(sub / 2 - paid); tl = tstat(-sub / 2 - paid)
            if detail:                                                         # each non-overlapping period: its first bar and what each book earned after costs
                out[("each", h)] = (si, sub / 2 - paid, -sub / 2 - paid)
            gross = float(np.nanmean(spread[idx])) / 2 / h * bars_per_year
            cst = 2 * churn / h * cost * bars_per_year
            rd = lambda v: round(v, 2) if v is not None else None
            out[h] = [round(float(np.nanmean(ic[idx])), 4), rd(t), round(100 * gross, 1), round(100 * cst, 1), round(100 * (gross - cst), 1),
                      round(churn, 2), rd(tn), rd(tl)]
    return out


def dev_window(cfg: dict, model: bool = False) -> dict:
    """The development window as run: model strategies start where their walk-forward predictions start."""
    d = cfg["dev"]
    return {"from": cfg["ml"]["refit"]["from"] if model and cfg.get("ml") else d["from"], "to": d["to"]}


def ml_refit(cfg: dict) -> dict | None:
    ml = cfg.get("ml")
    if not ml:
        return None
    return {"every": ml["refit"]["every"], "from": ml["refit"]["from"], "purge": "auto", "seeds": list(ml.get("seeds", [0, 1]))}


def scheme_ml(cfg: dict) -> dict | None:
    """The frozen scheme for model strategies: the same windows and rule, with the development window starting where
    the walk-forward predictions start, and the refit block (training data is the development data only, so the
    model that trades the confirmation windows is the one fitted through the end of development)."""
    r = ml_refit(cfg)
    if r is None:
        return None
    sc = scheme(cfg); sc["split"]["dev"] = dict(sc["split"]["dev"], **{"from": r["from"]}); sc["refit"] = r
    sc["name"] += " (model strategies)"
    return sc


def scheme(cfg: dict) -> dict:
    """The one frozen scheme a strategy that passed validation is judged with on the holdout. The development window is
    the search window (one candidate: the strategy as written), so the recorded development run does not make it
    'unfrozen'; the holdout windows are the pass windows (group "confirm" in the pass rule)."""
    d = cfg["dev"]; jw = judge_windows(cfg)
    return {"schema": "validation/1", "name": f"{cfg['name']}: develop on {d['data']}, judge on {'the holdout ' if not final_validation(cfg) else ''}{', '.join(w['name'] for w in jw)}",
            "split": {"type": "dev_confirm", "dev": {"data": d["data"], "from": d["from"], "to": d["to"]}, "confirm": [dict(w) for w in jw]},
            "search": {"on": "dev", "list": [{}], "select": {"maximize": "sharpe"}},
            "robustness": cfg.get("robustness", []), "pass": cfg["pass"], **({"deflate": cfg["deflate"]} if cfg.get("deflate") else {})}


def holdout_start(cfg: dict) -> str:
    return min(cfg["holdout"]["windows"], key=lambda w: to_ns(w["from"]))["from"]


def check_holdout(cfg: dict) -> list[dict]:
    """The vault holds an open-ended reservation covering the holdout on every venue the holdout reads, and neither the
    development and validation windows nor their data reach the holdout start (holdouts differ by timeframe: a 1-minute
    config's holdout can be shorter and later than a 4-hour one's, inside the same reservation)."""
    if final_validation(cfg):
        return []                                                     # no holdout: validation is the final judgement
    t = to_ns(holdout_start(cfg)); v = GV.Vault(cfg["runs"]).list(); found = []
    bar = cfg["data"][cfg["dev"]["data"]]["bar"]
    venues = sorted({x for w in cfg["holdout"]["windows"] for x in api.venues(cfg["data"][w["data"]])})
    for venue in venues:
        r = next((r for r in v["reserved"] if r["venue"] == venue and r["t0"] <= t and r["t1"] is None
                  and (not r.get("bars") or bar in r["bars"])), None)
        if r is None:
            raise GovernanceError(f"no open-ended holdout reserved for {venue} from {holdout_start(cfg)} or earlier in {cfg['runs']}: "
                                  f"bt vault reserve --venue {venue} --from '{holdout_start(cfg)}' --bars {bar} --runs {cfg['runs']}")
        found.append(r)
    searched = [dict(cfg["dev"], name="dev")] + list(cfg["validation"]["windows"])
    for w in searched:
        if not w.get("to") or to_ns(w["to"]) > t:
            raise ValueError(f"window {w['name']} must end by the holdout start {holdout_start(cfg)}")
        dd = cfg["data"][w["data"]]
        if not dd.get("to") or to_ns(dd["to"]) > t:
            raise ValueError(f"data spec {w['data']} (window {w['name']}) must end by the holdout start {holdout_start(cfg)}")
    return found


def check_periods(cfg: dict) -> None:
    """No development window, which the models see in full, may overlap a validation or holdout window on the same
    venue, of its own timeframe or of any other: in a campaign over several timeframes every member sees every
    timeframe's development results (history, knowledge base), so a period one timeframe develops on cannot judge
    another."""
    tfs = tf_configs(cfg); end = lambda w: to_ns(w["to"]) if w.get("to") else float("inf")
    for a, sa in tfs.items():
      for d in [sa["dev"]] + list(sa["dev"].get("also") or []):          # the also-windows are development data too
        va = set(api.venues(cfg["data"][d["data"]]))
        for b, sb in tfs.items():
            for kind in ("validation", "holdout"):
                for w in sb[kind]["windows"]:
                    if va & set(api.venues(cfg["data"][w["data"]])) and to_ns(d["from"]) < end(w) and to_ns(w["from"]) < end(d):
                        raise ValueError(f"the {a} development window ({d['from']} .. {d['to']}) overlaps the {b} {kind} window {w['name']} "
                                         f"({w['from']} .. {w.get('to')}): the models would see results on a period that judges strategies")
    from bt.strategy.expr import MAX_DAYS
    for b, sb in tfs.items():                                    # a judging window needs the longest lookback of data before it
        need = float(sb.get("min_lead_days", cfg.get("min_lead_days", MAX_DAYS)))   # (a timeframe can ask less: 1-minute panels are large)
        for kind in ("validation", "holdout"):
            for w in sb[kind]["windows"]:
                lead = (to_ns(w["from"]) - to_ns(cfg["data"][w["data"]]["from"])) / (86400 * 10**9)
                if lead < need:
                    raise ValueError(f"the {b} {kind} window {w['name']} starts {lead:.0f} days after its data ({w['data']} from "
                                     f"{cfg['data'][w['data']]['from']}): a strategy with a {MAX_DAYS}-day lookback would not trade at its start; "
                                     f"start the data at least {need:.0f} days earlier")


def judged_families(cfg: dict, runs: str) -> dict:
    """{bar: every family the registry records a result for on that timeframe's validation or holdout windows}, in any
    campaign that used this registry (validations, holdout judgements, audits; also this campaign's, so a resumed run
    whose last round was lost before it was saved still knows what it validated). An idea is validated once: a family
    judged in an earlier campaign is not validated again."""
    lines = [x for x in R.Registry(runs).lines() if x.get("status") == "ok" and x.get("windows")]
    out = {}
    for bar, sub in tf_configs(cfg).items():
        J = [{"venue": v, "t0": to_ns(w["from"]), "t1": to_ns(w["to"]) if w.get("to") else None}
             for w in sub["validation"]["windows"] + sub["holdout"]["windows"] for v in api.venues(cfg["data"][w["data"]])]
        fams = set()
        for x in lines:
            if any(w["venue"] == j["venue"] and GV._overlap(w["t0"], (w["t1"] - 1) if w.get("t1") else None, j["t0"], j["t1"])
                   for w in x["windows"] for j in J):
                fams |= R.line_families(x)
        out[bar] = fams - {None}
    return out


def by_year(bars: pd.DataFrame, bar: str) -> dict:
    """Net return per calendar year, % per year (annualized within the year), from measured ledger rows."""
    ann = 86400 * 10**9 // BAR_NS[bar] * 365
    yr = pd.to_datetime(bars["time"].to_numpy() - 1, utc=True).year
    g = bars["net"].groupby(yr)
    return {str(y): round(float(s.sum() / (len(s) / ann) * 100), 1) for y, s in g if len(s) >= ann / 365 * 7}   # a week at least


def fold_check(bars: pd.DataFrame, bar: str, spec: dict) -> dict:
    """The walk-forward rule on development: the calendar years with at least min_days of trading are the folds; the
    strategy must earn a positive net return in at least min_share of them (rounded up), on at least min_folds folds.
    A strategy has no fitted parameters to refit (a model strategy's predictions are already walk-forward), so its
    walk-forward test is this consistency across folds. With max_year_share set, no single year may earn more than that
    share of the development profit (all bars, partial years included): an edge earned mostly in one regime is not
    consistent. With period "half" the folds are half-years (2025H1, 2025H2, ...) instead of calendar years: for a short
    history, where one calendar year would be most of the data; with "quarter", quarters, for a history of about a year.
    {positive, of, need, top_year, top_share, ok, years}."""
    per_day = 86400 * 10**9 // BAR_NS[bar]
    dt = pd.to_datetime(bars["time"].to_numpy() - 1, utc=True)
    yr = (np.array([f"{y}H{1 if m <= 6 else 2}" for y, m in zip(dt.year, dt.month)], dtype=object) if spec.get("period") == "half"
          else np.array([f"{y}Q{(m - 1) // 3 + 1}" for y, m in zip(dt.year, dt.month)], dtype=object) if spec.get("period") == "quarter"
          else dt.year)
    g = bars["net"].groupby(yr)
    ys = {str(y): float(x.sum()) for y, x in g if len(x) >= float(spec.get("min_days", 90)) * per_day}
    n = len(ys); pos = sum(v > 0 for v in ys.values()); need = int(np.ceil(float(spec.get("min_share", 0.67)) * n))
    allv = {str(y): float(x.sum()) for y, x in g}; tot = sum(allv.values())
    top = max(allv, key=allv.get) if allv else None
    share = (allv[top] / tot) if (top is not None and tot > 0) else None
    cap = spec.get("max_year_share")
    conc_ok = cap is None or (share is not None and share <= float(cap))
    return {"positive": pos, "of": n, "need": need, "top_year": top, "top_share": None if share is None else round(share, 3),
            "ok": bool(n >= int(spec.get("min_folds", 3)) and pos >= need and conc_ok),
            "years": {y: round(v * 100, 1) for y, v in ys.items()}}


def _true(v) -> bool:
    """A rule's verdict: true only for a boolean true (NaN, which bool() calls true, or a number is not a pass)."""
    return isinstance(v, (bool, np.bool_)) and bool(v)


def gate_ok(tree, m: dict) -> bool:
    try:
        return _true(rules.evaluate(tree, {"windows": {}, "groups": {}}, m))
    except rules.RuleError:
        return False


def summarize(res: dict) -> dict:
    """The parts of a validation result the report uses (kept out of every prompt)."""
    pick = lambda m: {k: m.get(k) for k in ("net", "sharpe", "sharpe_daily", "tstat", "maxdd", "cost", "funding", "turn_day", "beta_btc", "top_instrument_share", "top_month_share", "top_tenth_share")}
    return {"run_id": res.get("run_id"), "verdict": res.get("verdict"), "reasons": res.get("reasons"), "pass_value": (res.get("pass") or {}).get("value"),
            "windows": {w["name"]: pick(w["metrics"]) for w in res.get("windows", [])},
            "robustness": {k: [{"window": r["window"], **pick(r["metrics"])} for r in v] for k, v in (res.get("robustness") or {}).items() if "bootstrap" not in k},
            "dsr": res.get("deflated_sharpe"), "trials": res.get("trials"), "dev_code": res.get("dev"), "alarms": res.get("alarms")}


def visible(row: dict) -> dict:
    return {k: row[k] for k in VISIBLE if k in row}


class Pilot:
    def __init__(self, cfg: dict, proposer, log=print):
        self.cfg, self.proposer, self.log = cfg, proposer, log
        self.bt = check_bt(cfg)                               # the backtester this campaign runs on (pinned by the config)
        os.environ["BT_GOVERNANCE"] = cfg["runs"]             # registry, frozen specs and vault: the config's folder, nothing else
        self.store = Store(cfg["store"]); self.runs = cfg["runs"]; self.out = cfg["out"]
        os.makedirs(self.out, exist_ok=True)
        self.ex = EX.load(cfg["execution"]); self.datas = cfg["data"]
        self.T = {}
        for bar, sub in tf_configs(cfg).items():                              # each timeframe's periods, scheme and gates
            self.T[bar] = {"cfg": sub, "dk": sub["dev"]["data"], "scheme": scheme(sub), "scheme_ml": scheme_ml(sub), "ml": sub.get("ml"),
                           "refit": ml_refit(sub), "gate": rules.parse(sub["gate"]), "vgate": rules.parse(sub["validation"]["gate"]),
                           "signals": SIGNALS + (("model",) if sub.get("ml") else ()), "prior": (pd.DataFrame(), pd.DataFrame())}
            rules.parse(sub["pass"])
        self.bars = list(self.T)
        self.ml = next((t["ml"] for t in self.T.values() if t["ml"]), None)   # the model menu (the timeframe that has one)
        self.jobs = None
        if self.ml and self.ml.get("compute"):                                # training jobs on the VPS and RunPod
            from .jobs import Runner
            self.jobs = Runner.from_config(self.store, self.datas, self.ml["compute"], lambda m: self.log(m))
        self.use(self.bars[0])
        self.n_max = int(cfg["budget"]["proposals"]); self.usd_max = float(cfg["budget"]["usd"])
        self.campaign = cfg["campaign"]
        self.sess = Session(self.store, self.datas, lambda m: self.log("  " + m))
        self.p_rows = os.path.join(self.out, "proposals.jsonl"); self.p_calls = os.path.join(self.out, "calls.jsonl")
        self.rows = [json.loads(x) for x in open(self.p_rows)] if os.path.exists(self.p_rows) else []
        self.spent = sum(json.loads(x).get("cost") or 0.0 for x in open(self.p_calls)) if os.path.exists(self.p_calls) else 0.0
        self.validated = {r["family"] for r in self.rows if r.get("validation")}       # families and proposals already validated
        self.validated_n = {r["n"] for r in self.rows if r.get("validation")}
        self.configs = {r["config"]: r["n"] for r in self.rows if r.get("config")}
        self.idea_corr = float(cfg.get("same_idea_corr", 0.7))           # development daily returns this correlated = the same idea
        self.p_daily = os.path.join(self.out, "dev_daily.parquet")
        self.daily = pd.read_parquet(self.p_daily) if os.path.exists(self.p_daily) else pd.DataFrame()
        self.daily = self.daily[[c for c in self.daily.columns if int(c) <= len(self.rows)]]   # a round stopped before its rows were saved
        self.bar_of = {r["n"]: (r.get("strategy") or {}).get("bar") for r in self.rows if r.get("status") == "ok"}
        self.refs = {}                                               # {bar: the reference strategy's development results}
        self.judged_fams = judged_families(self.cfg, self.runs)     # {bar: families with results on its validation or holdout windows}
        self.kb = self.view = None

    def use(self, bar: str):
        """Work on one timeframe: its periods (self.tcfg), development data, scheme, gates and the knowledge base's
        strategies on its development window."""
        t = self.T[bar]; self.bar, self.tcfg = bar, t["cfg"]
        self.dk, self.scheme, self.scheme_ml, self.refit = t["dk"], t["scheme"], t["scheme_ml"], t["refit"]
        self.gate, self.vgate, self.signals = t["gate"], t["vgate"], t["signals"]
        self.prior_daily, self.prior_meta = t["prior"]

    def related(self, d: pd.Series) -> dict:
        """Earlier strategies by correlation of development daily returns with d (at least 30 common days): this
        campaign's proposals as int numbers, earlier campaigns' strategies (from the knowledge base) as 'c:<config>'."""
        if d.std() == 0:
            return {}
        out = {}
        with np.errstate(invalid="ignore", divide="ignore"):              # a flat earlier strategy has no correlation
            mine = self.daily[[c for c in self.daily.columns if self.bar_of.get(int(c), self.bar) == self.bar]] if len(self.daily.columns) else self.daily
            for key, D in ((int, mine), (lambda c: "c:" + c, self.prior_daily)):
                for k in D.columns:
                    v = d.corr(D[k], min_periods=30)
                    if np.isfinite(v):
                        out[key(k)] = round(float(v), 3)
        return out

    def label(self, k) -> str:
        return f"#{k}" if isinstance(k, int) else str(self.prior_meta.loc[k[2:], "label"])

    def judged(self, k) -> bool:
        """k (a proposal number, or 'c:<config>' from earlier campaigns) was validated, or its family was."""
        if k in self.validated_n if isinstance(k, int) else bool(self.prior_meta.loc[k[2:], "judged"]):
            return True
        f = self.family_of(k)
        return bool(f) and (f in self.validated or f in self.judged_fams.get(self.bar, set()))

    def family_of(self, k):
        return self.rows[k - 1].get("family") if isinstance(k, int) else self.prior_meta.loc[k[2:], "family"]

    def knowledge(self):
        """Sync the knowledge base, give the proposer the digest of earlier campaigns (only the visible windows), and load
        their strategies' development returns for the same-idea rule."""
        from kb import KB, View, windows_for
        k = self.cfg["kb"]; self.kb = KB(k["path"])
        r = self.kb.sync(k.get("sources", []), k.get("pilots", []))
        views, cur = {}, self.bar
        for bar in self.bars:
            self.use(bar)
            vis, judge = windows_for(self.tcfg, [self.T[b]["cfg"] for b in self.bars])
            view = views[bar] = View(self.kb, vis, judge, sources=k.get("read_sources", ["research"]), exclude_campaigns=[self.campaign], bar=bar)
            dw = dev_window(self.tcfg)
            dev = [{"venue": v, "from": dw["from"], "to": dw["to"]} for v in api.venues(self.datas[self.dk])]
            more = []
            if self.refit is not None:                                        # model strategies' development starts at the first refit
                pm = dev_window(self.tcfg, model=True)
                more.append([{"venue": v, "from": pm["from"], "to": pm["to"]} for v in api.venues(self.datas[self.dk])])
            for pw in self.tcfg["dev"].get("prior_windows") or []:              # earlier campaigns' development windows inside this one:
                more.append([{"venue": v, "from": pw["from"], "to": pw["to"]} for v in api.venues(self.datas[self.dk])])   # their returns still tell the same idea
            self.T[bar]["prior"] = view.prior(dev, *more)
            self.log(f"knowledge base {bar}: {len(self.T[bar]['prior'][1])} earlier strategies on the development window")
        total = int(k.get("digest_chars", 12000)); n = {b: len(self.T[b]["prior"][1]) for b in self.bars}
        digests = []
        for bar in self.bars:                                                 # the digest's space, by how much each timeframe has
            share = total if len(self.bars) == 1 else max(400, int(total * n[bar] / max(1, sum(n.values()))))
            dg = views[bar].digest(share, self.idea_corr)
            digests.append(dg if len(self.bars) == 1 else f"--- {bar} strategies ---\n{dg}")
        self.view, self.views = views[self.bars[0]], views
        self.use(cur)
        if hasattr(self.proposer, "knowledge"):
            self.proposer.knowledge = "\n\n".join(digests)
        self.log(f"knowledge base: {json.dumps(r)}")

    # ---- one proposal
    def check(self, s, dry: bool = False):
        """None when the strategy is usable (and then its recorded development run is in self.last), else the reason,
        which the proposer gets back for one repair. dry: every check but no run and no comparison with earlier
        strategies (a grid variant, pilot.tune); self.last is then (strategy, None)."""
        self.last = None
        if not isinstance(s, dict):
            return "the strategy must be a JSON object"
        try:
            s = ST.load(copy.deepcopy(s))
        except Exception as e:                                                # noqa: BLE001
            return f"the strategy file is invalid: {str(e)[:600]}"
        if s["bar"] not in self.T:
            return f"bar must be {' or '.join(self.bars)}"
        self.use(s["bar"])
        if not dry:
            self.keep_panels(set())
        if s["signal"]["type"] == "model" and not self.T[s["bar"]]["ml"] and any(t["ml"] for t in self.T.values()):
            return f"model signals are available on {' and '.join(b for b, t in self.T.items() if t['ml'])} bars only"
        if s["signal"]["type"] not in self.signals:
            return f"signal type must be one of {', '.join(self.signals)}"
        if s["portfolio"]["type"] == "pair":                                # two exchanges: the data must carry a tradable partner
            j = s["portfolio"].get("join", "bn")
            if not any(e.get("as") == j and e.get("trade") for e in self.datas[self.dk].get("extra") or []):
                return f"a pair needs a tradable joined exchange {j!r}; on {s['bar']} the data has none (pairs are available on: " + \
                    (", ".join(b for b, t in tf_configs(self.cfg).items() if any(e.get("trade") for e in self.datas[t["dev"]["data"]].get("extra") or [])) or "no timeframe") + ")"
            if s["signal"]["type"] != "expression" and s["portfolio"].get("by_sign"):
                return "pair with by_sign needs an expression signal (its sign sets each coin's direction)"
        elif s["portfolio"]["type"] not in PORTFOLIOS:
            return f"portfolio type must be one of {', '.join(PORTFOLIOS)}, or pair"
        if self.cfg.get("judge_on_strategy_venue"):
            vs = sorted({self.datas[w["data"]]["venue"] for w in judge_windows(self.tcfg)})
            if s["universe"].get("venue") not in vs:
                return f"universe venue must be the exchange the strategy trades, judged there: {' or '.join(vs)} on {s['bar']}"
        if set(s["universe"]) & {"include", "exclude", "sample"}:
            return "lists of instruments (include, exclude) and samples are not available: the strategy has to carry over to another exchange"
        lim = self.cfg.get("universe_limits")
        if lim:                                                               # books that fit the exchange the strategy will trade
            tn, pf = s["universe"].get("top_n_by_adv"), s["portfolio"]
            if not isinstance(tn, (int, float)) or tn > lim["max_top_n_by_adv"]:
                return (f"the universe needs top_n_by_adv of at most {lim['max_top_n_by_adv']} (about the coins the trading exchange lists): "
                        "the strategy is developed on the longer history but must trade where fewer coins are liquid")
            if pf.get("type") == "top_bottom" and isinstance(pf.get("min_names"), (int, float)) and pf["min_names"] > lim["max_min_names"]:
                return f"min_names must be at most {lim['max_min_names']} so the book can form on the trading exchange"
        if s["signal"]["type"] == "model":
            err = self.ml_check(s)
            if err:
                return err
            s = self.ml_fill(s)
        cid = R.config_id(s, self.ex)
        if not dry and cid in self.configs:
            return f"this is identical to strategy #{self.configs[cid]}; propose a different one"
        if not dry and cid == self.reference_cid(s["bar"]):
            return "this is identical to the reference strategy (only the name differs); change at least one setting"
        err = self.tradable(s)
        if err:
            return err
        if dry:
            self.last = (s, None)
            return None
        model = s["signal"]["type"] == "model"
        kw = dict(runs=self.runs, panel=self.sess.panel(self.dk), campaign=self.campaign)
        try:
            if model:
                try:
                    sig = self.ml_signal(s)
                except GovernanceError:
                    raise
                except Exception as e:                                        # noqa: BLE001
                    return f"the model could not be trained: {type(e).__name__}: {str(e)[:600]}"
                kw.update(signal=sig, signal_inputs={"refit": self.refit, "train": {self.dk: self.datas[self.dk]}})
            w = dev_window(self.tcfg, model)
            out = api.run(s, self.datas[self.dk], self.ex, self.store, w["from"], w["to"], **kw)   # a recorded run: one trial (one config)
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            return f"the backtest failed: {type(e).__name__}: {str(e)[:600]}"
        self.last = (s, out)
        return None

    def check_idea(self, template, grid):
        """An idea (pilot.tune): a strategy template with "$NAME" parameters and their grid. Every combination is checked
        and run on development (unrecorded), the grid's breadth is measured and the parameters are tuned walk-forward;
        the combination picked at the end of development gets the recorded development run (self.last, as check).
        self.last_tune = (summary, tuned daily returns), or None for a strategy without a grid (a learned model).
        Returns None or the reason the idea is unusable."""
        from . import tune as TU
        self.last = None; self.last_tune = None
        if not isinstance(template, dict):
            return "the strategy must be a JSON object"
        model = (template.get("signal") or {}).get("type") == "model"
        if model:
            if grid or TU.places(template):
                return "a learned model takes no grid and no \"$NAME\" parameters (it is retrained walk-forward): give the strategy with plain numbers"
            return self.check(template)
        spec = TU.spec_of(self.cfg)
        err = TU.check_grid(template, grid, spec)
        if err:
            return err
        variants = TU.expand(template, grid); per, cols, bar, w = [], {}, None, None
        for i, (combo, s0) in enumerate(variants):
            err = self.check(s0, dry=True)
            if err:
                return f"grid combination {TU.combo_text(combo)}: {err}"
            s = self.last[0]
            if bar is None:
                bar, w = s["bar"], dev_window(self.tcfg, False)
            try:
                o = api.backtest(s, self.datas[self.dk], self.ex, self.store, w["from"], w["to"], panel=self.sess.panel(self.dk))
            except GovernanceError:
                raise
            except Exception as e:                                            # noqa: BLE001
                return f"grid combination {TU.combo_text(combo)}: the backtest failed: {type(e).__name__}: {str(e)[:400]}"
            m = o["metrics"]; cols[str(i)] = daily(o["ledger"].bars)
            per.append({"combo": combo, "net": float(m["net"]), "sharpe": float(m["sharpe"]), "tstat": round(float(m.get("tstat") or 0.0), 2)})
        self.last = None
        fee, slip = EX.cost_rates(self.ex, list(self.sess.panel(self.dk).main_view().instruments))
        side = float(np.median(fee + slip)) if len(fee) else 0.0
        gross = float((variants[0][1].get("portfolio") or {}).get("gross", 1.0)) if not isinstance((variants[0][1].get("portfolio") or {}).get("gross", 1.0), str) else 1.0
        wf = TU.walk_forward(pd.DataFrame(cols), spec, switch_cost=2.0 * gross * side)   # a switch: the old book out, the new one in
        if wf.get("error"):
            return wf["error"]
        combo, final = variants[wf["final"]]
        err = self.check(final)                                              # the pick's recorded development run: one trial
        if err:
            return f"the combination picked at the end of development ({TU.combo_text(combo)}): {err}"
        self.last_tune = (TU.summary(per, wf, spec, grid), wf["series"])
        return None

    def tradable(self, s: dict) -> str | None:
        """Whether the universe holds enough coins for the book (n_long + n_short, and at least min_names) on at least half
        of the bars of every validation window whose data differs from the development data (never the holdout), so a strategy that could
        hardly trade on another exchange is fixed before it uses a trial. It reads only how many coins pass the universe
        filters there (dollar volume, history, activity), never a return, and tells the author only "fewer than half"
        and the count on the last day before the window. None when it can trade; config tradable_check false turns the
        check off. In council-1 and council-ml-1, 25 of 130 strategies made exactly nothing on Hyperliquid."""
        if not self.tcfg.get("tradable_check", True):
            return None
        from bt.strategy.build import universe_mask
        pf = s["portfolio"]; day = 86400 * 10**9
        need = max(int(pf.get("min_names", 15)), int(pf.get("n_long", 5)) + int(pf.get("n_short", 5))) if pf["type"] == "top_bottom" else 1
        for w in self.tcfg["validation"]["windows"]:
            if w["data"] == self.dk:
                continue
            pn = self.sess.panel(w["data"]).main_view(); t1, t2 = to_ns(w["from"]), to_ns(w["to"])   # joined partner columns are never in the universe
            m = universe_mask(s, pn); n = m.sum(axis=1)
            inside = (pn.times >= t1) & (pn.times < t2)
            if not inside.any() or float(np.mean(n[inside] >= need)) >= 0.5:
                continue
            before = (pn.times >= t1 - day) & (pn.times < t1)
            start = int(np.median(n[before])) if before.any() else 0
            venue, days = self.datas[w["data"]]["venue"], int((t1 - to_ns(self.datas[w["data"]]["from"])) // day)
            hist = s["universe"].get("min_history_days")
            return (f"on {venue} this universe holds enough coins for this book ({need}" + (": n_long + n_short, and at least min_names" if pf["type"] == "top_bottom" else "")
                    + f") on fewer than half of the bars of its later test period, so it would hardly trade there (on the day before that period it holds {start}). "
                    + (f"The {venue} data before that period covers {days} days, so min_history_days {hist} removes coins for a long time; " if hist and hist > days - 30 else "")
                    + f"Use a universe that exists on {venue} too (e.g. top_n_by_adv 30-60, or min_adv_usd of 1-5 million) or a book that needs fewer coins.")
        return None

    # ---- model strategies
    def ml_check(self, s: dict) -> str | None:
        """The model menu the proposers are given (catalog.ML_LIMITS); None when the spec keeps to it."""
        from bt.features import FEATURES
        from bt.strategy import expr as E
        from .catalog import ML_LIMITS, LABELS_SHOWN, HIDDEN
        sig = s["signal"]; ms = sig.get("model_spec")
        if "model_id" in sig or not isinstance(ms, dict):
            return "a model signal needs a model_spec (stored models are not available here)"
        t = ms.get("type", "lightgbm")
        if t not in ("lightgbm", "ridge"):
            return f"model type must be lightgbm or ridge, not {t!r}"
        for k, v in (ms.get("params") or {}).items():
            if k not in ML_LIMITS[t]:
                return f"{t} param {k!r} is not available (available: {', '.join(ML_LIMITS[t])})"
            lo, hi = ML_LIMITS[t][k]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
                return f"{t} param {k} must be a number in {lo:g}..{hi:g}"
        from .catalog import FEATURE_SETS
        from bt.features.library import SETS
        fs = ms.get("features") or {}
        if set(fs) - {"set", "columns"}:
            return "model_spec.features takes \"set\" and/or \"columns\""
        if fs.get("set") is not None and fs["set"] not in FEATURE_SETS:
            return f"feature set must be one of {', '.join(FEATURE_SETS)}"
        cols = fs.get("columns") if fs.get("columns") is not None else []
        if not isinstance(cols, list) or (not cols and not fs.get("set")):
            return "model_spec.features needs a set or a non-empty list of columns [name, feature, params]"
        n_set = len(SETS[fs["set"]]()) if fs.get("set") else 0
        if n_set + len(cols) > ML_LIMITS["max_columns"]:
            return f"at most {ML_LIMITS['max_columns']} columns in all ({fs.get('set')} has {n_set})"
        names = set()                                                       # (an added column named like one of the set's is renamed in ml_fill)
        for c in cols:
            if not (isinstance(c, list) and len(c) == 3 and isinstance(c[0], str) and isinstance(c[2], dict)):
                return f"column {c!r} must be [name, feature, params]"
            if c[0] in names:
                return f"column name {c[0]!r} is used twice"
            names.add(c[0])
            if c[1] == "expr":
                try:
                    E.parse(str(c[2].get("expr", "")), 86400 * 10**9 // BAR_NS[s["bar"]])
                except Exception as e:                                        # noqa: BLE001
                    return f"column {c[0]}: the formula is invalid: {e}"
            elif c[1] not in FEATURES or c[1] in HIDDEN:
                return f"column {c[0]}: unknown feature {c[1]!r}"
            else:
                try:
                    E.parse(f"{c[1]}(" + ", ".join(f"{k}={v}" for k, v in c[2].items()) + ")", 86400 * 10**9 // BAR_NS[s["bar"]])
                except Exception as e:                                        # noqa: BLE001
                    return f"column {c[0]}: {e}"
        lab = ms.get("label") or {}
        if lab.get("name") not in LABELS_SHOWN or set(lab) - {"name", "bars", "vol_scaled", "clip", "demean_within"}:
            return f"label must be {{\"name\": {' | '.join(LABELS_SHOWN)}, \"bars\": H, \"vol_scaled\": true|false, \"clip\": c, \"demean_within\": optional}}"
        dw = lab.get("demean_within")
        if dw is not None:
            n = ((dw.get("params") or {}).get("n") if isinstance(dw, dict) else None)
            lo, hi = ML_LIMITS["demean_buckets"]
            if not isinstance(dw, dict) or dw.get("feature") != "vol_bucket" or set(dw) - {"feature", "params"} or set(dw.get("params") or {}) - {"n"} \
                    or not isinstance(n, int) or not lo <= n <= hi:
                return f"demean_within must be {{\"feature\": \"vol_bucket\", \"params\": {{\"n\": {lo}..{hi}}}}}"
        lo, hi = ML_LIMITS["label_bars"]
        if not isinstance(lab.get("bars"), int) or not lo <= lab["bars"] <= hi:
            return f"label bars must be an integer in {lo}..{hi}"
        return None

    def ml_fill(self, s: dict) -> dict:
        """The harness's part of a model spec: training data (the development data only), seeds, subsampling."""
        s = copy.deepcopy(s); ms = s["signal"]["model_spec"]; ml = self.T[s["bar"]]["ml"] or self.ml
        uni = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}
        from bt.features.library import SETS
        fs = ms["features"]                                                # a set is written out: the strategy names its columns
        base = [list(c) for c in SETS[fs["set"]]()] if fs.get("set") else []
        taken = {c[0] for c in base}; extra = []
        for c in [list(c) for c in (fs.get("columns") or [])]:
            if c[0] in taken:                                              # an added column named like one of the set's
                c[0] = next(f"{c[0]}_{k}" for k in range(2, 100) if f"{c[0]}_{k}" not in taken)
            taken.add(c[0]); extra.append(c)
        cols = base + extra
        # training: the development data, and any extra sources the timeframe gives (other venues' data up to the same end)
        train = [{"data": k, "universe": uni, "rows_to": self.tcfg["dev"]["to"], "labels_to": self.tcfg["dev"]["to"]}
                 for k in [self.dk] + list(ml.get("train_extra") or [])]
        s["signal"]["model_spec"] = {"type": ms.get("type", "lightgbm"), "params": ms.get("params") or {}, "features": {"columns": cols},
                                     "label": ms["label"], "train": train,
                                     "seeds": list(ml.get("seeds", [0, 1])), "subsample_every_bars": ml.get("subsample_every_bars"),
                                     "min_train_rows": int(ml.get("min_train_rows", 2000)),
                                     **({"train_listed": ms["train_listed"]} if ms.get("train_listed") else {})}
        return ST.load(s)

    def ml_signal(self, s: dict):
        """Walk-forward predictions on the development data (from the store's cache when a job already made them)."""
        if getattr(self, "jobs", None) is not None:
            self.jobs.ensure([(s, self.dk, self.refit)])
        return self.sess.model_signal(s, self.dk, self.refit)

    def evaluate(self, p: dict, extra: dict | None = None) -> dict:
        """A proposal's row: its development results, the gate, the closest earlier strategies, and whether it may go to
        confirmation (row["eligible"]). Nothing is validated or saved here; the row joins self.rows."""
        n = len(self.rows) + 1
        with open(self.p_calls, "a") as f:
            for i, c in enumerate(p["calls"]):
                f.write(json.dumps({"n": n, "attempt": i, **c}, default=str) + "\n")
        cost = float(sum(c.get("cost") or 0.0 for c in p["calls"])); self.spent += cost
        row = {"n": n, "proposer": getattr(self.proposer, "kind", "council"), "hypothesis": p.get("hypothesis"), "differs": p.get("differs"),
               "repaired": bool(p.get("repaired")), "errors": p.get("errors") or [],
               "calls": len(p["calls"]), "cost": round(cost, 6), "tokens_in": sum(c.get("prompt_tokens") or 0 for c in p["calls"]),
               "tokens_out": sum(c.get("completion_tokens") or 0 for c in p["calls"]), **(extra or {})}
        if not p["valid"]:
            row.update(status="invalid", error=p["error"], strategy=p.get("strategy"), eligible=False)
        else:
            s, out = p["checked"] if p.get("checked") else self.last
            self.use(s["bar"]); self.bar_of[n] = s["bar"]
            fam, cid = R.family_id(s), R.config_id(s, self.ex)
            mb = out["ledger"].bars[out["ledger"].bars["phase"] == "measure"]
            pick = lambda m: {k: (round(m[k], 4) if isinstance(m.get(k), float) else m.get(k)) for k in DEV_KEYS}
            row.update(status="ok", strategy=s, family=fam, config=cid, dev_run=out["run_id"], dev=pick(out["metrics"]),
                       by_year=by_year(mb, s["bar"]), alarms=out["alarms"], gate=gate_ok(self.gate, out["metrics"]), eligible=False)
            self.configs[cid] = n
            try:
                row["horizon"] = self.horizon_profile(s)
            except Exception as e:                                        # noqa: BLE001 - a diagnostic, never a reason to fail
                row["horizon"] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            dd = daily(mb); fbars, fbar = mb, s["bar"]
            if p.get("idea"):
                row["idea"] = str(p["idea"])[:80]
            if p.get("source"):
                row["source"] = str(p["source"])[:40]                         # the paper the idea builds on (pilot.scout)
            if p.get("tune"):                                             # an idea with a grid: the tuned walk-forward result is judged
                from . import tune as TU
                row["tune"], dd = p["tune"]; row["tune"] = dict(row["tune"])
                row["gate"] = bool(row["tune"]["breadth_ok"] and gate_ok(self.gate, row["tune"]["tuned"]))
                row["tune"]["by_year"] = TU.by_year(dd); fbars, fbar = TU.as_bars(dd), "1d"
            rel = self.related(dd)
            if rel:
                k = max(rel, key=rel.get); row["nearest"] = [self.label(k), rel[k]]
            same = {k: c for k, c in rel.items() if c >= self.idea_corr}
            row["same_idea"] = sorted(self.label(k) for k in same)
            row["_also"] = sorted({self.family_of(k) for k in same if self.family_of(k)})
            seen = sorted((k for k in same if self.judged(k)), key=lambda k: -same[k])
            try:
                vr = self.vs_reference(s["bar"], dd)
                if vr:
                    row["vs_ref"] = vr
            except Exception as e:                                        # noqa: BLE001 - a comparison, never a reason to fail
                row["vs_ref"] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            imp_t = self.cfg.get("improvement_t")                         # a change that beats the reference beyond noise is judged
            better = imp_t is not None and (row.get("vs_ref") or {}).get("t", -1e9) >= float(imp_t)
            if self.tcfg.get("folds"):
                row["folds"] = fold_check(fbars, fbar, self.tcfg["folds"])
            shot = self.idea_shot(row.get("idea"))
            if not row["gate"]:
                tu = row.get("tune")
                row["stage"] = ("development only (did not pass the gate)" if not tu else
                                f"development only (the grid is not broadly profitable: {tu['positive']} of {tu['variants']} combinations earn money, "
                                f"needs {tu['breadth']:.0%})" if not tu["breadth_ok"] else
                                "development only (the walk-forward-tuned result did not pass the gate)")
            elif row.get("folds") and not row["folds"]["ok"]:
                f = row["folds"]; fs = self.tcfg["folds"]
                if f["positive"] >= f["need"] and f["of"] >= int(fs.get("min_folds", 3)):
                    row["stage"] = (f"development only (passed the gate, but {f['top_year']} earned {f['top_share']:.0%} of the development profit "
                                    f"(limit {float(fs['max_year_share']):.0%}): the edge is concentrated in one year)" if f.get("top_share") is not None else
                                    "development only (passed the gate, but the development profit is not positive across periods)")
                else:
                    row["stage"] = (f"development only (passed the gate, but not the walk-forward rule: positive in {f['positive']} of {f['of']} "
                                    f"{'half-years' if fs.get('period') == 'half' else 'years'}, needs {f['need']}" + (f" of at least {fs.get('min_folds', 3)}" if f["of"] < int(fs.get("min_folds", 3)) else "") + ")")
            elif shot:
                row["stage"] = f"development only (the idea {row['idea']!r} has had its validation shot: #{shot})"
            elif better and (fam in self.validated or R.family_ids(s) & self.judged_fams.get(s["bar"], set()) or seen):
                row["stage"] = (f"passed the development gate (an idea already validated, but better than the reference beyond noise: "
                                f"paired t {row['vs_ref']['t']:+.2f})"); row["eligible"] = True
            elif fam in self.validated:
                row["stage"] = "development only (an earlier strategy of this family was already validated)"
            elif R.family_ids(s) & self.judged_fams.get(s["bar"], set()):
                row["stage"] = "development only (this family was already validated in an earlier campaign)"
            elif seen:
                row["stage"] = (f"development only (same idea as {self.label(seen[0])}: daily returns correlated {same[seen[0]]:.2f} on development; "
                                f"it was already validated)")
            else:
                row["stage"] = "passed the development gate"; row["eligible"] = True
            if row["eligible"] and self.tcfg["dev"].get("also"):          # the same strategy on the other development data
                try:
                    row["also"] = self.dev_also(s, main_exposure=float(out["metrics"].get("gross_exposure") or 0.0))
                except GovernanceError:
                    raise
                except Exception as e:                                    # noqa: BLE001
                    row["also"] = {"error": {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}}
                bad = [k for k, v in row["also"].items() if not v.get("ok")]
                if bad:
                    row["eligible"] = False
                    why = "; ".join(row["also"][k]["why"] for k in bad if row["also"][k].get("why"))
                    row["stage"] = f"development only (passed the gate, but not the check on {', '.join(bad)}" + (f": {why}" if why else "") + ")"
            self.daily = pd.concat([self.daily, dd.rename(str(n)).to_frame()], axis=1)
            self.daily.to_parquet(self.p_daily)
        self.rows.append(row)
        return row

    def idea_shot(self, idea) -> int | None:
        """The proposal that used this idea's one validation shot, if any (ideas are told apart by name, pilot.tune)."""
        from . import tune as TU
        k = TU.idea_key(idea)
        return next((r["n"] for r in self.rows if r.get("validation") and TU.idea_key(r.get("idea")) == k), None) if k else None

    def names(self, s: dict, key: str, frm: str, to: str) -> float:
        """The median number of instruments in the strategy's universe on a dataset over a window (bars with none left
        out: an exchange's first months)."""
        cx = self.sess.context(key, s); t = cx.panel.times
        n = cx.universe[(t >= to_ns(frm)) & (t < to_ns(to))].sum(1)
        return float(np.median(n[n > 0])) if (n > 0).any() else 0.0

    def sized_for(self, s: dict, key: str, frm: str, to: str) -> tuple[dict, dict | None]:
        """A top_bottom book resized to another dataset's universe: the same share of the names on each side (n_long,
        n_short, min_names and top_n_by_adv scaled by the ratio of median universe sizes). Unchanged when the other data
        has at least 90% as many names. Returns (strategy, {ratio, n_long, n_short, min_names} or None)."""
        pf = s["portfolio"]
        if pf.get("type") != "top_bottom":
            return s, None
        w = dev_window(self.tcfg, False)
        main, other = self.names(s, self.dk, w["from"], w["to"]), self.names(s, key, frm, to)
        if main <= 0 or other >= 0.9 * main:
            return s, None
        r = other / main; s2 = copy.deepcopy(s); p2 = s2["portfolio"]
        for k in ("n_long", "n_short"):
            if isinstance(p2.get(k), (int, float)) and p2[k] > 0:
                p2[k] = max(2, int(round(p2[k] * r)))
        if isinstance(p2.get("min_names"), (int, float)):
            p2["min_names"] = max(int(p2.get("n_long", 0) or 0) + int(p2.get("n_short", 0) or 0), int(round(p2["min_names"] * r)))
        if isinstance(s2["universe"].get("top_n_by_adv"), (int, float)):
            s2["universe"]["top_n_by_adv"] = max(10, int(round(s2["universe"]["top_n_by_adv"] * r)))
        return s2, {"ratio": round(r, 3), "names": [round(main, 1), round(other, 1)],
                    **{k: p2.get(k) for k in ("n_long", "n_short", "min_names")}}

    def inputs_missing(self, s: dict, key: str) -> str | None:
        """Why an expression strategy's signal cannot be computed on a dataset (its inputs are not there), or None."""
        sig = s.get("signal") or {}
        if sig.get("type") != "expression":
            return None
        try:
            cx = self.sess.context(key, s)
            x = np.asarray(E.evaluate(E.parse(sig["expr"], cx.bpd), cx), float)
        except Exception as e:                                                # noqa: BLE001
            return f"its inputs cannot be computed there ({type(e).__name__}: {str(e)[:120]})"
        u = cx.universe
        return None if u.any() and np.isfinite(np.where(u, x, np.nan)).sum() >= 0.02 * u.sum() else "its inputs are missing there"

    def dev_also(self, s: dict, main_exposure: float | None = None) -> dict:
        """The strategy on the timeframe's other development windows (dev.also: another exchange's data over development
        dates, each with its own gate): {name: {net, sharpe, tstat, exposure, ok}}. Unrecorded backtests on development
        data; a model strategy's walk-forward predictions there come from the same training data and refits.
        A top_bottom book is resized to the other universe (sized_for), and with main_exposure given (a candidate's check)
        it counts only when the book holds positions there on at least ALSO_MIN_INVESTED of the bars: a book that cannot
        form on the other exchange has not been checked there. A strategy whose inputs the other data lack is skipped (said so)."""
        out = {}; model = s["signal"]["type"] == "model"
        if s["portfolio"]["type"] == "pair":
            return {a["name"]: {"ok": True, "skipped": "trades both exchanges at once"} for a in self.tcfg["dev"]["also"]}
        if model and (uses_ctx(s) or re.search(r"\b(fund_gap|px_gap)\b", json.dumps(s.get("signal")))):
            return {a["name"]: {"ok": True, "skipped": "a model with Hyperliquid-only inputs"} for a in self.tcfg["dev"]["also"]}
        if re.search(r"\b(fund_gap|px_gap)\b", json.dumps(s.get("signal"))):
            return {a["name"]: {"ok": True, "skipped": "uses the gap between the exchanges"} for a in self.tcfg["dev"]["also"]}
        for a in self.tcfg["dev"]["also"]:
            miss = self.inputs_missing(s, a["data"])
            if miss:
                out[a["name"]] = {"ok": True, "skipped": miss}; continue
            s_main = s
            s, sized = self.sized_for(s_main, a["data"], a["from"], a["to"])
            sig = None
            if model:
                if getattr(self, "jobs", None) is not None:
                    self.jobs.ensure([(s, a["data"], self.refit)])
                sig = self.sess.model_signal(s, a["data"], self.refit)
            pn = self.sess.panel(a["data"]); frm = a["from"]
            need = int(s["portfolio"].get("hold_bars", 1)) + EX.delay_bars(self.ex) + int(s.get("schedule", {}).get("delay_bars", 0)) + 1
            if int(np.searchsorted(pn.times, to_ns(frm), side="left")) < need < len(pn.times):   # a long hold on data that starts at the window:
                frm = pd.Timestamp(int(pn.times[need]), tz="UTC").strftime("%Y-%m-%d %H:%M")   # measure from the first bar the book can build
            o = api.backtest(s, self.datas[a["data"]], self.ex, self.store, frm, a["to"], panel=pn, signal=sig)
            m = o["metrics"]; ge = float(m.get("gross_exposure") or 0.0)
            mb = o["ledger"].bars; mb = mb[mb["phase"] == "measure"]
            inv = float((mb["gross_exposure"] > 0).mean()) if len(mb) else 0.0
            ok = gate_ok(rules.parse(a.get("gate", "net > 0")), m)
            r = {"net": round(float(m["net"]), 2), "sharpe": round(float(m["sharpe"]), 3), "tstat": round(float(m.get("tstat") or 0.0), 2),
                 "exposure": round(ge, 3), "invested": round(inv, 3), "ok": ok}
            if sized:
                r["resized"] = sized
            if main_exposure is not None and inv < ALSO_MIN_INVESTED:
                r["ok"] = False; r["why"] = (f"the book held positions on {inv:.0%} of the bars there (needs {ALSO_MIN_INVESTED:.0%}): "
                                             "it could not form on the other exchange, so it is not checked")
            out[a["name"]] = r; s = s_main
        return out

    def reference(self, bar: str) -> dict | None:
        """The timeframe's reference strategy (config "reference": {bar: strategy}), run once on the development window
        without a record (it is not a trial): {name, strategy, dev, by_year, daily}. Kept in the campaign folder."""
        if bar in self.refs:
            return self.refs[bar]
        spec = (self.cfg.get("reference") or {}).get(bar)
        if not spec:
            self.refs[bar] = None; return None
        p = os.path.join(self.out, f"reference_{bar}.json")
        if os.path.exists(p):
            r = json.load(open(p))
        else:
            was = self.bar; self.use(bar)
            try:
                s = ST.load(copy.deepcopy(spec)); model = s["signal"]["type"] == "model"; sig = None
                if model:
                    err = self.ml_check(s)
                    if err:
                        raise ValueError(f"reference strategy for {bar}: {err}")
                    s = self.ml_fill(s); sig = self.ml_signal(s)
                w = dev_window(self.tcfg, model)
                o = api.backtest(s, self.datas[self.dk], self.ex, self.store, w["from"], w["to"], panel=self.sess.panel(self.dk), signal=sig)
                mb = o["ledger"].bars[o["ledger"].bars["phase"] == "measure"]; dd = daily(mb)
                r = {"name": spec.get("name", "reference"), "strategy": spec, "dev": {k: (round(o["metrics"][k], 4) if isinstance(o["metrics"].get(k), float) else o["metrics"].get(k)) for k in DEV_KEYS},
                     "by_year": by_year(mb, bar), "daily": {str(int(k)): float(v) for k, v in dd.items()}}
                if self.tcfg["dev"].get("also"):
                    r["also"] = self.dev_also(s)
                with open(p + ".tmp", "w") as f:
                    json.dump(r, f, default=float)
                os.replace(p + ".tmp", p)
                self.log(f"reference {bar}: {r['name']}: dev net {r['dev']['net']:.1f}%/yr Sharpe {r['dev']['sharpe']:.2f} t {r['dev'].get('tstat') or 0:.2f}")
            finally:
                self.use(was)
        r["daily"] = pd.Series({int(k): v for k, v in r["daily"].items()}).sort_index()
        self.refs[bar] = r
        return r

    def reference_cid(self, bar: str) -> str | None:
        """Config id of the timeframe's reference strategy (filled like a proposal), so an exact copy is refused."""
        if not hasattr(self, "_ref_cids"):
            self._ref_cids = {}
        if bar not in self._ref_cids:
            spec = (self.cfg.get("reference") or {}).get(bar); cid = None
            if spec:
                was = self.bar; self.use(bar)
                try:
                    s = ST.load(copy.deepcopy(spec))
                    if s["signal"]["type"] == "model":
                        s = self.ml_fill(s)
                    cid = R.config_id(s, self.ex)
                finally:
                    self.use(was)
            self._ref_cids[bar] = cid
        return self._ref_cids[bar]

    def vs_reference(self, bar: str, dd: pd.Series) -> dict | None:
        """A strategy's development daily returns against the reference's on the same days: net difference (%/yr), the
        paired t of the daily differences, and the correlation."""
        ref = self.reference(bar)
        if ref is None:
            return None
        j = pd.concat([dd.rename("s"), ref["daily"].rename("r")], axis=1, join="inner").dropna()
        if len(j) < 30:
            return None
        d = j["s"] - j["r"]; sd = float(d.std(ddof=1))
        return {"d_net": round(float(d.mean() * 365 * 100), 1), "t": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else 0.0,
                "corr": round(float(j["s"].corr(j["r"])), 2), "days": int(len(d))}

    def horizon_profile(self, s: dict) -> dict | None:
        """The development score's rank IC by horizon (cross-sectional books only), with the period the book held."""
        if s["portfolio"]["type"] not in ("top_bottom", "bucket_neutral"):
            return None
        cx = self.sess.context(self.dk, s)
        x = self.ml_signal(s) if s["signal"]["type"] == "model" else ST.build.signal_of(s, cx, self.store)
        if x is None:
            return None
        mv = cx.panel; w = dev_window(self.tcfg, s["signal"]["type"] == "model")
        rows = (mv.times >= to_ns(w["from"])) & (mv.times < to_ns(w["to"]))
        fee, slip = EX.cost_rates(self.ex, list(mv.instruments))
        cost = float(np.median(fee + slip)) if len(fee) else 0.0
        prof = ic_profile(np.asarray(x, float), mv["close"], cx.universe, rows, cost=cost, bars_per_year=365 * 86400 * 10**9 / BAR_NS[mv.bar],
                          funding=mv["funding"] if "funding" in mv.fields else None)
        best = max(prof, key=lambda h: prof[h][4]) if prof else None
        return {"hold": int(s["portfolio"].get("hold_bars", 1)), "ic": prof, "best": best, "cost_bps": round(cost * 1e4, 1)}

    def _signal_kw(self, s: dict, key: str) -> dict:
        """A model strategy's walk-forward signal on another data spec (trained on the development data only)."""
        if s["signal"]["type"] != "model":
            return {}
        return dict(signal=self.sess.model_signal(s, key, self.refit), signal_inputs={"refit": self.refit, "train": {self.dk: self.datas[self.dk]}})

    def validate_row(self, row: dict) -> dict:
        """Validation: recorded runs on the validation windows and the validation gate over them. The proposers see only
        row["validation"] ("passed" / "not passed"); the metrics stay in the row for the report."""
        self.use(row["strategy"]["bar"])
        s = row["strategy"]; ws = self.tcfg["validation"]["windows"]
        self.validated.add(row["family"]); self.validated_n.add(row["n"])
        self.keep_panels({w["data"] for w in ws}, dev=self.datas[self.dk]["bar"] not in HEAVY_BARS)   # validation does not read the development data
        try:
            if s["signal"]["type"] == "model" and getattr(self, "jobs", None) is not None:
                self.jobs.ensure([(s, w["data"], self.refit) for w in ws])
            res = {}
            for w in ws:
                ov = w.get("overrides") or {}
                sw = ST.load(apply_overrides(s, {k: v for k, v in ov.items() if not k.startswith("execution.")}))
                exw = EX.load(apply_overrides(self.ex, {k[len("execution."):]: v for k, v in ov.items() if k.startswith("execution.")}))
                o = api.run(sw, self.datas[w["data"]], exw, self.store, w["from"], w["to"], runs=self.runs, panel=self.sess.panel(w["data"]),
                            campaign=self.campaign, **self._signal_kw(sw, w["data"]))
                res[w["name"]] = {k: o["metrics"].get(k) for k in ("net", "sharpe", "sharpe_daily", "tstat", "maxdd", "cost", "funding", "turn_day",
                                                                   "top_instrument_share", "top_month_share", "top_tenth_share")} | {"run_id": o["run_id"]}
            env = {"windows": res, "groups": {"validation": [w["name"] for w in ws]}, "primary": "validation"}
            try:
                ok = _true(rules.evaluate(self.vgate, env))
            except rules.RuleError:
                ok = False
            row["validation_metrics"] = res
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            ok = False; row["validation_error"] = f"{type(e).__name__}: {str(e)[:600]}"
        row["validation"] = "passed" if ok else "not passed"
        row["stage"] = "passed the development gate; validation passed; judged on the holdout (result not shown)" if ok else \
                       "passed the development gate; validation not passed"
        return row

    def keep_panels(self, need: set, dev: bool = True):
        """Drop the session's panels (and their feature caches) that the next stage does not read: the development panel
        and `need` stay. 1-minute panels are dropped when not needed, and while a 1-minute strategy is worked on every other
        panel is dropped too: a 1-minute development, validation and holdout panel together do not fit in memory."""
        keep = ({self.dk} if dev else set()) | set(need); heavy = lambda k: self.datas[k]["bar"] in HEAVY_BARS
        drop = [k for k in self.sess.panels if k not in keep and (heavy(k) or heavy(self.dk) or self.tcfg.get("memory") == "lean")]
        for k in drop:
            del self.sess.panels[k]
        for ck in [ck for ck in self.sess.ctx if ck[0] in drop or heavy(ck[0])]:   # features of a 1-minute panel are never kept
            del self.sess.ctx[ck]
        if drop:
            gc.collect()

    def holdout(self, row: dict) -> dict:
        """The holdout judgement of a strategy that passed validation: a frozen validation with the pass rule on the
        holdout windows. The pilot records a single-use vault release for each reservation the judgement touches (the
        governance record of why the holdout was opened); success = verdict pass. Never shown to the proposers."""
        from bt.validation import model_data_windows
        self.use(row["strategy"]["bar"])
        jw = self.judged_on(row["strategy"])
        self.keep_panels({w["data"] for w in jw})
        try:
            model = row["strategy"]["signal"]["type"] == "model"
            sch = copy.deepcopy(self.scheme_ml if model else self.scheme)
            sch["split"]["confirm"] = [w for w in sch["split"]["confirm"] if w["name"] in {x["name"] for x in jw}]
            # what validate() checks: the whole span each holdout data spec reads (its lead-in too), not only the measured window
            hw = [x for d in sorted({w["data"] for w in jw}) for x in api.vault_windows(self.datas[d], *api.read_span(self.datas[d]))]
            hw += model_data_windows(row["strategy"], self.datas, [w["data"] for w in jw] + [self.dk])
            vault = GV.Vault(self.runs)
            unused = {x["vault_id"] for x in vault.list()["releases"] if x["used_by"] is None}   # left by a judgement that failed before its result
            for r in vault.touches(hw):
                if r["id"] not in unused:
                    vault.release(r["id"], f"{self.campaign} #{row['n']} passed development" + ("" if final_validation(self.tcfg) else " and validation")
                                  + ": final judgement")
            if model and getattr(self, "jobs", None) is not None:                # holdout predictions only once the release exists
                self.jobs.ensure([(row["strategy"], w["data"], self.refit) for w in [self.tcfg["dev"]] + jw])
            res = validate(row["strategy"], self.datas, self.ex, sch, self.store, runs=self.runs, log=lambda m: self.log("  " + m),
                           campaign=self.campaign, session=self.sess, planned_trials=self.n_max, also_families=set(row.get("_also") or []))
            row["holdout"] = summarize(res)
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            row["holdout"] = {"verdict": "error", "reasons": [f"{type(e).__name__}: {str(e)[:600]}"]}
        row["success"] = row["holdout"].get("verdict") == "pass"
        if row["success"]:
            self.log(f"SUCCESS: #{row['n']} {row['strategy'].get('name')} passed the final judgement")
            self.enroll(row)
        return row

    # ---------------------------------------------------------------- the screen (pilot.screen)
    def screen(self, bar: str) -> dict:
        """The feature screen on a timeframe's development data (computed once per campaign, kept in the out folder)."""
        from . import screen as SC
        p = os.path.join(self.out, f"screen_{bar}.json")
        if os.path.exists(p):
            return json.load(open(p))
        spec = self.cfg.get("screen") or {}
        self.use(bar)
        cx = self.sess.context(self.dk, {"universe": {**SC.UNIVERSE, **(spec.get("universe") or {})}})
        mv = cx.panel; w = dev_window(self.tcfg)
        fee, slip = EX.cost_rates(self.ex, list(mv.instruments))
        sc = SC.run(cx, mv["close"], mv.times, w["from"], w["to"], bar, float(np.median(fee + slip)) if len(fee) else 0.0, float(spec.get("q", 0.1)),
                    formulas=SC.candidates(bar) + SC.extra(bar, spec.get("extra")), funding=mv["funding"] if "funding" in mv.fields else None)
        with open(p + ".tmp", "w") as f:
            json.dump(sc, f, default=float)
        os.replace(p + ".tmp", p)
        self.log(f"screen {bar}: {sc['tests']} tests, {sc['discoveries']} discoveries, {len(sc['survivors'])} inputs pay after costs")
        return sc

    def screens(self) -> str:
        """The screens of every timeframe, as text for the council (sets self.screen_text)."""
        from . import screen as SC
        if not self.cfg.get("screen"):
            self.screen_text = ""; return ""
        top = int(self.cfg["screen"].get("top", 25))
        self.screen_text = "\n\n".join(SC.text(self.screen(b), top) for b in self.bars if b in SC.LOOKBACKS)
        return self.screen_text

    # ---------------------------------------------------------------- the book (pilot.book)
    def book_members(self) -> list[dict]:
        """The book's members so far: strategies sent to validation, by development t, each correlated below the book's
        limit with those already in (development daily returns)."""
        from . import book as BK
        c = [{"n": r["n"], "t": float(((r.get("tune") or {}).get("tuned") or r.get("dev") or {}).get("tstat") or 0.0)}   # an idea: its tuned t
             for r in self.rows if r.get("status") == "ok" and r.get("validation")]
        return BK.select(c, self.daily, BK.spec_of(self.cfg))

    def book_text(self) -> str:
        from . import book as BK
        if not self.cfg.get("book"):
            return ""
        m = self.book_members()
        return BK.dev_text(m, BK.stats(BK.combine(self.daily, m)) if m else {}, BK.spec_of(self.cfg), {r["n"]: r for r in self.rows})

    def judge_book(self) -> dict | None:
        """The book's one judgement on the validation windows (per membership): each member run on its timeframe's
        windows, combined at the development weights. Figures go to book.json (never in a prompt); on a pass every
        member is enrolled for paper trading as one group at its weight."""
        from . import book as BK
        if not self.cfg.get("book"):
            return None
        spec = BK.spec_of(self.cfg); mem = self.book_members(); p = os.path.join(self.out, "book.json")
        key = ",".join(f"{m['n']}:{m['weight']}" for m in mem)
        past = json.load(open(p)) if os.path.exists(p) else {"judgements": []}
        if any(j["key"] == key for j in past["judgements"]):
            return next(j for j in past["judgements"] if j["key"] == key)
        by = {r["n"]: r for r in self.rows}; val = {}
        for m in mem:
            s = by[m["n"]]["strategy"]; self.use(s["bar"]); parts = []
            for w in self.judged_on(s):
                o = api.run(ST.load(s), self.datas[w["data"]], self.ex, self.store, w["from"], w["to"], runs=self.runs, panel=self.sess.panel(w["data"]),
                            campaign=self.campaign, **self._signal_kw(s, w["data"]))
                b = o["ledger"].bars
                parts.append(daily(b[b["phase"] == "measure"]))
            val[str(m["n"])] = pd.concat(parts).groupby(level=0).sum() if parts else pd.Series(dtype=float)
        vd = pd.DataFrame(val)
        v = BK.verdict(vd, mem, spec) if mem else {"pass": False, "reasons": ["no members"], "stats": {}, "member_shares": {}}
        j = {"key": key, "time": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "members": mem, "spec": spec,
             "development": BK.stats(BK.combine(self.daily, mem)) if mem else {}, "validation": v["stats"], "member_shares": v["member_shares"],
             "pass": v["pass"], "reasons": v["reasons"], "own_validation": {m["n"]: by[m["n"]].get("validation") for m in mem}}
        past["judgements"].append(j)
        with open(p + ".tmp", "w") as f:
            json.dump(past, f, indent=1, default=float)
        os.replace(p + ".tmp", p)
        vd.to_parquet(os.path.join(self.out, "book_validation_daily.parquet"))
        self.log(f"the book ({len(mem)} members): validation {'PASSED' if v['pass'] else 'not passed'}")
        if v["pass"]:
            for m in mem:
                self.enroll(by[m["n"]], group={"name": f"{self.campaign}-book", "weight": m["weight"]})
        return j

    def freeze(self, s: dict) -> str:
        """The model that traded the end of the final judgement, stored as a bundle (model_id): the last walk-forward fit
        of the judged window's predictions (trained on data up to the development end; LightGBM boosters, one per seed)."""
        from bt.validation import prediction_path
        from bt import models
        jw = self.judged_on(s)[0]
        c = json.load(open(prediction_path(self.store, s, jw["data"], self.scheme_ml["refit"], self.datas)))
        fit = next(b["fit"] for b in reversed(c["blocks"]) if b.get("fit"))
        d = os.path.join(self.store.root, "models", "fits", fit)
        files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt"))
        if s["signal"]["model_spec"].get("type", "lightgbm") != "lightgbm":
            raise ValueError("only LightGBM models are stored as bundles")
        return models.put(self.store, files, {"columns": s["signal"]["model_spec"]["features"]["columns"]},
                          f"{self.campaign}: frozen at the development end (fit {fit})", trained_through=self.tcfg["dev"]["to"])

    def judged_on(self, s: dict) -> list[dict]:
        """The final judgement's windows for a strategy: with judge_on_strategy_venue, those on the exchange its universe
        names (the one it would trade; the other venue's data is not judged), else every one."""
        jw = judge_windows(self.tcfg)
        if self.cfg.get("judge_on_strategy_venue"):
            jw = [w for w in jw if self.datas[w["data"]]["venue"] == s["universe"].get("venue")]
        return jw

    def enroll(self, row: dict, group: dict | None = None):
        """A successful strategy goes on to paper trading: one file in cfg['paper_enroll'] that the paper step reads
        (strategy, execution, the development data spec as the template for live data). group: {"name", "weight"} for a
        member of the campaign's book (paper trading reports the group's combined result); own: whether the strategy
        passed its own validation. With cfg["probation"], the enrollment is on probation (paper trading's sequential rule
        promotes or drops it)."""
        d = self.cfg.get("paper_enroll")
        if not d:
            return
        d = os.path.expanduser(d)
        tmpl = {k: v for k, v in self.datas[self.judged_on(row["strategy"])[0]["data"]].items() if k not in ("snapshot", "from", "to")}   # the venue it was judged on
        used = tables_used(row["strategy"])
        tmpl["tables"] = [t for t in tmpl.get("tables", []) if t not in NOT_LIVE or t in used]       # research-only tables it does not read
        if used & set(NOT_LIVE):                                          # paper trading has no live feed for these yet
            d = os.path.join(os.path.dirname(d.rstrip("/")), "enroll_pending_live")
            self.log(f"  needs live data paper trading does not collect yet ({', '.join(sorted(used & set(NOT_LIVE)))}): enrollment held in {d}")
        os.makedirs(d, exist_ok=True)
        e = {"name": f"{self.campaign}#{row['n']}", "campaign": self.campaign, "n": row["n"], "config": row.get("config"),
             "enrolled_at": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "strategy": row["strategy"], "execution": self.ex, "data": tmpl}
        if self.cfg.get("probation"):
            e["probation"] = True
        e["own_validation"] = bool(row.get("success"))
        prev = os.path.join(d, f"{self.campaign}-{row['n']}.json")
        if os.path.exists(prev):                                          # enrolled before (its own pass): keep when, add the group
            e["enrolled_at"] = json.load(open(prev)).get("enrolled_at", e["enrolled_at"])
        if group:
            e["group"] = group
        if row["strategy"]["signal"]["type"] == "model":
            try:
                mid = self.freeze(row["strategy"])
                e["strategy"] = dict(copy.deepcopy(row["strategy"]), signal={"type": "model", "model_id": mid,
                                                                             "post": row["strategy"]["signal"].get("post", [])})
                e["model_spec"] = row["strategy"]["signal"]["model_spec"]; e["model_src"] = self.store.root
            except Exception as ex:                                       # noqa: BLE001 - enrolled all the same, not traded
                e["freeze_error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        p = os.path.join(d, f"{self.campaign}-{row['n']}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(e, f, indent=1, default=float)
        os.replace(p + ".tmp", p)
        row["paper"] = {"enrolled": p}
        self.log(f"  enrolled for paper trading: {p}")

    def advance(self, row: dict) -> dict:
        """An eligible row through validation and, if it passes, the holdout. On a timeframe without a holdout the
        validation windows are judged once, by the final rule (stress variants, concentration), and the proposers see
        its pass or fail as 'validation'."""
        self.use(row["strategy"]["bar"])
        if final_validation(self.tcfg):
            self.validated.add(row["family"]); self.validated_n.add(row["n"])
            self.holdout(row)
            ok = bool(row.get("success"))
            row["validation"] = "passed" if ok else "not passed"
            row["stage"] = ("passed the development gate; validation (the final judgement on this timeframe) " + ("passed" if ok else "not passed"))
            return row
        self.validate_row(row)
        if row["validation"] == "passed":
            self.holdout(row)
        return row

    def save(self, row: dict, t0: float) -> dict:
        row["seconds"] = round(time.time() - t0, 1)
        with open(self.p_rows, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        d = row.get("dev") or {}
        self.log(f"#{row['n']} {row.get('member', row['status'])} {row['status'] if row.get('member') else ''}".rstrip()
                 + (f" dev net {d['net']:.1f}%/yr Sharpe {d['sharpe']:.2f} | {row['stage']}" if d else f": {str(row.get('error'))[:160]}")
                 + (f" -> holdout {row['holdout']['verdict']}" if row.get("holdout") else "") + f" | ${self.spent:.2f} spent")
        return row

    def check_holdouts(self) -> list:
        check_periods(self.cfg)
        unused = [x for x in GV.Vault(self.runs).list()["releases"] if x["used_by"] is None]
        if unused:                                                            # the next holdout judgement uses them; nothing else may
            self.log(f"vault: {len(unused)} release(s) recorded but not used: " + "; ".join(f"{x['vault_id']} ({x['note'][:60]})" for x in unused))
        return [r for t in self.T.values() for r in check_holdout(t["cfg"])]

    def write_config(self, proposer):
        with open(os.path.join(self.out, "config.json"), "w") as f:
            json.dump({**self.cfg, "schemes": {b: t["scheme"] for b, t in self.T.items()}, "proposer": proposer, "bt_fingerprint_run": self.bt},
                      f, indent=1, default=str)

    def frozen(self):
        """Refuses to go on when the backtester's code changed since the campaign started."""
        if bt_fingerprint() != self.bt:
            raise GovernanceError(f"the backtester's code changed during the campaign ({self.bt} -> {bt_fingerprint()}): stopped")

    def step(self) -> dict:
        self.frozen()
        t = time.time()
        p = self.proposer.propose([visible(r) for r in self.rows], self.check)
        row = self.evaluate(p)
        if row.get("eligible"):
            self.advance(row)
        return self.save(row, t)

    def run(self, max_invalid_in_a_row: int = 5) -> dict:
        self.check_holdouts()
        if self.cfg.get("kb"):
            self.knowledge()
        self.write_config(getattr(self.proposer, "kind", None))
        stop = None
        try:
            while stop is None:
                if len(self.rows) >= self.n_max:
                    stop = f"proposal budget reached ({self.n_max})"; break
                if self.spent >= self.usd_max:
                    stop = f"dollar budget reached (${self.spent:.2f} of ${self.usd_max:.2f})"; break
                self.step()
                tail = self.rows[-max_invalid_in_a_row:]
                if len(tail) == max_invalid_in_a_row and all(r["status"] == "invalid" for r in tail):
                    stop = f"{max_invalid_in_a_row} invalid proposals in a row"
        finally:                                                              # a pod is never left running, also on an error
            if self.jobs is not None:
                self.jobs.close()
        self.log(f"stopped: {stop}")
        if self.kb is not None:                                              # this campaign joins the knowledge base
            self.kb.sync(self.cfg["kb"].get("sources", []), self.cfg["kb"].get("pilots", []))
        self.analyst()
        return {"stop": stop, "proposals": len(self.rows), "spent": round(self.spent, 4),
                "successes": [r["n"] for r in self.rows if r.get("success")]}

    # ---- earlier knowledge on this config's development window
    def backfill(self) -> dict:
        """backfill_tf for every timeframe."""
        out = {}
        try:
            for bar in self.bars:
                self.use(bar); self.keep_panels(set()); out[bar] = self.backfill_tf()   # a 1-minute panel next to the others does not fit
        finally:
            if getattr(self, "jobs", None) is not None:
                self.jobs.close()                                                 # a started pod is stopped
        return out if len(out) > 1 else out[self.bars[0]]

    def backfill_tf(self) -> dict:
        """Earlier campaigns' strategies of this timeframe that have no run on this config's whole development window are
        run on it, the way a new proposal is: on the config's development data (not the data they were run with, which
        may end before the window does), model strategies retrained walk-forward on that data, recorded under their own
        campaign so this campaign's knowledge base digest and same-idea rule see them. Strategies on another venue are
        left out."""
        from kb import KB
        if not self.cfg.get("kb"):
            raise ValueError("backfill needs a kb block")
        k = self.cfg["kb"]; kb = KB(k["path"]); kb.sync(k.get("sources", []), k.get("pilots", []))
        srcs = k.get("read_sources", ["research"])
        res = kb.q(f"SELECT * FROM results WHERE kind='run' AND is_test=0 AND source IN ({','.join('?' * len(srcs))}) ORDER BY id", srcs)
        ds = self.datas[self.dk]; venues = api.venues(ds); day = 86400 * 10**9
        same_v = [sorted(str(vs).split(",")) == sorted(venues) for vs in res["venues"]]
        wins = {m: dev_window(self.tcfg, m) for m in (False, True)}
        full = set()
        for c, ok, a, b in zip(res["config"], same_v, res["t0"], res["t1"]):
            if ok and any(abs(a - to_ns(w["from"])) <= day and abs(b - to_ns(w["to"])) <= day for w in wins.values()):
                full.add(c)
        todo = res[[ok and c not in full for c, ok in zip(res["config"], same_v)]].drop_duplicates("config", keep="last")
        reg = R.Registry(self.runs); dirs = {x["run_id"]: x.get("run_dir") for x in reg.lines() if x.get("kind") == "run"}
        done, skipped, failed = 0, 0, []
        panel = self.sess.panel(self.dk)
        for _, x in todo.iterrows():
            try:
                rd = dirs.get(x["run_id"])
                if not rd:
                    skipped += 1; continue
                inp = json.load(open(os.path.join(rd, "manifest.json")))["inputs"]; s, ex = inp["strategy"], inp["execution"]
                if s.get("bar") != self.bar or (s.get("universe") or {}).get("venue") != ds["venue"]:
                    skipped += 1; continue                                    # another timeframe's or venue's strategy
                model = s["signal"]["type"] == "model"
                if model and (not self.T[self.bar]["ml"] or not isinstance(s["signal"].get("model_spec"), dict)):
                    skipped += 1; continue                                    # no models on this timeframe, or a stored model
                kw = dict(runs=self.runs, panel=panel, campaign=x["campaign"])
                if model:
                    # its training block was the earlier campaign's (data key, rows_to = its development end): filled again
                    # for this window, so it is retrained walk-forward through it like a new proposal. That is a new
                    # configuration; the knowledge base files the result under the earlier one (backfill_of)
                    s = self.ml_fill(s)
                    kw.update(signal=self.ml_signal(s), signal_inputs={"refit": self.refit, "train": {self.dk: ds}, "backfill_of": x["config"]})
                w = wins[model]
                api.run(s, ds, ex, self.store, w["from"], w["to"], **kw)
                done += 1
            except GovernanceError:
                raise
            except Exception as e:                                            # noqa: BLE001
                failed.append({"config": x["config"], "error": f"{type(e).__name__}: {str(e)[:200]}"})
            if done and done % 50 == 0:
                self.log(f"backfill {self.bar}: {done} of {len(todo)}")
        kb.sync(k.get("sources", []), k.get("pilots", []))
        out = {"bar": self.bar, "earlier_strategies": len(todo), "run_on_the_development_window": done, "skipped": skipped,
               "failed": len(failed), "failures": failed[:20]}
        self.log(f"backfill: {json.dumps(out)[:2000]}")
        return out


    # ---- after the campaign: the analyst
    def analyst(self) -> dict | None:
        """After each campaign an analyst model reads the knowledge base on the development window (this campaign
        included) and writes notes for the next one (kb.analyst: false turns it off; kb.analyst_model picks the model,
        else the config's model). The notes are scoped to the development window, so only a reader that may see it
        gets them."""
        k = self.cfg.get("kb") or {}
        if not k or k.get("analyst") is False:
            return None
        from kb import KB, View, windows_for
        from kb.analyst import analyze
        model = k.get("analyst_model") or self.cfg.get("model")
        if not model:
            return None
        out = None
        tried = {self.bar_of.get(r["n"]) for r in self.rows if r.get("status") == "ok"}
        for bar in [b for b in self.bars if b in tried or len(self.bars) == 1]:   # one note per timeframe this campaign tried
            self.use(bar)
            try:
                kb = self.kb or KB(k["path"]); kb.sync(k.get("sources", []), k.get("pilots", []))
                vis, judge = windows_for(self.tcfg, [self.T[b]["cfg"] for b in self.bars])
                r = analyze(View(kb, vis, judge, sources=k.get("read_sources", ["research"]), bar=bar), dict(model, key_file=model.get("key_file") or (self.cfg.get("model") or {}).get("key_file")),
                            self.campaign)
                with open(self.p_calls, "a") as f:
                    f.write(json.dumps({"n": None, "attempt": 0, "role": "analyst", "purpose": "analyst" if len(self.bars) == 1 else f"analyst {bar}", "cost": r.get("cost")}, default=str) + "\n")
                self.spent += float(r.get("cost") or 0.0)
                self.log(f"analyst {bar}: notes {r.get('insight')} written (${(r.get('cost') or 0):.2f})")
                out = r
            except Exception as e:                                            # noqa: BLE001  (the campaign's results stand without notes)
                self.log(f"analyst {bar} failed: {type(e).__name__}: {str(e)[:300]}")
        return out
