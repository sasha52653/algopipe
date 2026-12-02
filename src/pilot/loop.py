"""The pilot loop. One proposer (a model, or the random baseline) writes strategies one at a time.

  1. each strategy is run on the development window: a recorded trial of the campaign; its results are shown to the
     proposer in the next prompt
  2. one that passes the gate (a rule on its development metrics) goes, once per family, to a frozen validation on the
     confirmation windows (bt validate, dev_confirm scheme, robustness variants, deflated Sharpe at the planned number
     of trials); what happens there is never shown to the proposer
  3. every model call and every proposal is logged (calls.jsonl, proposals.jsonl) and a run can be resumed

The holdout after the confirmation windows must be reserved in the vault before anything runs; no window may reach it.
"""
from __future__ import annotations
import copy, json, os, time
import numpy as np, pandas as pd
from bt.data.store import Store
from bt import api, registry as R, strategy as ST, execution as EX
from bt.validation import Session, validate, apply_overrides, daily, rules, governance as GV
from bt.registry import GovernanceError
from bt.util import to_ns, BAR_NS

VISIBLE = ("n", "status", "error", "strategy", "dev", "by_year", "alarms", "nearest", "stage", "member", "second")     # all a proposer ever sees of a row
DEV_KEYS = ("net", "sharpe", "sharpe_daily", "maxdd", "cost", "funding", "gross", "turn_day", "gross_exposure", "worst_day", "beta_btc", "alpha", "alpha_t", "years")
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
    for k in ("store", "runs", "out"):
        cfg[k] = os.path.abspath(os.path.expanduser(cfg[k]))
    return cfg


def dev_parts(cfg: dict, frm: str | None = None) -> list[dict]:
    """The development window as run: one part without dev.split; with it, the first part (results shown in full) and
    the second (shown only as passed or not passed: a gate the proposers cannot tune to). Windows are [from, to)."""
    d = cfg["dev"]; frm = frm or d["from"]; sp = d.get("split")
    if not sp:
        return [{"part": "dev", "from": frm, "to": d["to"]}]
    if not to_ns(frm) < to_ns(sp["at"]) < to_ns(d["to"]):
        raise ValueError(f"dev.split.at {sp['at']} must lie inside the development window ({frm} .. {d['to']})")
    return [{"part": "first", "from": frm, "to": sp["at"]}, {"part": "second", "from": sp["at"], "to": d["to"]}]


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
    dev_parts(cfg, r["from"])                                                  # the split lies inside the model strategies' window too
    sc["name"] += " (model strategies)"
    return sc


def scheme(cfg: dict) -> dict:
    """The one frozen scheme every gated strategy is validated with. The development window is the search window (one
    candidate: the strategy as written), so it is not a pass window and the recorded development run does not make
    the validation 'unfrozen'. With dev.split the search window is the first part, where the trials' results are
    measured and shown (the deflated Sharpe's variance comes from those trials)."""
    d = cfg["dev"]; first = dev_parts(cfg)[0]
    return {"schema": "validation/1", "name": f"{cfg['name']}: develop on {d['data']}, confirm on {', '.join(c['name'] for c in cfg['confirm'])}",
            "split": {"type": "dev_confirm", "dev": {"data": d["data"], "from": first["from"], "to": first["to"]}, "confirm": [dict(c) for c in cfg["confirm"]]},
            "search": {"on": "dev", "list": [{}], "select": {"maximize": "sharpe"}},
            "robustness": cfg.get("robustness", []), "pass": cfg["pass"]}


def check_holdout(cfg: dict) -> list[dict]:
    """The vault holds an open-ended reservation from the holdout start for every venue, and no window or data spec
    reaches past that start."""
    h = cfg["holdout"]; t = to_ns(h["from"]); v = GV.Vault(cfg["runs"]).list(); found = []
    for venue in h["venues"]:
        r = next((r for r in v["reserved"] if r["venue"] == venue and r["t0"] <= t and r["t1"] is None), None)
        if r is None:
            raise GovernanceError(f"no open-ended holdout reserved for {venue} from {h['from']} or earlier in {cfg['runs']}: "
                                  f"bt vault reserve --venue {venue} --from '{h['from']}' --runs {cfg['runs']}")
        found.append(r)
    for w in [cfg["dev"]] + cfg["confirm"]:
        if not w.get("to") or to_ns(w["to"]) > t:
            raise ValueError(f"window {w.get('name', 'dev')} must end by the holdout start {h['from']}")
    for k, d in cfg["data"].items():
        if not d.get("to") or to_ns(d["to"]) > t:
            raise ValueError(f"data spec {k} must end by the holdout start {h['from']}")
    return found


def by_year(bars: pd.DataFrame, bar: str) -> dict:
    """Net return per calendar year, % per year (annualized within the year), from measured ledger rows."""
    ann = 86400 * 10**9 // BAR_NS[bar] * 365
    yr = pd.to_datetime(bars["time"].to_numpy() - 1, utc=True).year
    g = bars["net"].groupby(yr)
    return {str(y): round(float(s.sum() / (len(s) / ann) * 100), 1) for y, s in g}


def gate_ok(tree, m: dict) -> bool:
    try:
        return bool(rules.evaluate(tree, {"windows": {}, "groups": {}}, m))
    except rules.RuleError:
        return False


def summarize(res: dict) -> dict:
    """The parts of a validation result the report uses (kept out of every prompt)."""
    pick = lambda m: {k: m.get(k) for k in ("net", "sharpe", "sharpe_daily", "maxdd", "cost", "funding", "turn_day", "beta_btc", "top_instrument_share", "top_month_share")}
    return {"run_id": res.get("run_id"), "verdict": res.get("verdict"), "reasons": res.get("reasons"), "pass_value": (res.get("pass") or {}).get("value"),
            "windows": {w["name"]: pick(w["metrics"]) for w in res.get("windows", [])},
            "robustness": {k: [{"window": r["window"], **pick(r["metrics"])} for r in v] for k, v in (res.get("robustness") or {}).items() if "bootstrap" not in k},
            "dsr": res.get("deflated_sharpe"), "trials": res.get("trials"), "dev_code": res.get("dev"), "alarms": res.get("alarms")}


def visible(row: dict) -> dict:
    return {k: row[k] for k in VISIBLE if k in row}


class Pilot:
    def __init__(self, cfg: dict, proposer, log=print):
        self.cfg, self.proposer, self.log = cfg, proposer, log
        os.environ["BT_GOVERNANCE"] = cfg["runs"]             # registry, frozen specs and vault: the config's folder, nothing else
        self.store = Store(cfg["store"]); self.runs = cfg["runs"]; self.out = cfg["out"]
        os.makedirs(self.out, exist_ok=True)
        self.ex = EX.load(cfg["execution"]); self.datas = cfg["data"]
        self.dk = cfg["dev"]["data"]; self.scheme = scheme(cfg)
        self.ml = cfg.get("ml"); self.refit = ml_refit(cfg); self.scheme_ml = scheme_ml(cfg)
        self.jobs = None
        if self.ml and self.ml.get("compute"):                                # training jobs on the VPS and RunPod
            from .jobs import Runner
            self.jobs = Runner.from_config(self.store, self.datas, self.ml["compute"], lambda m: self.log(m))
        self.signals = SIGNALS + (("model",) if self.ml else ())
        self.gate = rules.parse(cfg["gate"]); rules.parse(cfg["pass"])
        self.parts = dev_parts(cfg); sp = cfg["dev"].get("split")
        self.gate2 = rules.parse(sp.get("gate", cfg["gate"])) if sp else None    # the second part's gate (shown as passed or not)
        self.n_max = int(cfg["budget"]["proposals"]); self.usd_max = float(cfg["budget"]["usd"])
        self.campaign = cfg["campaign"]
        self.sess = Session(self.store, self.datas, lambda m: self.log("  " + m))
        self.p_rows = os.path.join(self.out, "proposals.jsonl"); self.p_calls = os.path.join(self.out, "calls.jsonl")
        self.rows = [json.loads(x) for x in open(self.p_rows)] if os.path.exists(self.p_rows) else []
        self.spent = sum(json.loads(x).get("cost") or 0.0 for x in open(self.p_calls)) if os.path.exists(self.p_calls) else 0.0
        self.confirmed = {r["family"] for r in self.rows if r.get("confirm")}
        self.confirmed_n = {r["n"] for r in self.rows if r.get("confirm")}
        self.configs = {r["config"]: r["n"] for r in self.rows if r.get("config")}
        self.idea_corr = float(cfg.get("same_idea_corr", 0.7))           # development daily returns this correlated = the same idea
        self.p_daily = os.path.join(self.out, "dev_daily.parquet")
        self.daily = pd.read_parquet(self.p_daily) if os.path.exists(self.p_daily) else pd.DataFrame()
        self.daily = self.daily[[c for c in self.daily.columns if int(c) <= len(self.rows)]]   # a round stopped before its rows were saved
        self.prior_daily, self.prior_meta = pd.DataFrame(), pd.DataFrame()   # earlier campaigns' strategies on the same window (knowledge base)
        self.kb = self.view = None

    def related(self, d: pd.Series) -> dict:
        """Earlier strategies by correlation of development daily returns with d (at least 30 common days): this
        campaign's proposals as int numbers, earlier campaigns' strategies (from the knowledge base) as 'c:<config>'."""
        if d.std() == 0:
            return {}
        out = {}
        with np.errstate(invalid="ignore", divide="ignore"):              # a flat earlier strategy has no correlation
            for key, D in ((int, self.daily), (lambda c: "c:" + c, self.prior_daily)):
                for k in D.columns:
                    v = d.corr(D[k], min_periods=30)
                    if np.isfinite(v):
                        out[key(k)] = round(float(v), 3)
        return out

    def label(self, k) -> str:
        return f"#{k}" if isinstance(k, int) else str(self.prior_meta.loc[k[2:], "label"])

    def judged(self, k) -> bool:
        return k in self.confirmed_n if isinstance(k, int) else bool(self.prior_meta.loc[k[2:], "judged"])

    def family_of(self, k):
        return self.rows[k - 1].get("family") if isinstance(k, int) else self.prior_meta.loc[k[2:], "family"]

    def knowledge(self):
        """Sync the knowledge base, give the proposer the digest of earlier campaigns (only the visible windows), and load
        their strategies' development returns for the same-idea rule."""
        from kb import KB, View, windows_for
        k = self.cfg["kb"]; self.kb = KB(k["path"])
        r = self.kb.sync(k.get("sources", []), k.get("pilots", []))
        vis, judge = windows_for(self.cfg)
        view = self.view = View(self.kb, vis, judge, sources=k.get("read_sources", ["research"]), exclude_campaigns=[self.campaign])
        if hasattr(self.proposer, "knowledge"):
            self.proposer.knowledge = view.digest(int(k.get("digest_chars", 12000)), self.idea_corr)
        p0 = self.parts[0]
        dev = [{"venue": v, "from": p0["from"], "to": p0["to"]} for v in api.venues(self.datas[self.dk])]
        more = []
        if self.refit is not None:                                            # model strategies' development starts at the first refit
            pm = dev_parts(self.cfg, self.refit["from"])[0]
            more.append([{"venue": v, "from": pm["from"], "to": pm["to"]} for v in api.venues(self.datas[self.dk])])
        self.prior_daily, self.prior_meta = view.prior(dev, *more)
        self.log(f"knowledge base: {json.dumps(r)}; {len(self.prior_meta)} earlier strategies on the development window")

    # ---- one proposal
    def check(self, s):
        """None when the strategy is usable (and then its recorded development run is in self.last), else the reason,
        which the proposer gets back for one repair."""
        self.last = None
        if not isinstance(s, dict):
            return "the strategy must be a JSON object"
        try:
            s = ST.load(copy.deepcopy(s))
        except Exception as e:                                                # noqa: BLE001
            return f"the strategy file is invalid: {str(e)[:600]}"
        if s["bar"] != self.datas[self.dk]["bar"]:
            return f"bar must be {self.datas[self.dk]['bar']}"
        if s["signal"]["type"] not in self.signals:
            return f"signal type must be one of {', '.join(self.signals)}"
        if s["portfolio"]["type"] not in PORTFOLIOS:
            return f"portfolio type must be one of {', '.join(PORTFOLIOS)}"
        if set(s["universe"]) & {"include", "exclude", "sample"}:
            return "lists of instruments (include, exclude) and samples are not available: the strategy has to carry over to another exchange"
        if s["signal"]["type"] == "model":
            err = self.ml_check(s)
            if err:
                return err
            s = self.ml_fill(s)
        cid = R.config_id(s, self.ex)
        if cid in self.configs:
            return f"this is identical to strategy #{self.configs[cid]}; propose a different one"
        err = self.tradable(s)
        if err:
            return err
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
            outs = [api.run(s, self.datas[self.dk], self.ex, self.store, w["from"], w["to"], **kw)    # each part a recorded run; one trial (one config)
                    for w in dev_parts(self.cfg, self.refit["from"] if model else None)]
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            return f"the backtest failed: {type(e).__name__}: {str(e)[:600]}"
        self.last = (s, outs[0], outs[1] if len(outs) > 1 else None)
        return None

    def tradable(self, s: dict) -> str | None:
        """Whether the universe holds enough coins for the book (n_long + n_short, and at least min_names) on at least half
        of the bars of every confirmation window whose data differs from the development data, so a strategy that could
        hardly trade on another exchange is fixed before it uses a trial. It reads only how many coins pass the universe
        filters there (dollar volume, history, activity), never a return, and tells the author only "fewer than half"
        and the count on the last day before the window. None when it can trade; config tradable_check false turns the
        check off. In council-1 and council-ml-1, 25 of 130 strategies made exactly nothing on Hyperliquid."""
        if not self.cfg.get("tradable_check", True):
            return None
        from bt.strategy.build import universe_mask
        pf = s["portfolio"]; day = 86400 * 10**9
        need = max(int(pf.get("min_names", 15)), int(pf.get("n_long", 5)) + int(pf.get("n_short", 5))) if pf["type"] == "top_bottom" else 1
        for w in self.cfg["confirm"]:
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
        cols = (ms.get("features") or {}).get("columns")
        if not isinstance(cols, list) or not cols:
            return "model_spec.features.columns must be a non-empty list of [name, feature, params]"
        if len(cols) > ML_LIMITS["max_columns"]:
            return f"at most {ML_LIMITS['max_columns']} columns"
        names = set()
        for c in cols:
            if not (isinstance(c, list) and len(c) == 3 and isinstance(c[0], str) and isinstance(c[2], dict)):
                return f"column {c!r} must be [name, feature, params]"
            if c[0] in names:
                return f"column name {c[0]!r} is used twice"
            names.add(c[0])
            if c[1] == "expr":
                try:
                    E.parse(str(c[2].get("expr", "")))
                except Exception as e:                                        # noqa: BLE001
                    return f"column {c[0]}: the formula is invalid: {e}"
            elif c[1] not in FEATURES or c[1] in HIDDEN:
                return f"column {c[0]}: unknown feature {c[1]!r}"
        lab = ms.get("label") or {}
        if lab.get("name") not in LABELS_SHOWN or set(lab) - {"name", "bars", "vol_scaled", "clip"}:
            return f"label must be {{\"name\": {' | '.join(LABELS_SHOWN)}, \"bars\": H, \"vol_scaled\": true|false, \"clip\": c}}"
        lo, hi = ML_LIMITS["label_bars"]
        if not isinstance(lab.get("bars"), int) or not lo <= lab["bars"] <= hi:
            return f"label bars must be an integer in {lo}..{hi}"
        return None

    def ml_fill(self, s: dict) -> dict:
        """The harness's part of a model spec: training data (the development data only), seeds, subsampling."""
        s = copy.deepcopy(s); ms = s["signal"]["model_spec"]; ml = self.ml
        uni = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}
        s["signal"]["model_spec"] = {"type": ms.get("type", "lightgbm"), "params": ms.get("params") or {}, "features": {"columns": ms["features"]["columns"]},
                                     "label": ms["label"], "train": [{"data": self.dk, "universe": uni, "rows_to": self.cfg["dev"]["to"], "labels_to": self.cfg["dev"]["to"]}],
                                     "seeds": list(ml.get("seeds", [0, 1])), "subsample_every_bars": ml.get("subsample_every_bars"),
                                     "min_train_rows": int(ml.get("min_train_rows", 2000))}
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
            s, out, out2 = p["checked"] if p.get("checked") else self.last
            fam, cid = R.family_id(s), R.config_id(s, self.ex)
            mb = out["ledger"].bars[out["ledger"].bars["phase"] == "measure"]
            pick = lambda m: {k: (round(m[k], 4) if isinstance(m.get(k), float) else m.get(k)) for k in DEV_KEYS}
            row.update(status="ok", strategy=s, family=fam, config=cid, dev_run=out["run_id"], dev=pick(out["metrics"]),
                       by_year=by_year(mb, s["bar"]), alarms=out["alarms"], gate=gate_ok(self.gate, out["metrics"]), eligible=False)
            if out2 is not None:                                              # the second part: the proposers see only passed / not passed
                ok2 = gate_ok(self.gate2, out2["metrics"])
                row.update(dev_second=pick(out2["metrics"]), dev_second_run=out2["run_id"], gate_first=row["gate"], gate_second=ok2,
                           second="passed" if ok2 else "not passed", gate=row["gate"] and ok2)
            self.configs[cid] = n
            dd = daily(mb); rel = self.related(dd)
            if rel:
                k = max(rel, key=rel.get); row["nearest"] = [self.label(k), rel[k]]
            same = {k: c for k, c in rel.items() if c >= self.idea_corr}
            row["same_idea"] = sorted(self.label(k) for k in same)
            row["_also"] = sorted({self.family_of(k) for k in same if self.family_of(k)})
            seen = sorted((k for k in same if self.judged(k)), key=lambda k: -same[k])
            if not row["gate"] and row.get("gate_first"):
                row["stage"] = "development only (passed the gate on the first part, not on the second)"
            elif not row["gate"]:
                row["stage"] = "development only (did not pass the gate)"
            elif fam in self.confirmed:
                row["stage"] = "development only (an earlier strategy of this family already went to confirmation)"
            elif seen:
                row["stage"] = (f"development only (same idea as {self.label(seen[0])}: daily returns correlated {same[seen[0]]:.2f} on development; "
                                f"it already went to confirmation)")
            else:
                row["stage"] = "passed the gate"; row["eligible"] = True
            self.daily = pd.concat([self.daily, dd.rename(str(n)).to_frame()], axis=1)
            self.daily.to_parquet(self.p_daily)
        self.rows.append(row)
        return row

    def confirm(self, row: dict) -> dict:
        """The frozen validation of an eligible row (its result is kept out of every prompt)."""
        row["stage"] = "sent to confirmation (result not shown)"
        try:
            model = row["strategy"]["signal"]["type"] == "model"
            if model and getattr(self, "jobs", None) is not None:              # predictions for every window, on the VPS and RunPod
                self.jobs.ensure([(row["strategy"], w["data"], self.refit) for w in [self.cfg["dev"]] + self.cfg["confirm"]])
            res = validate(row["strategy"], self.datas, self.ex, self.scheme_ml if model else self.scheme, self.store, runs=self.runs, log=lambda m: self.log("  " + m),
                           campaign=self.campaign, session=self.sess, planned_trials=self.n_max, also_families=set(row.get("_also") or []))
            row["confirm"] = summarize(res)
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            row["confirm"] = {"verdict": "error", "reasons": [f"{type(e).__name__}: {str(e)[:600]}"]}
        self.confirmed.add(row["family"]); self.confirmed_n.add(row["n"])
        return row

    def save(self, row: dict, t0: float) -> dict:
        row["seconds"] = round(time.time() - t0, 1)
        with open(self.p_rows, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        d = row.get("dev") or {}
        self.log(f"#{row['n']} {row.get('member', row['status'])} {row['status'] if row.get('member') else ''}".rstrip()
                 + (f" dev net {d['net']:.1f}%/yr Sharpe {d['sharpe']:.2f} | {row['stage']}" if d else f": {str(row.get('error'))[:160]}")
                 + (f" -> {row['confirm']['verdict']}" if row.get("confirm") else "") + f" | ${self.spent:.2f} spent")
        return row

    def step(self) -> dict:
        t = time.time()
        p = self.proposer.propose([visible(r) for r in self.rows], self.check)
        row = self.evaluate(p)
        if row.get("eligible"):
            self.confirm(row)
        return self.save(row, t)

    def run(self, max_invalid_in_a_row: int = 5) -> dict:
        check_holdout(self.cfg)
        if self.cfg.get("kb"):
            self.knowledge()
        with open(os.path.join(self.out, "config.json"), "w") as f:
            json.dump({**self.cfg, "scheme": self.scheme, "proposer": getattr(self.proposer, "kind", None)}, f, indent=1, default=str)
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
        return {"stop": stop, "proposals": len(self.rows), "spent": round(self.spent, 4)}

    # ---- after the loop: every valid proposal on the confirmation windows (recorded; never shown to the proposer)
    def audit(self) -> list[dict]:
        """Development-to-confirmation decay needs confirmation results for strategies the gate stopped too. Each run is
        recorded, so these families count as seen on the confirmation windows from now on (a later validation of one
        of them is 'unfrozen', as it should be)."""
        try:
            return self._audit()
        finally:                                                              # a pod started for the audit's predictions is closed
            if getattr(self, "jobs", None) is not None:
                self.jobs.close()

    def _audit(self) -> list[dict]:
        path = os.path.join(self.out, "audit.jsonl")
        done = set()                                                          # strategies audited without an error (an error is tried again)
        for x in (open(path) if os.path.exists(path) else []):
            a = json.loads(x)
            if a["windows"] and not any("error" in v for v in a["windows"].values()):
                done.add(a["n"])
        out = []
        for r in self.rows:
            if r["status"] != "ok" or r.get("confirm") or r["n"] in done:
                continue
            res = {"n": r["n"], "windows": {}}
            model = r["strategy"]["signal"]["type"] == "model"
            if model and getattr(self, "jobs", None) is not None:
                self.jobs.ensure([(r["strategy"], w["data"], self.refit) for w in self.cfg["confirm"]])
            for w in self.cfg["confirm"]:
                s = ST.load(apply_overrides(r["strategy"], {k: v for k, v in (w.get("overrides") or {}).items() if not k.startswith("execution.")}))
                try:
                    kw = {}
                    if model:                                                 # the walk-forward model, trained on the development data only
                        kw = dict(signal=self.sess.model_signal(s, w["data"], self.refit),
                                  signal_inputs={"refit": self.refit, "train": {self.dk: self.datas[self.dk]}})
                    o = api.run(s, self.datas[w["data"]], self.ex, self.store, w["from"], w["to"], runs=self.runs, panel=self.sess.panel(w["data"]),
                                campaign=self.campaign, **kw)
                    res["windows"][w["name"]] = {k: o["metrics"].get(k) for k in ("net", "sharpe", "sharpe_daily", "maxdd", "cost", "funding", "turn_day")}
                except GovernanceError:
                    raise
                except Exception as e:                                        # noqa: BLE001
                    res["windows"][w["name"]] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            with open(path, "a") as f:
                f.write(json.dumps(res, default=float) + "\n")
            out.append(res)
            self.log(f"audit #{r['n']}: " + ", ".join(f"{k} {v.get('net', float('nan')):.1f}%/yr" for k, v in res["windows"].items() if "net" in v))
        return out

    # ---- with dev.split: earlier knowledge on the first part
    def backfill(self) -> dict:
        """Earlier campaigns ran their strategies on the whole development window, which a split config's proposers may
        not see (it holds the second part). Run each of them on the first part too: a recorded run under its own
        campaign, with the data and execution it was run with (the same configuration: no new trial), so the knowledge
        base digest and the same-idea rule keep the earlier knowledge, measured on the first part only."""
        from kb import KB
        if not self.cfg["dev"].get("split") or not self.cfg.get("kb"):
            raise ValueError("backfill needs dev.split and a kb block")
        k = self.cfg["kb"]; kb = KB(k["path"]); kb.sync(k.get("sources", []), k.get("pilots", []))
        srcs = k.get("read_sources", ["research"])
        res = kb.q(f"SELECT * FROM results WHERE kind='run' AND is_test=0 AND source IN ({','.join('?' * len(srcs))}) ORDER BY id", srcs)
        venues = api.venues(self.datas[self.dk]); d = self.cfg["dev"]; at = to_ns(d["split"]["at"])
        same_v = lambda vs: sorted(str(vs).split(",")) == sorted(venues)
        whole = lambda vs, a, b: same_v(vs) and a < at < b and b <= to_ns(d["to"]) + 10 * 86400 * 10**9
        first = {c for c, vs, a, b in zip(res["config"], res["venues"], res["t0"], res["t1"]) if same_v(vs) and b <= at}
        todo = res[[whole(vs, a, b) and c not in first for c, vs, a, b in zip(res["config"], res["venues"], res["t0"], res["t1"])]]
        todo = todo.drop_duplicates("config", keep="last")
        reg = R.Registry(self.runs); dirs = {x["run_id"]: x.get("run_dir") for x in reg.lines() if x.get("kind") == "run"}
        sessions, done, failed = {}, 0, []
        for _, x in todo.iterrows():
            try:
                man = json.load(open(os.path.join(dirs[x["run_id"]], "manifest.json")))
                inp = man["inputs"]; s, ds, ex = inp["strategy"], inp["data"], inp["execution"]
                si = inp.get("signal_inputs") or {}
                tr = si.get("train") or {}
                dk = next((k for k, v in tr.items() if v == ds), "d")        # the data key the model was run on: the prediction cache key holds it
                datas = {**tr, dk: ds}
                key = json.dumps(datas, sort_keys=True)
                if key not in sessions:
                    sessions[key] = Session(self.store, datas, lambda m: self.log("  " + m))
                    for o in list(sessions.values()):                         # one panel per data spec
                        for a, sa in datas.items():
                            for b, sb in o.datas.items():
                                if sa == sb and b in o.panels and a not in sessions[key].panels:
                                    sessions[key].panels[a] = o.panels[b]
                se = sessions[key]; kw = {}
                frm = inp["window"]["from"]
                if s["signal"]["type"] == "model":
                    kw = dict(signal=se.model_signal(s, dk, si["refit"]), signal_inputs=si)
                api.run(s, ds, ex, self.store, frm, d["split"]["at"], runs=self.runs, panel=se.panel(dk), campaign=x["campaign"], **kw)
                done += 1
            except GovernanceError:
                raise
            except Exception as e:                                            # noqa: BLE001
                failed.append({"config": x["config"], "error": f"{type(e).__name__}: {str(e)[:200]}"})
            if done and done % 50 == 0:
                self.log(f"backfill: {done} of {len(todo)}")
        kb.sync(k.get("sources", []), k.get("pilots", []))
        out = {"earlier_strategies": len(todo), "run_on_first_part": done, "failed": failed}
        self.log(f"backfill: {json.dumps(out)[:2000]}")
        return out
