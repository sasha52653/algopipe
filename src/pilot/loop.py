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

VISIBLE = ("n", "status", "error", "strategy", "dev", "by_year", "alarms", "nearest", "stage", "member")     # all a proposer ever sees of a row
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


def scheme(cfg: dict) -> dict:
    """The one frozen scheme every gated strategy is validated with. The development window is the search window (one
    candidate: the strategy as written), so it is not a pass window and the recorded development run does not make
    the validation 'unfrozen'."""
    return {"schema": "validation/1", "name": f"{cfg['name']}: develop on {cfg['dev']['data']}, confirm on {', '.join(c['name'] for c in cfg['confirm'])}",
            "split": {"type": "dev_confirm", "dev": dict(cfg["dev"]), "confirm": [dict(c) for c in cfg["confirm"]]},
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
        self.gate = rules.parse(cfg["gate"]); rules.parse(cfg["pass"])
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
        self.prior_daily, self.prior_meta = pd.DataFrame(), pd.DataFrame()   # earlier campaigns' strategies on the same window (knowledge base)
        self.kb = None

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
        view = View(self.kb, vis, judge, sources=k.get("read_sources", ["research"]), exclude_campaigns=[self.campaign])
        if hasattr(self.proposer, "knowledge"):
            self.proposer.knowledge = view.digest(int(k.get("digest_chars", 12000)), self.idea_corr)
        dev = [{"venue": v, "from": self.cfg["dev"]["from"], "to": self.cfg["dev"]["to"]} for v in api.venues(self.datas[self.dk])]
        self.prior_daily, self.prior_meta = view.prior(dev)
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
        if s["signal"]["type"] not in SIGNALS:
            return f"signal type must be one of {', '.join(SIGNALS)}"
        if s["portfolio"]["type"] not in PORTFOLIOS:
            return f"portfolio type must be one of {', '.join(PORTFOLIOS)}"
        if set(s["universe"]) & {"include", "exclude", "sample"}:
            return "lists of instruments (include, exclude) and samples are not available: the strategy has to carry over to another exchange"
        cid = R.config_id(s, self.ex)
        if cid in self.configs:
            return f"this is identical to strategy #{self.configs[cid]}; propose a different one"
        d = self.cfg["dev"]
        try:
            out = api.run(s, self.datas[self.dk], self.ex, self.store, d["from"], d["to"], runs=self.runs, panel=self.sess.panel(self.dk), campaign=self.campaign)
        except GovernanceError:
            raise
        except Exception as e:                                                # noqa: BLE001
            return f"the backtest failed: {type(e).__name__}: {str(e)[:600]}"
        self.last = (s, out)
        return None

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
            fam, cid = R.family_id(s), R.config_id(s, self.ex)
            mb = out["ledger"].bars[out["ledger"].bars["phase"] == "measure"]
            row.update(status="ok", strategy=s, family=fam, config=cid, dev_run=out["run_id"],
                       dev={k: (round(out["metrics"][k], 4) if isinstance(out["metrics"].get(k), float) else out["metrics"].get(k)) for k in DEV_KEYS},
                       by_year=by_year(mb, s["bar"]), alarms=out["alarms"], gate=gate_ok(self.gate, out["metrics"]), eligible=False)
            self.configs[cid] = n
            dd = daily(mb); rel = self.related(dd)
            if rel:
                k = max(rel, key=rel.get); row["nearest"] = [self.label(k), rel[k]]
            same = {k: c for k, c in rel.items() if c >= self.idea_corr}
            row["same_idea"] = sorted(self.label(k) for k in same)
            row["_also"] = sorted({self.family_of(k) for k in same if self.family_of(k)})
            seen = sorted((k for k in same if self.judged(k)), key=lambda k: -same[k])
            if not row["gate"]:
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
            res = validate(row["strategy"], self.datas, self.ex, self.scheme, self.store, runs=self.runs, log=lambda m: self.log("  " + m),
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
        while stop is None:
            if len(self.rows) >= self.n_max:
                stop = f"proposal budget reached ({self.n_max})"; break
            if self.spent >= self.usd_max:
                stop = f"dollar budget reached (${self.spent:.2f} of ${self.usd_max:.2f})"; break
            self.step()
            tail = self.rows[-max_invalid_in_a_row:]
            if len(tail) == max_invalid_in_a_row and all(r["status"] == "invalid" for r in tail):
                stop = f"{max_invalid_in_a_row} invalid proposals in a row"
        self.log(f"stopped: {stop}")
        if self.kb is not None:                                              # this campaign joins the knowledge base
            self.kb.sync(self.cfg["kb"].get("sources", []), self.cfg["kb"].get("pilots", []))
        return {"stop": stop, "proposals": len(self.rows), "spent": round(self.spent, 4)}

    # ---- after the loop: every valid proposal on the confirmation windows (recorded; never shown to the proposer)
    def audit(self) -> list[dict]:
        """Development-to-confirmation decay needs confirmation results for strategies the gate stopped too. Each run is
        recorded, so these families count as seen on the confirmation windows from now on (a later validation of one
        of them is 'unfrozen', as it should be)."""
        path = os.path.join(self.out, "audit.jsonl")
        done = {json.loads(x)["n"] for x in open(path)} if os.path.exists(path) else set()
        out = []
        for r in self.rows:
            if r["status"] != "ok" or r.get("confirm") or r["n"] in done:
                continue
            res = {"n": r["n"], "windows": {}}
            for w in self.cfg["confirm"]:
                s = ST.load(apply_overrides(r["strategy"], {k: v for k, v in (w.get("overrides") or {}).items() if not k.startswith("execution.")}))
                try:
                    o = api.run(s, self.datas[w["data"]], self.ex, self.store, w["from"], w["to"], runs=self.runs, panel=self.sess.panel(w["data"]),
                                campaign=self.campaign)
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
