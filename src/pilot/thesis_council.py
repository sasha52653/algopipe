"""The thesis council: the research council's mechanism-first mode. Each round:

  1. the lead reads the registry of theses (every campaign's, so the bar keeps rising), the map of mechanism classes,
     the data wishlist and earlier hand research, and gives each economist a task (a class of mechanism to explore,
     or one revision of a failed thesis);
  2. each economist states a thesis: mechanism, who loses, why it persists, the events as a formula, direction,
     horizon and side predictions - all before any data is seen; or asks for data the language does not have;
  3. the skeptic reads each thesis before it is tested: it can add one control prediction (the confound it worries
     about) or reject a thesis that is no mechanism, cannot fail, or repeats one in the registry;
  4. the event study runs on the development window and the verdict is mechanical (thesis.verdict, with a t bar
     that rises with the number of theses tested);
  5. a thesis that passes development is confirmed once on the validation windows (a thesis family - a thesis and its
     one revision - is confirmed at most once); the council sees only "confirmed" or "not confirmed";
  6. a confirmed thesis goes to the engineer, who writes strategies that trade it (up to three attempts); those run
     through the pilot like any proposal: development gate, same-idea rule, validation, paper trading.

Caveat (written into the brief): a strategy built on a confirmed thesis is validated on the same window that confirmed
the thesis, so that validation is not independent of it; paper trading is the out-of-sample test."""
from __future__ import annotations
import concurrent.futures as cf, json, os, re, time
from . import proposers as PR
from . import thesis as TH
from .council import Council, _obj, advance_round
from .llm import Client
from .loop import Pilot, visible, system_for, timeframe_lines, dev_window
from .data_requests import DataDesk, STEWARD, expand
from . import data_drafts as DR

from bt.data.connectors import CONNECTORS as _CONN
CONNECTORS_NAMES = set(_CONN)
DAY_NS_BPD = {"4h": 6, "1h": 24, "1d": 1}

ROLE = {
    "economist": "YOUR ROLE: economist. Look for forced or constrained traders: who must buy or sell regardless of price "
                 "(liquidations, deleveraging, unlocks and vesting, rebalancing, hedging demand), and when.",
    "behaviouralist": "YOUR ROLE: behavioural economist. Look for systematic errors of a class of traders: crowding, "
                      "lottery preference, attention after big moves or listings, anchoring, under-reaction to slow news.",
    "microstructure": "YOUR ROLE: market-structure economist. Look for effects of the venue's mechanics: funding and basis, "
                      "settlement and funding times, cross-venue gaps, thin books and market-maker inventory, open interest flows.",
}

FORMAT = """THESIS (JSON). State the mechanism before you see any data; the event study then tests it as you wrote it.
{{"thesis": {{
  "name": "<short name>",
  "class": "<one of: {classes}>",
  "mechanism": "<who is forced or biased into trading, and why that moves the price in the predicted direction>",
  "losers": "<who pays for the effect>",
  "persistence": "<why arbitrageurs have not removed it: capital, risk, attention, constraints>",
  "bar": "<timeframe>",
  "universe": {{<filters as in a strategy, e.g. "min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 60>}},
  "event": "<formula: true at the bars where the mechanism is at work for a coin>",
  "direction": "up" | "down",          <- the coin's return relative to the market after the event
  "horizon": <primary horizon in bars>, "horizons": [<up to 5 more, for the profile>],
  "delay": <bars from the event bar's close to entry, default 1>, "cooldown": <bars before the same coin can have another event, default the horizon>,
  "predictions": [<1 to 4 side predictions that follow from the mechanism and could fail>],
  "revises": "<a thesis id, only when your task is a revision>"}},
 "data_needed": {{"what": "<the measurement>", "frequency": "<hourly, daily...>", "venues": ["hyperliquid"|"binance"|...], "why": "<which mechanism it would test>"}}}}
data_needed is optional: a request to the data desk for data the council does not have (see DATA below). If the mechanism
you want cannot be tested with the data at hand, you may answer with "thesis": null and only the data request; a
steward reads the requests every few rounds and fetches data through vetted connectors, defines named formulas from data
already held (call them as d_<name>()), or has a connector written for a new source.
Side predictions (each must follow from the mechanism, not from hope):
  {{"kind": "control", "event": "<formula>", "expect": "weaker"|"none", "why": "..."}}  similar bars without the mechanism
  {{"kind": "dose", "by": "<formula>", "expect": "higher"|"lower", "why": "..."}}       the effect grows with this quantity (top vs bottom third of events)
  {{"kind": "subset", "when": "<formula>", "expect": "holds"|"absent", "why": "..."}}  where the effect must hold, or must vanish
  {{"kind": "stable", "why": "..."}}                                                    the effect has the predicted sign in at least two thirds of the years

How the study measures: simple returns from entry to entry + h (a short loses the full rise), minus the equal-weight universe
over the same bars, signed by the direction, plus the funding the traded side earns, minus a round trip of cost for the
coin and half one for the hedge; t-statistics clustered by day (or by the horizon when longer), median, 5th percentile, and the share
of the five best coins. A thesis passes development when: the net mean has the predicted sign with t at or above the
current bar (shown below; it rises as the campaign tests more theses), at least {min_events} events, the median event
wins, the result is still positive without the five best coins and those coins carry at most half of it, and at least
half of the testable side predictions hold. Then it is confirmed once on later data (passed or not, nothing more).
An event that fires on most bars is no event: the mechanism should pick out unusual moments."""

LEAD = """You lead a research council that looks for economic mechanisms behind returns on crypto perpetual futures,
mechanism first: a thesis must say who is forced or biased into trading, who pays and why it persists, and is then
tested as an event study (see the format). Members: {members}.

Each round, give each economist one task: a class of mechanism and a concrete angle to explore (who is forced, when,
what data marks it), or one revision of a thesis that failed development (each thesis gets at most one revision, which
must name it in "revises"; a thesis that passed development and was not confirmed is closed). Steer by:
- spread the work over the classes of mechanism; give at least one task each round in a class with few theses;
- read the failures: a wrong sign or a failed control is evidence about the mechanism, not noise to tune away;
- prefer mechanisms with a clear forced trader over patterns; a rising t bar makes many weak theses costly;
- use the data the language has; for data it lacks an economist files a request to the data desk (see DATA); data being
  fetched arrives in a later round, and a mechanism waiting on it can be explored when it does.

Answer with one JSON object:
{{"notes": "<what the round taught, 1-3 sentences>", "next": {{{roles}}}}}"""

SKEPTIC = """You are the council's skeptic. Before a thesis is tested you read it and decide:
- "test": it states a mechanism with a forced or biased trader, its event formula marks that mechanism, it can fail;
  you may add ONE control prediction that tests the most likely confound (e.g. the same price move without the claimed
  cause, or the market-wide version of a coin-level effect), in the side-prediction format;
- "reject": it is a pattern with no mechanism, its predictions cannot fail, its event fires on most bars, or it repeats
  a thesis in the registry (same mechanism and nearly the same events) without being a declared revision.
Reject sparingly: an unusual mechanism that is testable deserves its test.
Answer with one JSON object: {"decision": "test"|"reject", "reason": "<one or two sentences>", "control": {<prediction>} | null}"""

ENGINEER = """YOUR ROLE: engineer. The thesis below passed its development event study and was confirmed on later data.
Write a strategy that trades its mechanism: positions where its events fire, in its direction, held about its
horizon, market exposure hedged (a basket with a factor hedge, or a cross-sectional book on a score built from the event
condition), sized and guarded against the tails the event study showed (squeezes, single-coin concentration). Keep
it close to the thesis: the same events, direction and horizon, not a new idea."""

REPAIR_TH = """The thesis below was rejected by the checker. Fix only what the error requires and keep the mechanism.
Answer with one JSON object in the same format: {"thesis": {...}}"""


def formula_reference(cfg: dict) -> str:
    """The language part of the strategy reference (universe filters, formulas, features) for the campaign's timeframes."""
    s = system_for(cfg)
    a = s.find("Universe filters"); b = s.find("Portfolio (positions")
    return s[a:b].strip() if a >= 0 and b > a else s


class ThesisCouncil(Council):
    kind = "thesis-council"

    def __init__(self, pilot: Pilot, spec: dict, brief: str, key_file: str | None = None):
        self.P, self.spec, self.brief = pilot, spec, brief
        mk = lambda m: Client(dict(m, key_file=m.get("key_file") or key_file))
        self.lead, self.lead_id = mk(spec["orchestrator"]), spec["orchestrator"]["id"]
        self.members = {m["role"]: {"client": mk(m), "id": m["id"], "blocking": True} for m in spec["members"]}
        self.skeptic = mk(spec["skeptic"]) if spec.get("skeptic") else None
        self.engineer = mk(spec["engineer"]); self.engineer_id = spec["engineer"]["id"]
        self.repairer = mk(spec["repairer"]) if spec.get("repairer") else None
        self.system = system_for(pilot.cfg); self.knowledge = ""; self.reference = ""; self.pending = {}
        self.pool = cf.ThreadPoolExecutor(max_workers=8)
        self.max_build = int(spec.get("build_attempts", 3)); self.build_per_round = int(spec.get("build_per_round", 2))
        self.bars = {b: {"max_horizon": int((spec.get("max_horizon") or {}).get(b, 60))} for b in pilot.bars}
        self.thesis_system = FORMAT.format(classes=", ".join(TH.CLASSES), min_events=TH.MIN_EVENTS) + "\n\n" + (
            "TIMEFRAMES:\n" + "\n".join(f"- {b}: {d}" for b, d in timeframe_lines(pilot.cfg).items()) + "\n\n") + formula_reference(pilot.cfg)
        reg = spec.get("registry") or os.path.join(pilot.out, "theses.jsonl")
        self.p_reg = os.path.expanduser(reg); os.makedirs(os.path.dirname(self.p_reg) or ".", exist_ok=True)
        self.p_wish = os.path.join(pilot.out, "wishlist.jsonl"); self.p_rounds = os.path.join(pilot.out, "thesis_rounds.jsonl")
        self.p_hidden = os.path.join(pilot.out, "theses_confirm.jsonl")         # confirmation results: never in a prompt
        self.reg = [json.loads(x) for x in open(self.p_reg)] if os.path.exists(self.p_reg) else []
        self.prior = open(os.path.expanduser(spec["prior_notes"])).read().strip() if spec.get("prior_notes") else ""
        past = [json.loads(x) for x in open(self.p_rounds)] if os.path.exists(self.p_rounds) else []
        self.round = max((x.get("round", 0) for x in past), default=0)
        last = past[-1].get("next") if past else None
        self.plan = last if isinstance(last, dict) else {}
        self.studies, self._events = {}, {}
        dd = spec.get("data_desk")
        self.desk = DataDesk(dd["dir"], pilot.store, pilot.campaign, dd.get("usd_max", 200.0), pilot.log) if dd else None
        self.steward = mk(spec["steward"]) if spec.get("steward") and dd else None
        self.data_engineer = mk(spec["data_engineer"]) if spec.get("data_engineer") and dd else None
        self.steward_every = int((dd or {}).get("steward_every", 3))
        if self.desk:
            TH.DERIVED.clear(); TH.DERIVED.update(self.desk.derived())
            moved = self.desk.apply_arrivals(pilot.datas)                      # tables that arrived in earlier campaigns
            if moved:
                pilot.log(f"data desk: earlier arrivals applied to {moved}")
        pilot.proposer = self

    # ---------------------------------------------------------------- the registry
    def save_entry(self, e: dict):
        self.reg = [x for x in self.reg if x["id"] != e["id"]] + [e]
        tmp = self.p_reg + ".tmp"
        with open(tmp, "w") as f:
            for x in self.reg:
                f.write(json.dumps(x, default=str) + "\n")
        os.replace(tmp, self.p_reg)

    def n_tested(self, th: dict | None = None) -> int:
        """Theses tested so far; for a thesis, those tested on its data sources (the most-tested of them), so each new
        dataset starts at the bottom of the bar."""
        tested = [x for x in self.reg if x.get("dev") and x.get("thesis")]
        if th is None:
            return len(tested)
        mine = TH.sources(th)
        return max(sum(1 for x in tested if s in TH.sources(x["thesis"])) for s in mine)

    def bars_text(self) -> str:
        """The current t bar per data source."""
        tested = [x for x in self.reg if x.get("dev") and x.get("thesis")]
        srcs = ["base"] + list(TH.SOURCES) + sorted({s for x in tested for s in TH.sources(x["thesis"]) if s.startswith("ext:")})
        cnt = {s: sum(1 for x in tested if s in TH.sources(x["thesis"])) for s in srcs}
        return ("THE CURRENT t BAR, by the data a thesis reads (it rises with the theses already tested on that data; a thesis "
                "reading several sources takes the highest): " + ", ".join(f"{s} {TH.t_required(n)} ({n} tested)" for s, n in cnt.items())
                + ". A thesis that misses only the t bar, with t >= 2 and every other check passed, is a near miss and goes to its one confirmation.")

    def pending_confirmation(self, e: dict) -> bool:
        """Passed development or missed only the t bar, and its family has not had its one confirmation."""
        d = e.get("dev")
        if not d or e.get("confirmed") is not None:
            return False
        v = d["verdict"]
        ok = v["pass"] or v.get("near_miss") or TH.near_miss(v, d["primary"])
        return bool(ok) and not any(x.get("confirmed") is not None for x in self.family_entries(e["family"]))

    def family_entries(self, fam: str) -> list:
        return [x for x in self.reg if x.get("family") == fam]

    def status(self, e: dict) -> str:
        if e.get("request_only"):
            return f"data request {e['request_only']} only"
        if e.get("error"):
            return "invalid"
        if e.get("rejected"):
            return "rejected by the skeptic"
        if not e.get("dev"):
            return "untested"
        v = e["dev"]["verdict"]; nm = v.get("near_miss") or TH.near_miss(v, e["dev"]["primary"])
        if not v["pass"] and not nm:
            return "failed development"
        c = e.get("confirmed"); w = "passed development" if v["pass"] else "near miss (only the t bar)"
        return f"{w}, awaiting confirmation" if c is None else (f"{w}, CONFIRMED" if c else f"{w}, not confirmed (closed)")

    def registry_text(self, limit: int = 40) -> str:
        if not self.reg:
            return "(no theses yet)"
        L = []
        for e in self.reg[-limit:]:
            t = e.get("thesis") or {}
            head = (f"{e['id']} [{t.get('class')}, {t.get('bar')}] {t.get('name')}" + (f" (revises {t['revises']})" if t.get("revises") else "")
                    + f" - {self.status(e)}")
            if t.get("event"):
                head += f"\n   event: {t['event']} | {t.get('direction')} over {t.get('horizon')} bars"
            if e.get("dev"):
                head += "\n   development: " + TH.summary(e["dev"])
            if e.get("also"):
                head += "\n   same period, other data: " + TH.summary(e["also"]).split(" | predictions")[0]
            if e.get("rejected"):
                head += f"\n   skeptic: {e['rejected']}"
            if e.get("error"):
                head += f"\n   error: {e['error'][:200]}"
            if e.get("strategies"):
                head += f"\n   strategies built: {', '.join('#' + str(n) for n in e['strategies'])}"
            L.append(head)
        return "\n".join(L)

    def class_map(self) -> str:
        cnt = {c: [0, 0, 0] for c in TH.CLASSES}
        for e in self.reg:
            c = (e.get("thesis") or {}).get("class")
            if c in cnt and e.get("dev"):
                cnt[c][0] += 1; cnt[c][1] += bool(e["dev"]["verdict"]["pass"]); cnt[c][2] += bool(e.get("confirmed"))
        return "\n".join(f"- {c}: {d} | tested {n[0]}, passed development {n[1]}, confirmed {n[2]}" for c, d in TH.CLASSES.items() for n in [cnt[c]])

    def tables_held(self) -> set:
        return {t for d in self.P.datas.values() for t in d.get("tables", [])}

    def wishlist_text(self) -> str:
        if self.desk:
            return ("DATA\nConnectors (vetted sources the steward can fetch):\n" + self.desk.catalog_text(self.tables_held())
                    + f"\nNamed formulas (call as d_<name>()):\n{self.desk.derived_text()}\nRequests to the data desk:\n{self.desk.requests_text()}\n"
                    + self.desk.budget_text())
        if not os.path.exists(self.p_wish):
            return ""
        w = [json.loads(x) for x in open(self.p_wish)][-15:]
        return "DATA WISHLIST (asked for by economists; not available yet)\n" + "\n".join(f"- {x['data']}" for x in w)

    # ---------------------------------------------------------------- studies
    def study(self, data_key: str) -> TH.Study:
        if data_key not in self.studies:
            from bt.api import DEFAULT_FACTOR
            from bt.execution import cost_rates
            P = self.P; ds = P.datas[data_key]; pn = P.sess.panel(data_key)
            fee, slip = cost_rates(P.ex, pn.main_view().instruments)
            self.studies[data_key] = TH.Study(pn, ds.get("factor") or DEFAULT_FACTOR[ds["venue"]], 2 * float((fee + slip).mean()))
        return self.studies[data_key]

    def event_set(self, e: dict) -> set:
        if e["id"] not in self._events:
            t = e["thesis"]; tc = self.P.T[t["bar"]]["cfg"]; w = dev_window(tc)
            s = self.study(tc["dev"]["data"])
            ii, jj = s.events(t["event"], s.cx(t["universe"]), w["from"], w["to"], t["cooldown"], t["delay"], max(t["horizons"]))
            self._events[e["id"]] = set(zip(ii.tolist(), jj.tolist()))
        return self._events[e["id"]]

    def duplicate(self, e: dict) -> str | None:
        """Same events (overlap of half or more) and direction as an earlier tested thesis, not declared as its revision."""
        t = e["thesis"]; mine = self.event_set(e)
        for x in self.reg:
            xt = x.get("thesis") or {}
            if x["id"] == e["id"] or not x.get("dev") or xt.get("bar") != t["bar"] or xt.get("direction") != t["direction"]:
                continue
            if t.get("revises") and x.get("family") == e["family"]:
                continue
            o = self.event_set(x)
            j = len(mine & o) / max(1, min(len(mine), len(o)))
            if j >= 0.5:
                return f"the same events as {x['id']} ({j:.0%} overlap) in the same direction"
        return None

    def test(self, e: dict) -> dict:
        """Development event study (and the same-period check on other data), then the verdict."""
        t = e["thesis"]; tc = self.P.T[t["bar"]]["cfg"]; w = dev_window(tc)
        dup = self.duplicate(e)
        if dup:
            e["error"] = f"not tested: {dup}"; return e
        e["dev"] = self.study(tc["dev"]["data"]).run(t, w["from"], w["to"], n_tested=self.n_tested(t))
        e["sources"] = TH.sources(t)
        for a in tc["dev"].get("also") or []:
            try:
                x = self.study(a["data"]).run(t, a.get("from", w["from"]), a.get("to", w["to"]), n_tested=self.n_tested(t))
                if x["events"]:                                                 # inputs that do not exist there give no events
                    e["also"] = x
            except Exception as ex:                                             # noqa: BLE001 - a robustness view, not the test
                e["also_error"] = f"{type(ex).__name__}: {str(ex)[:150]}"
            break
        return e

    def confirm(self, e: dict) -> dict:
        """One look at the validation windows: passed (each window: net mean > 0 with t >= 2, median > 0, positive
        without the five best coins, at least half the minimum events) or not. Details go to a file no prompt reads."""
        t = e["thesis"]; tc = self.P.T[t["bar"]]["cfg"]; ok, det = True, []
        for w in tc["validation"]["windows"]:
            r = self.study(w["data"]).run(t, w["from"], w["to"], n_tested=0); Pm = r["primary"]
            good = (Pm["n"] >= TH.MIN_EVENTS // 2 and Pm["mean"] > 0 and Pm["t"] >= 2.0 and (Pm["median"] or 0) > 0 and (Pm["mean_ex_top5"] or 0) > 0)
            ok &= good; det.append({"window": w.get("name"), "pass": good, "result": r})
        with open(self.p_hidden, "a") as f:
            f.write(json.dumps({"id": e["id"], "round": self.round, "windows": det}, default=str) + "\n")
        e["confirmed"] = bool(ok)
        if ok:
            e["build"] = {"attempts": 0, "done": False}
        return e

    # ---------------------------------------------------------------- members
    def propose(self, role: str, task: str) -> dict:
        user = (f"RESEARCH BRIEF\n{self.brief}\n\n" + (f"EARLIER HAND RESEARCH\n{self.prior}\n\n" if self.prior else "")
                + f"MECHANISM CLASSES (theses so far)\n{self.class_map()}\n\nTHE REGISTRY OF THESES (development results only)\n{self.registry_text()}\n\n"
                + f"{self.bars_text()}\n\n" + (self.wishlist_text() + "\n\n" if self.desk else "")
                + f"{ROLE.get(role, 'YOUR ROLE: economist.')}\n"
                + (f"THE LEAD'S TASK FOR YOU: {task}\n" if task else "") + "\nState one thesis.")
        return {"role": role, "task": task, "call": self.chat(self.members[role]["client"], role, "thesis", self.thesis_system, user)}

    def parse(self, a: dict, i: str) -> dict:
        """The answer's thesis, checked (with one repair); a registry entry."""
        calls = [a["call"]]; text = a["call"].get("text") or ""
        o = _obj(text); th = o.get("thesis"); err = a["call"].get("error")
        req = o.get("data_needed")
        if req and not self.desk:
            with open(self.p_wish, "a") as f:
                f.write(json.dumps({"round": self.round, "role": a["role"], "data": str(req)[:400]}) + "\n")
        if req and self.desk and th is None and not err:                       # a data request only
            rid = self.desk.file(req, {"round": self.round, "role": a["role"], "thesis": None})
            self.log_calls(calls)
            return {"id": i, "campaign": self.P.campaign, "round": self.round, "member": a["role"], "model": self.members[a["role"]]["id"], "task": a["task"], "thesis": None,
                    "request_only": rid, "cost": round(sum(c.get("cost") or 0 for c in calls), 5)}
        rev = None
        try:
            if err:
                raise TH.ThesisError(f"model call failed: {err}")
            th = TH.check(th, self.bars); err = rev = self.revision_error(th)
        except TH.ThesisError as ex:
            err = str(ex)
        if err and not rev and self.repairer is not None and text.strip() and not a["call"].get("error"):   # a format error, not a closed family
            c = self.chat(self.repairer, "repairer", "repair thesis", self.thesis_system, f"{REPAIR_TH}\n\nERROR: {err}\n\nTHE ANSWER:\n{text[:20000]}")
            calls.append(c)
            try:
                th = TH.check(_obj(c.get("text") or "").get("thesis"), self.bars); err = self.revision_error(th)
            except TH.ThesisError as ex:
                err = f"{err} (repair failed: {ex})"
        self.log_calls(calls)
        e = {"id": i, "campaign": self.P.campaign, "round": self.round, "member": a["role"], "model": self.members[a["role"]]["id"], "task": a["task"],
             "thesis": th if isinstance(th, dict) else None, "cost": round(sum(c.get("cost") or 0 for c in calls), 5)}
        if req and self.desk:
            e["request"] = self.desk.file(req, {"round": self.round, "role": a["role"], "thesis": i})
        if err:
            e["error"] = err
        else:
            e["family"] = next(x["family"] for x in self.reg if x["id"] == th["revises"]) if th.get("revises") else i
        return e

    def revision_error(self, th: dict) -> str | None:
        r = th.get("revises")
        if not r:
            return None
        x = next((x for x in self.reg if x["id"] == r), None)
        if x is None or not x.get("dev"):
            return f"revises {r}: no tested thesis has that id"
        fam = self.family_entries(x["family"])
        if len(fam) > 1:
            return f"revises {r}: its family already had its one revision"
        if x["dev"]["verdict"]["pass"]:
            return f"revises {r}: it passed development (a thesis that passed is confirmed or closed, not revised)"
        return None

    def review(self, e: dict) -> dict:
        """The skeptic: one added control, or a rejection."""
        if self.skeptic is None:
            return e
        user = (f"THE REGISTRY OF THESES\n{self.registry_text(25)}\n\nTHE THESIS TO REVIEW ({e['id']})\n{json.dumps(e['thesis'], indent=1)}")
        c = self.chat(self.skeptic, "skeptic", "review", SKEPTIC + "\n\n" + self.thesis_system, user); self.log_calls([c])
        o = _obj(c.get("text") or "")
        e["skeptic"] = {"decision": o.get("decision"), "reason": o.get("reason")}
        if o.get("decision") == "reject":
            e["rejected"] = str(o.get("reason") or "")[:300]; return e
        ctl = o.get("control")
        if isinstance(ctl, dict) and len(e["thesis"]["predictions"]) < 5:
            try:
                t2 = TH.check(dict(e["thesis"], predictions=e["thesis"]["predictions"] + [dict(ctl, kind="control", added_by="skeptic")]),
                              self.bars, max_predictions=5)
                e["thesis"] = t2
            except TH.ThesisError as ex:
                e["skeptic"]["control_error"] = str(ex)[:200]
        return e

    def build(self, hist: list) -> list:
        """The engineer's strategies for confirmed theses (pilot rows)."""
        rows = []; q = [e for e in self.reg if e.get("confirmed") and not e["build"]["done"] and e["build"]["attempts"] < self.max_build]
        for e in q[:self.build_per_round]:
            mine = [r for r in self.P.rows if r.get("thesis") == e["id"]]
            t = e["thesis"]
            user = (f"RESEARCH BRIEF\n{self.brief}\n\nTHE THESIS ({e['id']})\n{json.dumps(t, indent=1)}\n\nITS DEVELOPMENT EVENT STUDY\n{TH.summary(e['dev'])}\n\n"
                    + (f"YOUR EARLIER STRATEGIES FOR IT (development period only)\n{PR.history_table([visible(r) for r in mine])}\n\n" if mine else "")
                    + f"{ENGINEER}\n\nPropose the council's strategy number {len(hist) + len(rows) + 1} or later, on bar {t['bar']}.")
            a = {"role": "engineer", "task": f"trade thesis {e['id']}", "call": self.chat(self.engineer, "engineer", "propose", self.system, user)}
            if self.desk and TH.DERIVED and a["call"].get("text"):          # named formulas into plain ones before the strategy is checked
                try:
                    a["call"] = dict(a["call"], text=expand(a["call"]["text"], TH.DERIVED))
                except Exception:                                               # noqa: BLE001 - an unknown name fails the check below
                    pass
            p = self.vet(a)
            r = self.P.evaluate(p, {"member": "engineer", "model": self.engineer_id, "round": self.round, "task": a["task"], "thesis": e["id"]})
            rows.append(r)
            e["build"]["attempts"] += 1; e.setdefault("strategies", []).append(r["n"])
        return rows

    # ---------------------------------------------------------------- data
    def arrivals(self) -> list[str]:
        """Finished fetches: a new snapshot, the table added to the data of its venue, panels rebuilt."""
        from bt.data import snapshot as snap
        from bt.data.connectors import CONNECTORS
        notes = []  # noqa
        from . import data_drafts as DR
        for m in [x for x in DR.drafts(self.desk) if x["status"] == "approved"]:     # approved by a person since the last round
            r = DR.run_approved(self.desk, m["id"], self.P.store, self.P.log)
            if r["status"] != "imported":
                notes.append(f"data: approved draft {m['id']} failed: {'; '.join(r.get('errors', []))[:200]}"); continue
            sid = time.strftime("research-%Y%m%d-%H%M-", time.gmtime()) + r["table"].replace(":", "-").replace("_", "")
            snap.create(self.P.store, sid, f"data desk: {r['table']} imported ({self.P.campaign})")
            self.desk.record_arrival(r["table"], r["spec"]["venue"], sid)
            venue = r["spec"]["venue"]
            for d in self.P.datas.values():
                if venue in ("any", d["venue"]):
                    d["snapshot"] = sid; d["tables"] = list(d.get("tables", [])) + ([r["table"]] if r["table"] not in d.get("tables", []) else [])
            self.P.sess.panels.clear(); self.P.sess.ctx.clear(); self.studies.clear()
            notes.append(f"data: NEW EXTERNAL TABLE from round {self.round}: {r['table']} ({r['spec'].get('description', '')}); "
                         f"read it as ext(name='{r['spec']['name']}', field=...) with fields {', '.join(r['spec']['fields'])}; {r['rows']} rows, {r['coverage'][0][:10]} to {r['coverage'][1][:10]}")
        for j in self.desk.poll():
            c = CONNECTORS[j["connector"]]
            if j["status"] not in ("done", "stopped") or not (j.get("result") or {}).get("rows", 1):
                notes.append(f"data: the {j['connector']} fetch {j['status']}" + (f" ({j.get('error', '')[:120]})" if j.get("error") else ""))
                for rid in j.get("requests", []):
                    self.desk.update_request(rid, status="open", resolution=f"fetch {j['status']}")
                continue
            sid = time.strftime("research-%Y%m%d-%H%M-", time.gmtime()) + c.table.replace("_", "")
            snap.create(self.P.store, sid, f"data desk: {j['connector']} arrived ({self.P.campaign})")
            self.desk.record_arrival(c.table, c.venue, sid)
            moved = []
            for k, d in self.P.datas.items():
                if d["venue"] == c.venue:
                    d["snapshot"] = sid
                    if c.table not in d.get("tables", []):
                        d["tables"] = list(d.get("tables", [])) + [c.table]
                    moved.append(k)
            self.P.sess.panels.clear(); self.P.sess.ctx.clear(); self.studies.clear()
            for rid in j.get("requests", []):
                self.desk.update_request(rid, status="available", resolution=f"{c.table} table: {', '.join(c.features)}")
            notes.append(f"data: NEW DATA AVAILABLE from round {self.round}: {c.describe()}")
            self.P.log(f"data arrived: {j['connector']} -> snapshot {sid} for {moved}")
        return notes

    def steward_round(self) -> list[str]:
        """The steward decides on the open requests; fetches start in the background."""
        bpd = DAY_NS_BPD.get(self.P.bars[0], 6)
        user = (f"RESEARCH BRIEF\n{self.brief}\n\nCATALOG OF CONNECTORS\n{self.desk.catalog_text(self.tables_held())}\n\n"
                f"NAMED FORMULAS\n{self.desk.derived_text()}\n\nDRAFTS SO FAR (new sources; do not re-draft one that failed twice)\n{DR.drafts_text(self.desk)}\n\nOPEN REQUESTS\n"
                + "\n".join(f"- {r['id']}: {r['what']} | {r.get('frequency', '')} | {', '.join(r.get('venues') or [])} | why: {r.get('why', '')}"
                            + (f" | thesis {r['thesis']}" if r.get("thesis") else "") for r in self.desk.open_requests())
                + f"\n\n{self.desk.budget_text()}\n\nThe formula language and features:\n{formula_reference(self.P.cfg)}")
        c = self.chat(self.steward, "steward", "steward", STEWARD, user); self.log_calls([c])
        o = _obj(c.get("text") or ""); notes = []
        open_ids = {r["id"] for r in self.desk.open_requests()}
        for f in o.get("fetch") or []:
            n = f.get("connector"); ids = [x for x in f.get("requests") or [] if x in open_ids]
            if n not in CONNECTORS_NAMES:
                notes.append(f"data: steward asked for unknown connector {n!r}"); continue
            if not ids:
                continue                                                        # no open request it answers
            if _CONN[n].table in self.tables_held():
                for rid in ids:
                    self.desk.update_request(rid, status="available", resolution=f"already held: the {_CONN[n].table} table ({', '.join(_CONN[n].features)})")
                notes.append(f"data: {ids} answered by the {_CONN[n].table} table already held"); continue
            try:
                r = self.desk.start(n, f.get("args") or {}, ids, self.P.store.root)
            except Exception as ex:                                             # noqa: BLE001
                r = {"status": f"failed to start: {type(ex).__name__}: {str(ex)[:150]}"}
            for rid in ids:
                self.desk.update_request(rid, status="fetching" if r["status"] in ("started", "already running") else "open",
                                         resolution=f"{n}: {r['status']}")
            notes.append(f"data: fetch {n} for {ids}: {r['status']}" + (f" (estimate {r['estimate']['usd']} USD)" if r.get("estimate") else ""))
        for d in o.get("derive") or []:
            err = self.desk.derive(str(d.get("name")), str(d.get("formula")), str(d.get("doc") or ""), {"campaign": self.P.campaign, "round": self.round}, bpd)
            ids = [x for x in d.get("requests") or [] if x in open_ids]
            if err:
                notes.append(f"data: named formula {d.get('name')} refused: {err}")
            else:
                TH.DERIVED.clear(); TH.DERIVED.update(self.desk.derived())
                for rid in ids:
                    self.desk.update_request(rid, status="available", resolution=f"named formula {d['name']}()")
                notes.append(f"data: new named formula {d['name']}() = {d['formula']} ({d.get('doc', '')})")
        for d in o.get("draft") or []:
            ids = [x for x in d.get("requests") or [] if x in open_ids]
            blocked = DR.failed_twice(self.desk, str(d.get("source") or ""))
            if ids and blocked:
                for rid in ids:
                    self.desk.update_request(rid, status="needs a person", resolution=f"drafts {', '.join(blocked)} for this source failed; not drafted again")
                notes.append(f"data: {ids}: drafts {blocked} for this source failed twice; left for a person"); continue
            if ids:
                try:
                    did = DR.queue(self.desk, ids, str(d.get("source") or ""), self.P.campaign)
                    if self.data_engineer is not None:
                        def chat(system, user):
                            c = self.chat(self.data_engineer, "data_engineer", "draft connector", system, user); self.log_calls([c])
                            return c.get("text") or ""
                        m = DR.draft(self.desk, did, chat)
                        msg = (f"draft {did} written; awaiting a person's approval before any download" if m["status"] == "awaiting approval"
                               else f"draft {did} failed its checks: {'; '.join(m.get('errors', []))[:200]}")
                        if m["status"] == "awaiting approval":
                            self.P.log(f"DATA DRAFT {did} AWAITS APPROVAL: python -m pilot data show {did} --config ... ; then approve or reject")
                    else:
                        msg = f"draft {did} queued (no data engineer configured)"
                except Exception as ex:                                         # noqa: BLE001
                    msg = f"draft not queued: {type(ex).__name__}: {str(ex)[:120]}"
                for rid in ids:
                    self.desk.update_request(rid, status="drafting", resolution=msg)
                notes.append(f"data: {ids}: {msg}")
        for d in o.get("decline") or []:
            if d.get("request") in open_ids:
                self.desk.update_request(d["request"], status="declined", resolution=str(d.get("why") or "")[:200])
                notes.append(f"data: {d['request']} declined: {str(d.get('why') or '')[:120]}")
        with open(self.desk.p_stew, "a") as f:
            f.write(json.dumps({"campaign": self.P.campaign, "round": self.round, "decision": o, "notes": notes}, default=str) + "\n")
        return notes

    # ---------------------------------------------------------------- the lead and a round
    def orchestrate(self, notes: list[str] | None = None) -> dict:
        roles = ", ".join(f'"{k}": "<task>"' for k in self.members)
        system = LEAD.format(members="; ".join(f"{k} ({m['id']})" for k, m in self.members.items()), roles=roles)
        parts = [f"RESEARCH BRIEF\n{self.brief}", (f"EARLIER HAND RESEARCH\n{self.prior}" if self.prior else ""),
                 f"MECHANISM CLASSES (theses so far)\n{self.class_map()}", self.bars_text(),
                 f"THE REGISTRY OF THESES (development results only)\n{self.registry_text(30)}", self.wishlist_text(),
                 ("THIS ROUND\n" + "\n".join(notes)) if notes else "This is the start of the campaign: set each economist's first task.",
                 "Set each economist's next task."]
        c = self.chat(self.lead, "orchestrator", "orchestrate", system + "\n\n" + self.thesis_system, "\n\n".join(p for p in parts if p))
        self.log_calls([c])
        return _obj(c.get("text") or "") or {"error": c.get("error") or "the lead's answer was not valid JSON"}

    def one_round(self) -> dict:
        P = self.P; P.frozen(); self.round += 1; t0 = time.time(); plan = dict(self.plan)
        data_notes = self.arrivals() if self.desk else []
        for e in [x for x in self.reg if self.pending_confirmation(x)]:        # e.g. near misses from before the rule
            self.confirm(e); self.save_entry(e)
            data_notes.append(f"{e['id']} (earlier): {self.status(e)}")
        futs = [self.pool.submit(self.propose, role, plan.get(role, "")) for role in self.members]
        entries = [self.parse(f.result(), f"T{len(self.reg) + k + 1}") for k, f in enumerate(futs)]
        reviewed = list(self.pool.map(lambda e: self.review(e) if not e.get("error") and not e.get("request_only") else e, entries))
        notes = list(data_notes)
        for e in reviewed:                                                     # one at a time: the bar rises with each test
            if not e.get("error") and not e.get("rejected") and not e.get("request_only"):
                try:
                    self.test(e)
                except Exception as ex:                                         # noqa: BLE001 - a formula that fails on data
                    e["error"] = f"the event study failed: {type(ex).__name__}: {str(ex)[:200]}"
                if self.pending_confirmation(e):
                    self.confirm(e)
            self.save_entry(e)
            notes.append(f"{e['id']} by {e['member']}: {self.status(e)}" + (f" ({e['error'][:120]})" if e.get("error") else ""))
        hist = [visible(r) for r in P.rows]
        rows = self.build(hist)
        sent = advance_round(rows, P, lambda r: P.save(r, t0))
        for e in self.reg:
            for r in rows:
                if r.get("thesis") == e["id"] and r.get("success"):
                    e["build"]["done"] = True
            if any(r.get("thesis") == e["id"] for r in rows):
                self.save_entry(e)
        for r in rows:
            notes.append(f"strategy #{r['n']} for {r['thesis']}: {r['status']}" + (f", {r['stage']}" if r.get("stage") else ""))
        if self.steward is not None and self.desk.open_requests() and (self.round % self.steward_every == 0 or len(self.desk.open_requests()) >= 6):
            notes += self.steward_round()
        d = self.orchestrate(notes)
        self.plan = d.get("next") if isinstance(d.get("next"), dict) and d.get("next") else plan
        rec = {"round": self.round, "tasks": plan, "theses": [e["id"] for e in reviewed], "status": {e["id"]: self.status(e) for e in reviewed},
               "strategies": [r["n"] for r in rows], "validated": sent, "successes": [r["n"] for r in rows if r.get("success")],
               "notes": d.get("notes"), "lead_error": d.get("error"), "next": self.plan, "t_bar": {s: TH.t_required(sum(1 for x in self.reg if x.get("dev") and x.get("thesis") and s in TH.sources(x["thesis"])))
                         for s in ("base",) + tuple(TH.SOURCES)},
               "spent": round(P.spent, 4), "seconds": round(time.time() - t0, 1)}
        with open(self.p_rounds, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        P.log(f"thesis round {self.round}: " + ", ".join(f"{k} {v}" for k, v in rec["status"].items())
              + (f" | strategies {rec['strategies']}, validated {sent}" if rows else "") + (f", SUCCESS {rec['successes']}" if rec["successes"] else "")
              + f" | t bar {rec['t_bar']} | ${P.spent:.2f}")
        return rec

    def run(self, max_rounds: int | None = None, max_empty: int = 3) -> dict:
        P = self.P; P.frozen(); P.write_config("thesis-council")
        if not self.plan:
            d = self.orchestrate(); self.plan = d.get("next") if isinstance(d.get("next"), dict) else {}
            with open(self.p_rounds, "a") as f:
                f.write(json.dumps({"round": 0, "next": self.plan, "notes": d.get("notes"), "lead_error": d.get("error"), "spent": round(P.spent, 4)}) + "\n")
        stop, empty, done = None, 0, 0
        max_theses = int(self.spec.get("max_theses", 200))
        while stop is None:
            if P.spent >= P.usd_max:
                stop = f"dollar budget reached (${P.spent:.2f} of ${P.usd_max:.2f})"
            elif len(P.rows) >= P.n_max:
                stop = f"strategy budget reached ({P.n_max})"
            elif sum(1 for e in self.reg if e.get("campaign") == P.campaign) >= max_theses:   # this campaign's theses (the registry is shared)
                stop = f"thesis budget reached ({max_theses})"
            elif max_rounds is not None and done >= max_rounds:
                stop = f"{max_rounds} rounds done"
            else:
                rec = self.one_round(); done += 1
                empty = empty + 1 if not any(v not in ("invalid",) for v in rec["status"].values()) else 0
                if empty >= max_empty:
                    stop = f"{max_empty} rounds without a valid thesis"
        self.pool.shutdown(wait=False)
        P.log(f"stopped: {stop}")
        return {"stop": stop, "rounds": self.round, "theses": len(self.reg), "confirmed": [e["id"] for e in self.reg if e.get("confirmed")],
                "strategies": [r["n"] for r in P.rows if r.get("thesis")], "successes": [r["n"] for r in P.rows if r.get("success")],
                "spent": round(P.spent, 4)}
