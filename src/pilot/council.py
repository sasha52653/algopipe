"""The council: an orchestrator model leads proposer models with different roles. Each round:

  1. every member proposes one strategy for the task the orchestrator gave it (in parallel; a non-blocking member,
     the contrarian, may answer a round later instead of holding the round up)
  2. each answer is checked and run on the development window (a recorded trial); a cheap model repairs an invalid
     file once
  3. every strategy that passes the development gate and is a new idea goes to validation, and on to the holdout if
     it passes: mechanically, strategies pass the backtests or they do not (no critic, no lead decision)
  4. the orchestrator reads the round and sets each member's next task

Everything runs through the pilot's loop: trials, the same-idea rule (within the campaign and against the knowledge
base), validation, the holdout, logs and the knowledge base. No member or the orchestrator ever sees a holdout result,
and of validation only "passed" or "not passed": prompts are built only from rows whitelisted by loop.visible."""
from __future__ import annotations
import concurrent.futures as cf, json, os, time
from . import proposers as PR
from .llm import Client
from .loop import Pilot, visible, system_for
from . import searchmap as SM
from .desk import DeskMixin, DATA_ANSWER
from . import scout as SCOUT

ROLE = {
    "explorer": "YOUR ROLE: explorer. Propose a strategy built on an idea that neither the knowledge base nor this campaign has tried: a "
                "different economic mechanism, feature family, book or holding period. Novelty matters more than a high development Sharpe.",
    "refiner": "YOUR ROLE: refiner. Take a promising idea from this campaign or the knowledge base and make it more robust: fewer conditions "
               "and parameters, steadier across years, less dependent on one coin or one month, lower turnover. Keep the idea; remove what "
               "makes it fragile.",
    "contrarian": "YOUR ROLE: contrarian. Propose a strategy whose returns should be unrelated to, or the opposite of, the ideas that dominate "
                  "so far (see the best ideas and the closest-earlier correlations). Do not refine an existing idea.",
}

LEAD = """You lead a research council searching for systematic strategies on crypto perpetual futures.
Members: {members}. Each round every member proposes one strategy for the task you set; a deterministic backtester runs
it on the development period. A strategy that passes the development gate (see the brief) and is a new idea goes to
its final judgement (see the brief: everyone sees only "passed" or "not passed"); passing it is success, and a
successful strategy goes on to paper trading on live data. An idea is judged only once.

Your job is to set each member's next task. You decide where the council searches: which timeframes, kinds of strategy,
inputs and holding horizons. The SEARCH MAP counts what each direction has produced in this campaign, how crowded each
timeframe was before it, and which directions are under-tried. Every development result also shows the strategy's
horizon profile: what a simple book of its score (long the top fifth, short the bottom fifth) would net per year after
costs if held 1 to 72 bars, the best of those horizons, and the period it actually held, so a member can see whether its
idea pays at a shorter or longer horizon than it traded. Steer by these:
- early on, spread the members over the timeframes, kinds of strategy and horizons on offer, so each gets a fair test;
- every round, give at least one member a task in an under-tried direction from the map (a timeframe, kind of strategy,
  input group or holding horizon with few tries) and say in your notes which one;
- put the other tasks where strategies pass the development gate and their final judgement, and move away from a
  direction after about ten attempts without a development pass, unless you can say what is new about the next attempt;
- where a horizon profile's best horizon differs from the period held, ask for that horizon;
- when a REFERENCE STRATEGY is given, keep at least one member each round on a change to it (its inputs, label, model
  settings, book, holding period or risk rules, one change at a time) and judge the change by the paired comparison
  shown with every result; a change that is not better than the reference beyond noise is not progress;
- keep the contrarian away from the dominant ideas; on a timeframe earlier campaigns crowded, use a different mechanism.
Give concrete tasks (timeframe, mechanism, features, book, holding period), not formulas to copy.{ml}

Answer with one JSON object:
{{"notes": "<what this round taught, and the under-tried direction you sent a member to, 1-3 sentences>", "next": {{{roles}}}}}"""

REPAIR = """The strategy file below was rejected by the backtester. Fix only what the error requires and keep the idea.
Answer with one JSON object in the same format: {"hypothesis": "...", "differs_from_earlier": "...", "strategy": {...}}"""
REPAIR_IDEA = """The idea below was rejected by the backtester. Fix only what the error requires and keep the idea.
Answer with one JSON object in the same format, with every key:
{"idea": "...", "hypothesis": "...", "differs_from_earlier": "...", "strategy": {...}, "grid": {...}}"""

ROLE_IDEAS = {
    "explorer": "YOUR ROLE: explorer. Propose a NEW idea: an economic mechanism that neither the knowledge base nor this campaign has "
                "tried, read from the data on offer (the screen shows which inputs carry information). Novelty matters more than a high result.",
    "refiner": "YOUR ROLE: refiner. Take an OPEN idea from THE IDEAS SO FAR that came close (a broad grid, a tuned t near the gate) and "
               "implement it another way under the same idea name: a cleaner formula for the same mechanism, another universe, book or "
               "horizon range. Use what its earlier implementations showed (which combinations paid, how the picks moved over time).",
    "contrarian": "YOUR ROLE: contrarian. Propose an idea whose returns should be unrelated to, or the opposite of, the ideas that "
                  "dominate so far (see the closest-earlier correlations and the book). Do not re-implement an existing idea.",
}


def _parse(text: str):
    try:
        ans = PR._json(text); s = ans.get("strategy")
        return ans, s, (None if isinstance(s, dict) else "no 'strategy' object in the answer")
    except Exception as e:                                                    # noqa: BLE001
        return {}, None, f"answer is not valid JSON: {e}"


def _obj(text: str) -> dict:
    try:
        o = PR._json(text)
        return o if isinstance(o, dict) else {}
    except Exception:                                                         # noqa: BLE001
        return {}


def advance_round(rows: list, P, save=lambda r: None) -> list:
    """Validation for a round's rows, in order (mechanical: every eligible new idea goes on). A row is held back when it
    is the same idea (development returns correlated) as a strategy judged this round: one validated, or one of a family
    validated (as Pilot.judged), or when its own family was validated this round. Returns the numbers validated."""
    sent = []
    for r in rows:
        if r.get("eligible"):
            done = sent + [x["n"] for x in rows if x is not r and x.get("family") in P.validated and x["n"] not in sent]
            again = [x for x in done if f"#{x}" in r.get("same_idea", [])]
            shot = P.idea_shot(r.get("idea")) if hasattr(P, "idea_shot") else None
            if shot:
                r["eligible"] = False
                r["stage"] = f"development only (the idea {r['idea']!r} had its validation shot this round: #{shot})"
            elif again or r["family"] in P.validated:
                r["eligible"] = False
                r["stage"] = (f"development only (same idea as #{again[0]}, validated this round)" if again else
                              "development only (an earlier strategy of this family was validated this round)")
            else:
                P.advance(r); sent.append(r["n"])
        save(r)
    return sent


class Council(DeskMixin):
    kind = "council"

    def __init__(self, pilot: Pilot, spec: dict, brief: str, key_file: str | None = None):
        self.P, self.spec, self.brief = pilot, spec, brief
        mk = lambda m: Client(dict(m, key_file=m.get("key_file") or key_file))
        self.lead, self.lead_id = mk(spec["orchestrator"]), spec["orchestrator"]["id"]
        self.members = {m["role"]: {"client": mk(m), "id": m["id"], "blocking": m.get("blocking", True)} for m in spec["members"]}
        self.repairer = mk(spec["repairer"]) if spec.get("repairer") else None
        self.system = system_for(pilot.cfg); self.knowledge = ""; self.reference = ""
        # the lead reads a shorter context than the members: a shorter digest, fewer earlier strategies
        self.lead_rows, self.lead_chars, self.lead_knowledge = int(spec.get("lead_rows", 24)), int(spec.get("lead_digest_chars", 5000)), ""
        self.pool = cf.ThreadPoolExecutor(max_workers=8); self.pending: dict = {}
        self.p_rounds = os.path.join(pilot.out, "rounds.jsonl")
        past = [json.loads(x) for x in open(self.p_rounds)] if os.path.exists(self.p_rounds) else []
        self.round = max((x.get("round", 0) for x in past), default=0)
        last = past[-1].get("next") if past else None
        self.plan = last if isinstance(last, dict) else {}
        self.literature = []; self.scout = mk(spec["scout"]) if spec.get("scout") else None
        if type(self) is Council:                                              # (the thesis council sets up its own desk)
            self.init_desk(spec, mk)
            if self.desk:
                self.system = self.system + "\n\n" + DATA_ANSWER
        pilot.proposer = self

    def desk_reference(self) -> str:
        return system_for(self.P.cfg)

    # ---------------------------------------------------------------- bookkeeping
    def log_calls(self, calls: list[dict], n=None):
        with open(self.P.p_calls, "a") as f:
            for i, c in enumerate(calls):
                f.write(json.dumps({"n": n, "attempt": i, "round": self.round, **c}, default=str) + "\n")
        self.P.spent += float(sum(c.get("cost") or 0.0 for c in calls))

    def chat(self, client, role: str, purpose: str, system: str, user: str) -> dict:
        try:
            c = client.chat(system, user)
        except Exception as e:                                                # noqa: BLE001  (one member failing does not stop the round)
            c = {"text": "", "error": str(e)[:300], "cost": 0.0}
        return dict(c, role=role, purpose=purpose)

    def history(self, hist: list[dict]) -> str:
        return PR.history_table(hist)

    def extra(self) -> str:
        """The book so far (development figures) and the feature screen, when the campaign has them."""
        P = self.P
        ideas = ""
        if P.cfg.get("tune"):
            from . import tune as TU
            ideas = TU.ideas_text(P.rows)
        return "\n\n".join(x for x in (ideas, P.book_text() if hasattr(P, "book_text") else "", getattr(P, "screen_text", ""),
                                        self.desk_text() if type(self) is Council else "", SCOUT.text(self.literature)) if x)

    # ---------------------------------------------------------------- the steps of a round
    def ask(self, role: str, hist: list[dict], task: str) -> dict:
        n = len(hist) + 1
        extra = self.extra()
        user = (f"RESEARCH BRIEF\n{self.brief}\n\n" + (f"{self.reference}\n\n" if self.reference else "") + (f"{self.knowledge}\n\n" if self.knowledge else "")
                + (f"{extra}\n\n" if extra else "")
                + f"THE COUNCIL'S STRATEGIES IN THIS CAMPAIGN (development period only)\n{self.history(hist)}\n\n{(ROLE_IDEAS if self.P.cfg.get('tune') else ROLE).get(role, '')}\n"
                + (f"THE RESEARCH LEAD'S TASK FOR YOU: {task}\n" if task else "") + f"\nPropose the council's {'idea' if self.P.cfg.get('tune') else 'strategy'} number {n} or later.")
        return {"role": role, "task": task, "call": self.chat(self.members[role]["client"], role, "propose", self.system, user)}

    def vet(self, a: dict) -> dict:
        """Parse, check (the development run) and, once, repair an answer; the pilot's proposal format."""
        P, calls, errors = self.P, [a["call"]], []
        tuning = bool(P.cfg.get("tune")); tune = None
        check = (lambda s, ans: P.check_idea(s, ans.get("grid"))) if tuning else (lambda s, ans: P.check(s))
        ans, s, err = _parse(a["call"].get("text") or "")
        if a["call"].get("error"):
            err = f"model call failed: {a['call']['error']}"
        if err is None and self.desk:
            try:
                s = self.expand_named(s)
            except Exception as ex:                                           # noqa: BLE001 - an unknown named formula
                err = str(ex)
        if err is None:
            err = check(s, ans)
        checked = P.last if err is None else None
        if err is None and tuning:
            tune = P.last_tune
        if err is not None and self.repairer is not None and (a["call"].get("text") or "").strip() and not a["call"].get("error"):
            errors.append(err)
            c = self.chat(self.repairer, "repairer", "repair", self.system,
                          f"{REPAIR_IDEA if tuning else REPAIR}\n\nERROR: {err}\n\nTHE ANSWER:\n{a['call'].get('text', '')[:20000]}")
            calls.append(c)
            ans2, s2, err = _parse(c.get("text") or "")
            if c.get("error"):
                err = f"repair call failed: {c['error']}"                     # not 'no JSON object'
            if err is None and self.desk:
                try:
                    s2 = self.expand_named(s2)
                except Exception as ex:                                       # noqa: BLE001
                    err = str(ex)
            if err is None:
                err = check(s2, ans2)
            if err is None:
                checked, s = P.last, s2; ans = {**ans, **{k: v for k, v in ans2.items() if v}}
                tune = P.last_tune if tuning else None
        if err is not None:
            errors.append(err)
        return {"strategy": s, "hypothesis": ans.get("hypothesis"), "differs": ans.get("differs_from_earlier"), "calls": calls, "data_needed": ans.get("data_needed"), "source": SCOUT.source_id(ans.get("source")),
                "valid": err is None, "repaired": len(calls) > 1, "errors": errors, "error": err, "checked": checked,
                "idea": (ans.get("idea") or (s or {}).get("name") if isinstance(s, dict) else ans.get("idea")) if tuning else None, "tune": tune}

    def one_row(self, r: dict) -> str:
        return PR.history_table([visible(r)]).split("\n", 2)[-1]

    def orchestrate(self, rows: list[dict] | None = None, notes: list[str] | None = None) -> dict:
        roles = ", ".join(f'"{k}": "<task>"' for k in self.members)
        mlb = [b for b, t in self.P.T.items() if t["ml"]]
        ml = ("\nMembers can also propose learned models" + (f" on {' and '.join(mlb)}" if len(self.P.T) > 1 else "") + " (LightGBM or ridge over "
              "features and formulas, retrained walk-forward): one more direction, tested like any other. Any member can take a model task; "
              "name the inputs to combine and vary them across tasks (flows, funding, volatility, price, market state), not only one "
              "family. Each takes minutes to evaluate.") if mlb else ""
        system = LEAD.format(members="; ".join(f"{k} ({m['id']})" for k, m in self.members.items()), roles=roles, ml=ml)
        P = self.P
        kinds = {b: ("cross-sectional", "timing basket") + (("learned model",) if t["ml"] else ()) for b, t in P.T.items()}
        smap = SM.text(P.rows, P.bars, kinds, {b: len(t["prior"][1]) for b, t in P.T.items()})
        parts = [f"RESEARCH BRIEF\n{self.brief}", self.reference, self.lead_knowledge or self.knowledge, self.extra(), f"SEARCH MAP\n{smap}",
                 f"THE COUNCIL'S STRATEGIES IN THIS CAMPAIGN (development period only)\n{PR.history_table([visible(r) for r in self.P.rows], limit=self.lead_rows)}"]
        if rows or notes:
            L = ["THIS ROUND"]
            for r in rows or []:
                L.append(f"#{r['n']} by {r['member']} ({r.get('model')}): {r['status']}" + (f", {r['stage']}" if r.get("stage") else ""))
            L += list(notes or [])
            parts.append("\n".join(L))
            parts.append("Set each member's next task.")
        else:
            parts.append("This is the start of the campaign: set each member's first task.")
        c = self.chat(self.lead, "orchestrator", "orchestrate", system, "\n\n".join(p for p in parts if p))
        self.log_calls([c])
        d = _obj(c.get("text") or "")
        if not d:
            d = {"error": c.get("error") or "the orchestrator's answer was not valid JSON"}
        return d

    # ---------------------------------------------------------------- a round
    def one_round(self) -> dict:
        P = self.P; P.frozen(); self.round += 1; t0 = time.time()
        notes = self.arrivals() if self.desk else []
        hist = [visible(r) for r in P.rows]; plan = dict(self.plan)
        futs = {}
        for role, m in self.members.items():
            if role in self.pending:
                continue                                                      # still working on an earlier task
            f = self.pool.submit(self.ask, role, hist, plan.get(role, ""))
            if m["blocking"]:
                futs[role] = f
            else:
                self.pending[role] = f
        answers = [f.result() for f in futs.values()]
        for role, f in list(self.pending.items()):
            if f.done():
                answers.append(f.result()); del self.pending[role]
        rows, requests = [], []
        for a in answers:                                                    # backtests one at a time (they share the panels)
            if self.desk and not a["call"].get("error"):
                ans, s0, _ = _parse(a["call"].get("text") or "")
                if s0 is None and ans.get("data_needed"):                     # a data request only: not a proposal
                    self.log_calls([a["call"]])
                    rid = self.file_request(ans["data_needed"], {"role": a["role"], "idea": ans.get("idea")})
                    if rid:
                        requests.append(rid); notes.append(f"{a['role']} filed data request {rid}: {str((ans['data_needed'] or {}).get('what') if isinstance(ans['data_needed'], dict) else ans['data_needed'])[:160]}")
                    continue
            p = self.vet(a)
            r = P.evaluate(p, {"member": a["role"], "model": self.members[a["role"]]["id"], "round": self.round, "task": a["task"]})
            if self.desk and p.get("data_needed"):
                rid = self.file_request(p["data_needed"], {"role": a["role"], "idea": p.get("idea"), "proposal": r["n"]})
                if rid:
                    requests.append(rid); notes.append(f"#{r['n']} also filed data request {rid}")
            rows.append(r)
        sent = advance_round(rows, P, lambda r: P.save(r, t0))              # in order, at once: a crash in a later advance loses nothing
        if self.desk and self.steward_due():
            notes += self.steward_round()
        d = self.orchestrate(rows, notes) if (rows or notes) else {"next": plan}
        self.plan = d.get("next") if isinstance(d.get("next"), dict) and d.get("next") else plan
        rec = {"round": self.round, "tasks": plan, "proposals": [r["n"] for r in rows], "by": {r["n"]: r["member"] for r in rows},
               "validated": sent, "holdout": [r["n"] for r in rows if r.get("holdout")], "successes": [r["n"] for r in rows if r.get("success")],
               "notes": d.get("notes"), "requests": requests, "data": [x for x in notes if x.startswith("data:")],
               "lead_error": d.get("error"), "next": self.plan, "pending": sorted(self.pending), "spent": round(P.spent, 4),
               "seconds": round(time.time() - t0, 1)}
        with open(self.p_rounds, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        P.log(f"round {self.round}: {len(rows)} proposals, validated {sent}, holdout {rec['holdout']}" + (f", SUCCESS {rec['successes']}" if rec["successes"] else "")
              + (f", lead error: {d['error'][:100]}" if d.get("error") else "")
              + f" | ${P.spent:.2f}")
        return rec

    def run(self, max_rounds: int | None = None, max_empty: int = 3) -> dict:
        P = self.P
        P.check_holdouts()
        P.frozen()
        if P.cfg.get("kb"):
            P.knowledge()                                                     # sets self.knowledge
            views = getattr(P, "views", None) or ({P.bar: P.view} if getattr(P, "view", None) is not None else {})
            n = {b: len(P.T[b]["prior"][1]) for b in views}
            part = lambda b: self.lead_chars if len(views) == 1 else max(300, int(self.lead_chars * n[b] / max(1, sum(n.values()))))
            dg = {b: v.digest(part(b), P.idea_corr, top=6, worst=3, insights=3) for b, v in views.items()}
            self.lead_knowledge = "\n\n".join(d if len(dg) == 1 else f"--- {b} ---\n{d}" for b, d in dg.items())
        P.write_config("council")
        if P.cfg.get("screen"):
            P.screens()                                                       # measured once, shown to every member
        if P.cfg.get("scout") and self.scout is not None and not self.literature:
            def chat(system, user):
                c = self.chat(self.scout, "scout", "literature", system, user); self.log_calls([c])
                return c.get("text") or ""
            sp = P.cfg["scout"] if isinstance(P.cfg["scout"], dict) else {}
            try:
                self.literature = SCOUT.run(sp, os.path.join(P.out, "literature.json"), chat, str(sp.get("data") or ""), P.log)
            except Exception as e:                                            # noqa: BLE001 - the campaign runs without the digest
                P.log(f"scout failed: {type(e).__name__}: {str(e)[:200]}")
            if self.literature and SCOUT.ANSWER not in self.system:
                self.system = self.system + "\n\n" + SCOUT.ANSWER
        self.reference = "\n\n".join(x for x in (PR.reference_text(P.reference(b), b) for b in P.bars) if x)
        if not self.plan:
            d = self.orchestrate(); self.plan = d.get("next") if isinstance(d.get("next"), dict) else {}
            with open(self.p_rounds, "a") as f:
                f.write(json.dumps({"round": 0, "next": self.plan, "notes": d.get("notes"), "lead_error": d.get("error"), "spent": round(P.spent, 4)}) + "\n")
        stop, empty, done = None, 0, 0
        try:
            while stop is None:
                if len(P.rows) >= P.n_max:
                    stop = f"proposal budget reached ({P.n_max})"
                elif P.spent >= P.usd_max:
                    stop = f"dollar budget reached (${P.spent:.2f} of ${P.usd_max:.2f})"
                elif max_rounds is not None and done >= max_rounds:
                    stop = f"{max_rounds} rounds done"
                else:
                    rec = self.one_round(); done += 1
                    if rec.get("stop"):
                        stop = rec["stop"]; continue
                    empty = empty + 1 if not any(P.rows[n - 1]["status"] == "ok" for n in rec["proposals"]) and not rec.get("requests") and not any(x.get("status") not in ("invalid", "error") for x in rec.get("claims") or []) else 0
                    if empty >= max_empty:
                        stop = f"{max_empty} rounds without a valid proposal"
        finally:                                                              # a pod is never left running, also on an error
            if P.jobs is not None:
                P.jobs.close()
        for role, f in list(self.pending.items()):                           # paid for but not run: logged, not a trial
            try:
                a = f.result(timeout=900); self.log_calls([dict(a["call"], purpose="discarded")])
            except Exception:                                                 # noqa: BLE001
                pass
        self.pending.clear(); self.pool.shutdown(wait=False)
        P.log(f"stopped: {stop}")
        book = None
        if P.cfg.get("book"):
            try:
                book = P.judge_book()
            except Exception as e:                                            # noqa: BLE001 - the campaign's rows are saved either way
                P.log(f"the book could not be judged: {type(e).__name__}: {str(e)[:300]}")
        if P.kb is not None:
            P.kb.sync(P.cfg["kb"].get("sources", []), P.cfg["kb"].get("pilots", []))
        P.analyst()
        return {"stop": stop, "rounds": self.round, "proposals": len(P.rows), "spent": round(P.spent, 4),
                "successes": [r["n"] for r in P.rows if r.get("success")],
                **({"book": {"members": [m["n"] for m in book["members"]], "passed": book["pass"]}} if book else {})}
