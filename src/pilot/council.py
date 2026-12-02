"""The council: an orchestrator model leads proposer models with different roles. Each round:

  1. every member proposes one strategy for the task the orchestrator gave it (in parallel; a non-blocking member,
     the contrarian, may answer a round later instead of holding the round up)
  2. each answer is checked and run on the development window (a recorded trial); a cheap model repairs an invalid
     file once
  3. a critic from another lab reviews each strategy's development results; the author of a strategy that passed the
     gate answers the critique (the debate)
  4. the orchestrator decides which eligible strategies go to the frozen validation and sets each member's next task

Everything runs through the pilot's loop: trials, the same-idea rule (within the campaign and against the knowledge
base), the frozen validation, logs and the knowledge base. No member, critic or orchestrator ever sees a confirmation
result: prompts are built only from development results, whitelisted by loop.visible."""
from __future__ import annotations
import concurrent.futures as cf, json, os, time
from . import proposers as PR
from .llm import Client
from .loop import Pilot, check_holdout, visible

ROLE = {
    "explorer": "YOUR ROLE: explorer. Propose a strategy built on an idea that neither the knowledge base nor this campaign has tried: a "
                "different economic mechanism, feature family, book or holding period. Novelty matters more than a high development Sharpe.",
    "refiner": "YOUR ROLE: refiner. Take a promising idea from this campaign or the knowledge base and make it more robust: fewer conditions "
               "and parameters, steadier across years, less dependent on one coin or one month, lower turnover. Keep the idea; remove what "
               "makes it fragile.",
    "contrarian": "YOUR ROLE: contrarian. Propose a strategy whose returns should be unrelated to, or the opposite of, the ideas that dominate "
                  "so far (see the best ideas and the closest-earlier correlations). Do not refine an existing idea.",
}

LEAD = """You lead a research council searching for systematic strategies on crypto perpetual futures (4-hour bars).
Members: {members}. Each round every member proposes one strategy for the task you set; a deterministic backtester runs
it on the development period, and a critic from another lab reviews it. A strategy that passes the development gate (see
the brief) and does not repeat an idea already judged is eligible, and you decide whether it goes to the hidden
judgement: later periods on Binance and on Hyperliquid, costs doubled, trades one bar late, a correction for the number
of strategies tried, and no coin or month may make more than 30% of the profit. An idea is judged only once, so send
only strategies you expect to hold up: an economic reason, steady across years, not concentrated, simple. You never see
hidden results, only development results.

You also set each member's next task. Use the knowledge base and this campaign to steer: explore what is untested,
make promising but fragile ideas robust, keep the contrarian away from the dominant ideas. Give concrete tasks
(mechanism, features, book, holding period), not formulas to copy.{ml}

Answer with one JSON object:
{{"send": [<numbers of eligible strategies to send>], "hold": {{"<number>": "<reason>"}}, "notes": "<what this round taught, 1-3 sentences>",
 "next": {{{roles}}}}}"""

CRITIC = """You review a strategy another researcher proposed for crypto perpetual futures (4-hour bars). You see its
hypothesis and its results on the development period. It may later be judged on hidden periods and another exchange,
with costs doubled, trades one bar late, and no coin or month allowed to make more than 30% of the profit. Be skeptical
and specific: is there an economic reason; does one year carry it; is it fragile (many conditions, thresholds tuned to
the period); does its turnover leave room for doubled costs; does it repeat an earlier idea (the closest earlier
strategy is shown)? Score how likely it is to pass that judgement, 0 to 100: most strategies that look good on the
development period fail it, so 50 means a strategy you would bet on, and use the whole range to separate strong from weak.
Answer with one JSON object:
{"score": <0-100>, "concerns": ["..."], "fix": "<one change that would make it more robust>"}"""

REBUT = """You proposed the strategy below and a critic from another lab reviewed it. Answer the concerns briefly and
honestly, and concede where the critic is right. Answer with one JSON object: {"response": "...", "concede": true | false}"""

REPAIR = """The strategy file below was rejected by the backtester. Fix only what the error requires and keep the idea.
Answer with one JSON object in the same format: {"hypothesis": "...", "differs_from_earlier": "...", "strategy": {...}}"""


def _parse(text: str):
    try:
        ans = PR._json(text); s = ans.get("strategy")
        return ans, s, (None if isinstance(s, dict) else "no 'strategy' object in the answer")
    except Exception as e:                                                    # noqa: BLE001
        return {}, None, f"answer is not valid JSON: {e}"


def score_of(x) -> int | None:
    """A critic's score as an integer in 0..100, None when it gave none."""
    try:
        v = float(str(x).strip().rstrip("%").split("/")[0])
    except (TypeError, ValueError):
        return None
    return int(round(min(100.0, max(0.0, v)))) if v == v else None


def _obj(text: str) -> dict:
    try:
        o = PR._json(text)
        return o if isinstance(o, dict) else {}
    except Exception:                                                         # noqa: BLE001
        return {}


class Council:
    kind = "council"

    def __init__(self, pilot: Pilot, spec: dict, brief: str, key_file: str | None = None):
        self.P, self.spec, self.brief = pilot, spec, brief
        mk = lambda m: Client(dict(m, key_file=m.get("key_file") or key_file))
        self.lead, self.lead_id = mk(spec["orchestrator"]), spec["orchestrator"]["id"]
        self.members = {m["role"]: {"client": mk(m), "id": m["id"], "blocking": m.get("blocking", True)} for m in spec["members"]}
        self.critics = spec.get("critics") or {}
        self.repairer = mk(spec["repairer"]) if spec.get("repairer") else None
        self.system = PR.system_prompt(pilot.ml); self.knowledge = ""
        # the lead reads a shorter context than the members: a shorter digest, fewer earlier strategies, condensed critiques
        self.lead_rows, self.lead_chars, self.lead_knowledge = int(spec.get("lead_rows", 24)), int(spec.get("lead_digest_chars", 5000)), ""
        self.pool = cf.ThreadPoolExecutor(max_workers=8); self.pending: dict = {}
        self.p_rounds = os.path.join(pilot.out, "rounds.jsonl")
        past = [json.loads(x) for x in open(self.p_rounds)] if os.path.exists(self.p_rounds) else []
        self.round = max((x.get("round", 0) for x in past), default=0); self.plan = (past[-1].get("next") or {}) if past else {}
        pilot.proposer = self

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

    # ---------------------------------------------------------------- the steps of a round
    def ask(self, role: str, hist: list[dict], task: str) -> dict:
        n = len(hist) + 1
        user = (f"RESEARCH BRIEF\n{self.brief}\n\n" + (f"{self.knowledge}\n\n" if self.knowledge else "")
                + f"THE COUNCIL'S STRATEGIES IN THIS CAMPAIGN (development period only)\n{self.history(hist)}\n\n{ROLE.get(role, '')}\n"
                + (f"THE RESEARCH LEAD'S TASK FOR YOU: {task}\n" if task else "") + f"\nPropose the council's strategy number {n} or later.")
        return {"role": role, "task": task, "call": self.chat(self.members[role]["client"], role, "propose", self.system, user)}

    def vet(self, a: dict) -> dict:
        """Parse, check (the development run) and, once, repair an answer; the pilot's proposal format."""
        P, calls, errors = self.P, [a["call"]], []
        ans, s, err = _parse(a["call"].get("text") or "")
        if a["call"].get("error"):
            err = f"model call failed: {a['call']['error']}"
        if err is None:
            err = P.check(s)
        checked = P.last if err is None else None
        if err is not None and self.repairer is not None and (a["call"].get("text") or "").strip() and not a["call"].get("error"):
            errors.append(err)
            c = self.chat(self.repairer, "repairer", "repair", self.system,
                          f"{REPAIR}\n\nERROR: {err}\n\nTHE ANSWER:\n{a['call'].get('text', '')[:20000]}")
            calls.append(c)
            ans2, s2, err = _parse(c.get("text") or "")
            if err is None:
                err = P.check(s2)
            if err is None:
                checked, s = P.last, s2; ans = {**ans, **{k: v for k, v in ans2.items() if v}}
        if err is not None:
            errors.append(err)
        return {"strategy": s, "hypothesis": ans.get("hypothesis"), "differs": ans.get("differs_from_earlier"), "calls": calls,
                "valid": err is None, "repaired": len(calls) > 1, "errors": errors, "error": err, "checked": checked}

    def one_row(self, r: dict) -> str:
        return PR.history_table([visible(r)]).split("\n", 2)[-1]

    def critique(self, r: dict) -> dict | None:
        critic = self.critics.get(r["member"])
        if critic not in self.members:
            return None
        c = self.chat(self.members[critic]["client"], critic, "critique", CRITIC,
                      f"THE STRATEGY ({r['member']}'s proposal #{r['n']})\nhypothesis: {r.get('hypothesis')}\n{json.dumps(r['strategy'])}\n\n"
                      f"DEVELOPMENT RESULTS\n{self.one_row(r)}")
        self.log_calls([c], r["n"])
        o = _obj(c.get("text") or "")
        return dict(o, score=score_of(o.get("score")), by=critic)

    def rebut(self, r: dict) -> dict:
        c = self.chat(self.members[r["member"]]["client"], r["member"], "rebuttal", REBUT,
                      f"YOUR STRATEGY #{r['n']}\nhypothesis: {r.get('hypothesis')}\n{json.dumps(r['strategy'])}\n\nDEVELOPMENT RESULTS\n{self.one_row(r)}\n\n"
                      f"THE CRITIQUE ({r['critique'].get('by')})\n{json.dumps({k: v for k, v in r['critique'].items() if k != 'by'})}")
        self.log_calls([c], r["n"])
        return _obj(c.get("text") or "")

    def orchestrate(self, rows: list[dict] | None = None) -> dict:
        roles = ", ".join(f'"{k}": "<task>"' for k in self.members)
        ml = ("\nMembers can also propose model strategies (a LightGBM or ridge model over features and formulas, retrained walk-forward). "
              "Each takes minutes to evaluate and adds more freedom to overfit: assign a model task only when several inputs already look "
              "useful, at most one per round, usually to the refiner, naming the inputs to combine.") if self.P.ml else ""
        system = LEAD.format(members="; ".join(f"{k} ({m['id']})" for k, m in self.members.items()), roles=roles, ml=ml)
        parts = [f"RESEARCH BRIEF\n{self.brief}", self.lead_knowledge or self.knowledge,
                 f"THE COUNCIL'S STRATEGIES IN THIS CAMPAIGN (development period only)\n{PR.history_table([visible(r) for r in self.P.rows], limit=self.lead_rows)}"]
        if rows:
            L = ["THIS ROUND"]
            for r in rows:
                L.append(f"#{r['n']} by {r['member']} ({r.get('model')}): {r['status']}" + (f", {r['stage']}" if r.get("stage") else "")
                         + (" -- ELIGIBLE" if r.get("eligible") else ""))
                cr, rb = r.get("critique") or {}, r.get("rebuttal") or {}
                if cr:
                    L.append(f"   critic ({cr.get('by')}): score {cr.get('score')}/100; " + "; ".join(str(x) for x in cr.get("concerns") or [])[:500]
                             + (f"; fix: {str(cr.get('fix'))[:200]}" if cr.get("fix") else ""))
                if rb:
                    L.append(f"   author's answer: {str(rb.get('response', ''))[:400]}" + (" (concedes)" if rb.get("concede") is True else ""))
            parts.append("\n".join(L))
            parts.append("Decide which ELIGIBLE strategies to send, and set each member's next task.")
        else:
            parts.append("This is the start of the campaign: set each member's first task (send is empty).")
        c = self.chat(self.lead, "orchestrator", "orchestrate", system, "\n\n".join(p for p in parts if p))
        self.log_calls([c])
        d = _obj(c.get("text") or "")
        if not d:
            d = {"error": c.get("error") or "the orchestrator's answer was not valid JSON"}
        return d

    # ---------------------------------------------------------------- a round
    def one_round(self) -> dict:
        P = self.P; self.round += 1; t0 = time.time()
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
        rows = []
        for a in answers:                                                    # backtests one at a time (they share the panels)
            p = self.vet(a)
            rows.append(P.evaluate(p, {"member": a["role"], "model": self.members[a["role"]]["id"], "round": self.round, "task": a["task"]}))
        valid = [r for r in rows if r["status"] == "ok"]
        for r, f in [(r, self.pool.submit(self.critique, r)) for r in valid]:
            r["critique"] = f.result()
        for r, f in [(r, self.pool.submit(self.rebut, r)) for r in valid if r.get("eligible") and r.get("critique")]:
            r["rebuttal"] = f.result()
        elig = [r["n"] for r in rows if r.get("eligible")]
        d = self.orchestrate(rows) if rows else {"next": plan}
        if "error" in d:                                                     # the lead failed: the mechanical rule decides
            send, hold = set(elig), {}
        else:
            raw_send = d.get("send") if isinstance(d.get("send"), list) else ([d["send"]] if isinstance(d.get("send"), (str, int)) else [])
            num = lambda x: int(str(x).strip().lstrip("#")) if str(x).strip().lstrip("#").isdigit() else None
            send = {num(x) for x in raw_send if num(x) in elig}
            hold = {str(num(k)): str(v) for k, v in (d.get("hold") or {}).items() if num(k) is not None} if isinstance(d.get("hold"), dict) else {}
        sent = []
        for r in rows:
            if not r.get("eligible"):
                continue
            again = [s for s in sent if f"#{s}" in r.get("same_idea", [])] + ([r["n"]] if r["family"] in P.confirmed else [])
            if r["n"] in send and again:
                r["stage"] = f"development only (same idea as #{again[0]}, sent this round)"
            elif r["n"] in send:
                P.confirm(r); sent.append(r["n"])
            else:
                why = hold.get(str(r["n"]), "not chosen")
                r["held"] = why; r["stage"] = f"development only (passed the gate; the research lead held it back: {why[:200]})"
        for r in rows:
            P.save(r, t0)
        self.plan = d.get("next") if isinstance(d.get("next"), dict) and d.get("next") else plan
        rec = {"round": self.round, "tasks": plan, "proposals": [r["n"] for r in rows], "by": {r["n"]: r["member"] for r in rows},
               "eligible": elig, "sent": sent, "held": {r["n"]: r["held"] for r in rows if r.get("held")}, "notes": d.get("notes"),
               "lead_error": d.get("error"), "next": self.plan, "pending": sorted(self.pending), "spent": round(P.spent, 4),
               "seconds": round(time.time() - t0, 1)}
        with open(self.p_rounds, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        P.log(f"round {self.round}: {len(rows)} proposals, eligible {elig}, sent {sent}" + (f", lead error: {d['error'][:100]}" if d.get("error") else "")
              + f" | ${P.spent:.2f}")
        return rec

    def run(self, max_rounds: int | None = None, max_empty: int = 3) -> dict:
        P = self.P
        check_holdout(P.cfg)
        if P.cfg.get("kb"):
            P.knowledge()                                                     # sets self.knowledge
            if getattr(P, "view", None) is not None:
                self.lead_knowledge = P.view.digest(self.lead_chars, P.idea_corr, top=6, worst=3, insights=3)
        with open(os.path.join(P.out, "config.json"), "w") as f:
            json.dump({**P.cfg, "scheme": P.scheme, "proposer": "council"}, f, indent=1, default=str)
        if not self.plan:
            d = self.orchestrate(); self.plan = d.get("next") or {}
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
                    empty = empty + 1 if not any(P.rows[n - 1]["status"] == "ok" for n in rec["proposals"]) else 0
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
        if P.kb is not None:
            P.kb.sync(P.cfg["kb"].get("sources", []), P.cfg["kb"].get("pilots", []))
        return {"stop": stop, "rounds": self.round, "proposals": len(P.rows), "spent": round(P.spent, 4)}
