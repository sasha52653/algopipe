"""The council on the mechanism tree (pilot.mech): each round a deterministic scheduler gives every member one move on
one node; claims are tested at the level of the signal, coherent claims are implemented through the idea pipeline
(grid, walk-forward tuner, gate, one validation shot per claim). No orchestrator model: the tree decides what is next.

Before the first round the council reads the venue's own documentation into a mechanics brief (pilot.brief), the
literature digest (pilot.scout) and, when the machine screen has been run (pilot.enumerate), its unexplained survivors."""
from __future__ import annotations
import json, os, re, threading, time
import numpy as np
from bt import execution as EX
from bt.strategy import expr as E
from bt.util import to_ns, BAR_NS
from .loop import judge_windows as LP_judge_windows
from . import proposers as PR, mech as M, tune as TU, scout as SCOUT, brief as BR, enumerate as EN, observe as OB
from .council import Council, _obj, advance_round
from .desk import DATA_ANSWER
from . import council as CO
from .loop import visible, dev_window, ic_profile, tf_configs, timeframe_lines

REPAIR_CLAIM = """The claim below was rejected. Fix only what the error requires and keep the claim.
Answer with one JSON object in the same format, with every key (claim, origin, source, mechanism, predictions)."""


READER = """You check a quantitative researcher's work before it is measured. Below are the reference of a formula language and one CLAIM: its mechanism and its predictions (each a text and the formula that will be measured). For each prediction listed under CHECK, decide whether the formula tests what its text and the mechanism say. Do not judge whether the idea is good; only whether the formula expresses it. Typical faults: the formula reduces to something simpler than the text (two legs that add up to plain momentum); a condition that almost every coin-bar passes, or none; a threshold in the wrong units; the wrong sign; an element of the text that is missing (a hedge, a volatility scaling, a floor at zero); a zero where a missing value was meant, so that excluded bars still enter an average or a correlation; a ranking restricted to a subset when the text says the whole universe; a lookback or holding period that is not the one in the text; text and mechanism that contradict each other.

The tests: "cross" ranks all coins by the formula each bar, long the top fifth and short the bottom fifth, held `hold` bars. "timing" takes the SIGN of the formula as a position in each coin (0/0 = no position), held `hold` bars; "hedge": true hedges each trade with BTC. "trade" enters on the sign at the next bar's open and leaves by the "exit" rules. "spread" trades the gap between leg a and leg b (z-score of log A - beta x log B) by its "spread" numbers, reverting to the mean or following the gap; its formula is only the CONDITION for entering. "expect": "low" means the opposite positions are predicted to earn; "none" that nothing is. Lookbacks are in BARS of the stated timeframe; $NAME values come from the grid.

Answer with one JSON object and nothing else:
{"predictions": [{"id": "<id>", "verdict": "faithful|minor|changes_the_test", "issues": ["<each concrete difference, in one sentence>"]}]}
Use "changes_the_test" only when a result for this formula would not tell whether the text is true."""
REVISE = """Before your claim is measured, an independent reader compared each formula with its text. For the predictions below the reader found that the formula does not test what the text says. Correct the formulas (or the texts, if the formula is what you meant) and answer again with the WHOLE claim in the same JSON format, every key and every prediction. If you are certain a formula is right as it stands, keep it; the measurement will go ahead with what you answer now."""


class MechCouncil(Council):
    kind = "council"

    def __init__(self, pilot, spec: dict, brief: str, key_file: str | None = None):
        super().__init__(pilot, spec, brief, key_file)
        mk = lambda m: CO.Client(dict(m, key_file=m.get("key_file") or key_file))
        self.init_desk(spec, mk)
        if self.desk:
            self.system = self.system + "\n\n" + DATA_ANSWER
        cfg = pilot.cfg
        self.ms = M.spec_of(cfg); self.tree = M.Tree(cfg["tree"]["path"])
        self.reader = mk(spec["reader"]) if spec.get("reader") else None        # an outside reader of every claim's formulas, before they are measured
        tfs = tf_configs(cfg); ml = next((t.get("ml") for t in tfs.values() if t.get("ml")), None)
        head, sep, _ = PR.system_prompt(ml, next(iter(tfs)), timeframe_lines(cfg)).rpartition("Answer with one JSON object and nothing else:")
        self.system_claim = (head if sep else self.system + "\n\n") + M.CLAIM_ANSWER.format(max_variants=self.ms["max_variants"], t1=M.z_needed(1, self.ms["base_p"]), majors=", ".join(self.ms["majors"]))
        tr = cfg.get("tree") or {}
        self.g_rep, self.g_conf = dict(tr.get("replicate") or {}), dict(tr.get("confirm") or {})      # {bar: {"data", "from", "to", "label"}}
        self.check_gates(tfs)
        r0, c0 = next(iter(self.g_rep.values()), None), next(iter(self.g_conf.values()), None)
        self.system_claim += "\n\n" + M.gates_text(self.ms, r0, c0) + "\n\n" + M.NEED
        self.obs = OB.spec_of(tr)                                             # the members' sessions with the data (tree.observe), or None
        if self.obs:
            other = f" ({r0['label']})" if r0 and r0.get("label") else ""
            self.obs.setdefault("other", "binance")
            self.system_claim += "\n\n" + OB.PROMPT.format(steps=self.obs["steps"], queries=self.obs["queries"], claims=self.obs["claims"], notes=self.obs["notes"], other=other, venue=self.obs["other"])
        self.data_lock = threading.RLock()                                    # the panels and their feature caches are shared: one reader at a time
        self.p_obs = os.path.join(self.tree.dir, "observations.jsonl")
        self.closed = {}                                                      # main formulas closed by later data, in this tree and in earlier ones (tree.closed_from)
        for path in [cfg["tree"]["path"]] + list(tr.get("closed_from") or []):
            try:
                self.closed.update((self.tree if path == cfg["tree"]["path"] else M.Tree.__new__(M.Tree)._read(path)).closed_formulas())
            except Exception as e:                                            # noqa: BLE001 - an unreadable earlier tree does not stop the campaign
                pilot.log(f"closed formulas of {path}: {type(e).__name__}: {str(e)[:120]}")
        self.system = self.system + "\n\n" + M.IMPLEMENT + "\n\n" + M.NEED
        self.p_needs = os.path.join(self.tree.dir, "engine_requests.jsonl")
        self.briefer = mk(spec["briefer"]) if spec.get("briefer") else self.scout
        self.mechanics: list = []; self.anomalies: list = []
        self.p_claims = os.path.join(pilot.out, "claims.jsonl")
        self.dead_rounds = 0

    def check_gates(self, tfs: dict) -> None:
        """The replication data may not reach past the development window, and the confirmation window lies between the
        development window and the validation windows: neither check may show anyone a period that judges strategies."""
        for bar, g in self.g_rep.items():
            if bar not in tfs or to_ns(g["to"]) > to_ns(tfs[bar]["dev"]["to"]):
                raise ValueError(f"tree.replicate[{bar}] must be a timeframe of the campaign and end by its development window's end")
        for bar, g in self.g_conf.items():
            if bar not in tfs:
                raise ValueError(f"tree.confirm[{bar}] is not a timeframe of the campaign")
            for b, sub in tfs.items():                                        # every timeframe's results are seen by every member
                if to_ns(g["from"]) < to_ns(sub["dev"]["to"]) or any(to_ns(a["to"]) > to_ns(g["from"]) for a in sub["dev"].get("also") or []):
                    raise ValueError(f"tree.confirm[{bar}] starts before the {b} development data ends")
                for w in sub["validation"]["windows"] + sub["holdout"]["windows"]:
                    if g.get("final"):                                        # one hidden window for both: the claim's confirmation, then its book judged as a strategy
                        if b == bar and (to_ns(g["from"]), to_ns(g["to"])) != (to_ns(w["from"]), to_ns(w["to"])):
                            raise ValueError(f"tree.confirm[{bar}] is final: it must be the {b} window {w['name']} exactly")
                    elif to_ns(g["to"]) > to_ns(w["from"]):
                        raise ValueError(f"tree.confirm[{bar}] reaches into the {b} window {w['name']}")

    # ---------------------------------------------------------------- no orchestrator model
    def orchestrate(self, rows=None, notes=None) -> dict:
        return {"notes": None, "next": {"scheduler": "the mechanism tree"}}

    def prepare(self):
        P = self.P; sp = P.cfg.get("mechanics")
        if sp is not None and sp is not False and self.briefer is not None and not self.mechanics:
            def chat(system, user):
                c = self.chat(self.briefer, "briefer", "mechanics", system, user); self.log_calls([c])
                return c.get("text") or ""
            try:
                self.mechanics = BR.run(sp if isinstance(sp, dict) else {}, os.path.join(self.tree.dir, "mechanics.json"), chat, P.log)
            except Exception as e:                                            # noqa: BLE001 - the campaign runs without the brief
                P.log(f"mechanics brief failed: {type(e).__name__}: {str(e)[:200]}")
        self.anomalies = EN.load(self.tree.dir, P.bars)
        P.log(f"tree: {len(self.tree.claims)} claims from earlier campaigns, {len(self.mechanics)} venue rules, {len(self.anomalies)} anomalies")

    def run(self, max_rounds: int | None = None, max_empty: int = 4) -> dict:
        self.prepare()
        return super().run(max_rounds, max_empty)

    # ---------------------------------------------------------------- measuring predictions
    def parse(self, expr: str, bar: str):
        return E.parse(expr, int(86400 * 10**9 // BAR_NS[bar]))

    def measure(self, preds: list[dict], on: dict | None = None, detail: bool = False) -> dict:
        """{id: [each variant's result]} for the predictions, on their timeframes' development data, or on other data
        (on: {"data", "from", "to"}: the other exchange, the confirmation window), where a timing test needs fewer trades."""
        P, out = self.P, {}
        mt, mc = int(self.ms["min_trades"]), int(self.ms["min_clusters"])
        if on is not None:
            mt, mc = max(15, mt // 3), max(8, mc // 2)
        for bar in dict.fromkeys(p["bar"] for p in preds):
            P.use(bar)
            cx = P.sess.context(on["data"] if on else P.dk, {"universe": dict(self.ms["universe"])}); mv = cx.panel; w = on or dev_window(P.tcfg)
            rows = (mv.times >= to_ns(w["from"])) & (mv.times < to_ns(w["to"]))
            fee, slip = EX.cost_rates(P.ex, list(mv.instruments)); cost = float(np.median(fee + slip)) if len(fee) else 0.0
            bpy = 365 * 86400 * 10**9 / BAR_NS[bar]; fund = mv["funding"] if "funding" in mv.fields else None
            keep = set(cx.cache)
            for p in (q for q in preds if q["bar"] == bar):
                res = []
                for combo, ex in M.variants(p):
                    for k in [k for k in cx.cache if k not in keep]:
                        del cx.cache[k]
                    try:
                        x = np.asarray(E.evaluate(E.parse(ex, cx.bpd), cx), float)
                        if x.shape != mv["close"].shape:
                            x = np.broadcast_to(x, mv["close"].shape).copy()
                    except Exception as e:                                    # noqa: BLE001
                        res += [{"combo": combo, "hold": h, "error": f"{type(e).__name__}: {str(e)[:160]}"} for h in p["hold"]]; continue
                    uni = cx.universe
                    if p.get("coins"):                                        # the named coins only
                        cm = M.coin_columns(mv.instruments, p["coins"])
                        if not cm.any():
                            res += [{"combo": combo, "hold": h, "error": "none of the named coins is in this data"} for h in p["hold"]]; continue
                        uni = uni & cm[None, :]
                    um = uni & rows[:, None]; sel = um & np.isfinite(x) & ((x != 0) | (p["test"] == "cross"))
                    cov = {"cover": round(float(sel.sum() / max(um.sum(), 1)), 5), "cover_coins": int(sel.any(0).sum())}
                    n0 = len(res)
                    if p["test"] == "spread":
                        sp = M.spread_of(p, combo); bpd = 86400 * 10**9 / BAR_NS[bar]
                        try:
                            ia, ib = M.leg_columns(mv.instruments, p["legs"]); cond = np.isfinite(x[:, ia[0]]) & (x[:, ia[0]] > 0)
                            r = M.spread_profile(mv["open"], mv["close"], ia, ib, cond, rows, sp, cost, fund, bars_per_day=bpd, min_trades=mt, min_clusters=mc, detail=detail)
                            if r and "_ti" in r:
                                r["_time"] = mv.times[r.pop("_ti")]
                            cov = {"cover": round(float(cond[rows].mean()), 5) if rows.any() else 0.0, "cover_coins": len(ia) + len(ib)}
                        except Exception as e:                                # noqa: BLE001
                            r = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                        res.append({"combo": combo, "hold": int(sp["limit"]), **(r or {"error": "the limit is longer than the data"}), **cov}); continue
                    if p["test"] == "trade":
                        xe = M.exit_of(p, combo); bpd = 86400 * 10**9 / BAR_NS[bar]
                        try:
                            r = M.trade_profile(x, mv["open"], mv["high"], mv["low"], mv["close"], uni, rows, xe, cost, fund, bars_per_day=bpd,
                                                vol=M.daily_vol(mv["close"], bpd) if xe.get("unit") == "vol" else None, min_trades=mt, min_clusters=mc, detail=detail)
                            if r and "_ti" in r:
                                r["_time"] = mv.times[r.pop("_ti")]
                        except Exception as e:                                # noqa: BLE001
                            r = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                        res.append({"combo": combo, "hold": int(xe["limit"]), **(r or {"error": "the limit is longer than the data"}), **cov}); continue
                    for h in p["hold"]:
                        if p["test"] == "cross":
                            pr = ic_profile(x, mv["close"], cx.universe, rows, horizons=(h,), cost=cost, bars_per_year=bpy, funding=fund, detail=detail); r = pr.get(h)
                            res.append({"combo": combo, "hold": h, "t": r[6], "t_gross": r[1], "t_low": r[7], "gross": r[2], "cost": r[3], "net": r[4]} if r and r[6] is not None else
                                       {"combo": combo, "hold": h, "error": "fewer than 10 coins with a value on most bars"})
                            if ("each", h) in pr:                             # detail (cross tests): each period's first bar and both books' net returns
                                si, a_, b_ = pr[("each", h)]; res[-1].update(_time=mv.times[si], _net=a_, _net_low=b_)
                        else:
                            hg = None
                            if p.get("hedge"):                                # each trade against the factor (BTC), sized by the coin's beta at the bar
                                fi = cx.fi; hg = (np.asarray(cx.get("beta"), float), M.forward(mv["close"][:, fi], fund[:, fi] if fund is not None else None, h))
                            r = M.timing_profile(x, mv["close"], uni, rows, h, cost, fund, bars_per_day=86400 * 10**9 / BAR_NS[bar],
                                                 min_trades=mt, min_clusters=mc, hedge=hg, detail=detail)
                            if r and "_ti" in r:                              # detail (timing tests): each trade's entry time, not its row
                                r["_time"] = mv.times[r.pop("_ti")]
                            res.append({"combo": combo, "hold": h, **(r or {"error": "the hold is longer than the data"})})
                    for r_ in res[n0:]:
                        r_.update(cov)
                out[p["id"]] = res
            for k in [k for k in cx.cache if k not in keep]:
                del cx.cache[k]
        return out

    def test_claim(self, c: dict, changed: list[str]) -> None:
        """Measure the changed predictions, judge every prediction and set the claim's coherence and status."""
        ps = c["predictions"]
        res = self.measure([ps[i] for i in changed])
        extra = float(self.ms["data_extra_t"]) if c["origin"] == "data" else 0.0
        for i in changed:
            ps[i]["attempts"] = int(ps[i].get("attempts", 0)) + 1; ps[i]["raw"] = res[i]
        for p in sorted(ps.values(), key=lambda p: bool(p.get("vs"))):        # a comparison is judged after its target
            if "raw" not in p:
                continue
            tries = p.get("attempts", 1) + (int(c.get("looks", 0)) if p["kind"] == "main" else 0)        # counted queries are tries too
            need = (M.main_bar(self.ms, len(self.tree.claims), tries, p) if p["kind"] == "main" else M.z_needed(tries, self.ms["base_p"])) + extra
            p["result"] = M.judge(p, p["raw"], need, self.ms, (ps.get(p.get("vs")) or {}).get("result"))
        c["measured"] = int(c.get("measured", 0)) + 1
        co = c["coherence"] = M.coherence(c, self.ms)
        main = next(p for p in ps.values() if p["kind"] == "main"); mr = main.get("result") or {}
        if co["ok"]:
            c["status"] = "coherent"
        elif mr.get("state") in ("fails", "untestable") and ((mr.get("med_t") or 0.0) < float(self.ms["near_t"]) or c["measured"] >= int(self.ms["max_measure"])):
            c["status"] = "refuted"
        elif c["measured"] >= int(self.ms["max_measure"]):
            c["status"] = "refuted"
        else:
            c["status"] = "open"

    def run_gates(self, c: dict) -> None:
        """A newly coherent claim's two checks, each run once: its main prediction, unchanged, on the other exchange
        (absent there: closed as unreplicated) and on the confirmation window (failed: closed as unconfirmed; a claim that
        could not be replicated needs a higher t there). The confirmation's numbers stay in the tree's file; no prompt shows them."""
        main = next(p for p in c["predictions"].values() if p["kind"] == "main"); bar = main["bar"]; P = self.P
        rp, cf = self.g_rep.get(bar), self.g_conf.get(bar)
        try:
            if rp and "replication" not in c:
                g = M.gate(main, self.measure([main], rp)[main["id"]], float(self.ms["rep_t"]), float(self.ms["rep_share"]))
                c["replication"] = {**g, "on": rp.get("label") or rp["data"]}
                if g["state"] == "fails" or (g["state"] == "na" and self.ms.get("rep_required")):      # rep_required: the other exchange is where it trades
                    c["status"] = "unreplicated"
            if cf and c["status"] == "coherent" and "confirmation" not in c:
                alone = not rp or c["replication"]["state"] != "holds"
                g = M.gate(main, self.measure([main], cf)[main["id"]], float(self.ms["confirm_t_alone" if alone else "confirm_t"]), float(self.ms["confirm_share"]))
                c["confirmation"] = g
                if g["state"] != "holds":                                     # fails, or could not be measured there: closed either way
                    c["status"] = "unconfirmed"
        except Exception as e:                                                # a check that could not run is not a check passed
            c["status"] = "open"; c["gate_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            raise
        finally:
            P.use(bar); P.keep_panels(set())                                  # the other panels are not needed until the next coherent claim
        P.log(f"  claim {c['id']} checks: replication {(c.get('replication') or {}).get('state', '-')}"
              + (f" (t {c['replication'].get('med_t')})" if (c.get("replication") or {}).get("med_t") is not None else "")
              + f", confirmation {(c.get('confirmation') or {}).get('state', '-')} -> {c['status']}")

    def cleared(self, c: dict) -> bool:
        """Every check this tree requires of the claim has an explicit pass on record (an unmeasured check is not one;
        a main prediction the other exchange cannot compute counts only where replication is not required)."""
        if c["status"] != "coherent":
            return False
        bar = next(p for p in c["predictions"].values() if p["kind"] == "main")["bar"]
        rs = (c.get("replication") or {}).get("state")
        if self.g_rep.get(bar) and rs not in (("holds",) if self.ms.get("rep_required") else ("holds", "na")):
            return False
        return not self.g_conf.get(bar) or M.confirmed(c)

    # ---------------------------------------------------------------- the moves
    def task_text(self, mv: dict) -> str:
        t = self.tree
        if mv["kind"] == "claim":
            src = {"venue": "that follows from a rule in VENUE MECHANICS (name it: \"origin\": \"venue\", \"source\": \"M<n>\"): whom does the rule force to trade, and when?",
                   "literature": "built on a paper in IDEAS FROM THE LITERATURE whose data is held (\"origin\": \"literature\", \"source\": \"arXiv:<id>\")",
                   "knowledge": "from your knowledge of how leveraged perpetual-futures markets work (\"origin\": \"knowledge\"); prefer a mechanism specific enough "
                                "that most traders would not have tested it"}[mv["origin"]]
            if mv.get("parent"):
                pc = t.claims[mv["parent"]]
                return (f"MOVE: new claim, grown from the tree. Claim {pc['id']} \"{pc['name']}\" (shown in full in THE TREE) came close on development but did not "
                        "hold. Propose a NEW claim that its results point to: what the parent's measurements suggest is really going on (a narrower state in which "
                        "the forcing is real, the mechanism's other consequence, the opposite side of the same trade, or what its failed placebo reveals). It is "
                        "a different claim with its own mechanism and name, not the parent measured again"
                        + (": use your steps to check with free queries what distinguishes the cases where the parent's effect showed." if self.obs else "."))
            if mv["origin"] == "literature" and self.obs:
                src = ("built on a paper (\"origin\": \"literature\", \"source\": \"arXiv:<id>\"): FIRST search arXiv with one or two \"papers\" queries of your own choosing "
                       "(what the tree has not tried, or what would explain what it found), then build the claim on a paper you found or on one in IDEAS FROM THE LITERATURE; "
                       "the data it needs must be held")
            fo = next((f["text"] for f in M.foci_of(self.ms) if f["name"] == mv.get("focus")), "")
            return (f"MOVE: new claim. Propose a NEW claim {src}. " + (f"WHERE TO LOOK this round: {fo}. " if fo else "") + f"It must not repeat a claim in THE TREE (any status, also refuted ones) under another name; "
                    "the predictions must be testable with the data held.")
        if mv["kind"] == "explain":
            a = mv["anomaly"]
            return (f"MOVE: explain an anomaly. The machine screen (every input, transform and condition, tested blindly) found this on {a['bar']} development data: "
                    f"`{a['formula']}`: {a['direction']}, held {a['h']} bars, {a['net']:.0f}%/yr after costs (t {abs(a['t']):.1f}, direction held in {a['years_held']} of {a['years']} years). "
                    "It has no explanation yet, and a pattern without a mechanism is probably noise. If a mechanism would plausibly produce it, state it as a claim "
                    f"(\"origin\": \"data\", \"source\": \"{a['formula']}\"): the main prediction may use this formula, the side predictions and the placebo must use OTHER "
                    "inputs or conditions that the mechanism implies. If nothing plausible explains it, answer {\"claim\": null, \"pass\": \"<why>\"}.")
        c = t.claims[mv["claim"]]
        if mv["kind"] == "remeasure":
            return f"MOVE: measure again claim {c['id']} \"{c['name']}\" (shown in full in THE TREE). {M.REMEASURE}"
        main = next(p for p in c["predictions"].values() if p["kind"] == "main")
        low = (" DIRECTION: the main prediction expects LOW values of its formula to outperform, and a top_bottom book is LONG the HIGHEST scores: "
               "the strategy's score must be the NEGATIVE of that formula (0 - (...)), or the book trades the claim upside down.") if main["expect"] == "low" else ""
        return (f"MOVE: implement claim {c['id']} \"{c['name']}\" (coherent; shown in full in THE TREE) as an idea with a grid; \"idea\": \"{c['name']}\". "
                f"The change to make: {M.MOVES[mv['move']]}." + low)

    def run_queries(self, qs: list, who: dict) -> tuple[list[str], int, str]:
        """A step's queries on development data: (each result as text, how many were counted, a note)."""
        P = self.P; qs = [q for q in qs if q is not None]; note = ""
        if len(qs) > int(self.obs["queries"]):
            note = f"only the first {self.obs['queries']} queries of a step are run"; qs = qs[:int(self.obs["queries"])]
        out, counted = [], 0
        for q in qs:
            err = OB.check(q, P.bars, self.parse, self.ms)
            if err:
                out.append(f"[query] {json.dumps(q)[:300]}\n  NOT RUN: {err}"); continue
            t0 = time.time()
            try:
                if q["kind"] == "papers":
                    r = OB.papers(q["query"], int(self.obs["papers"])); time.sleep(3.1)       # arXiv asks for a pause between calls
                else:
                    with self.data_lock:
                        r = self.query(q)
            except Exception as e:                                            # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            c = (q["kind"] in OB.COUNTED and isinstance(r, dict) and not r.get("error")
                 and any(isinstance(v, dict) and not v.get("error") for v in r.values()))        # a query that returned no result is not a look
            counted += int(c); out.append(OB.text(q, r))
            with open(self.p_obs, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "campaign": P.campaign, "round": self.round, **who, "query": q, "counted": c,
                                    "result": r if q["kind"] != "papers" else [x["id"] for x in r] if isinstance(r, list) else r, "seconds": round(time.time() - t0, 1)}, default=float) + "\n")
        return out, counted, note

    def coin_names(self) -> set:
        """The coins of the development data (what a spread's legs may name)."""
        from bt.data.panel import asset_of
        P = self.P; P.use(P.bars[0])
        return {asset_of(i, {}).upper() for i in P.sess.context(P.dk, {"universe": dict(self.ms["universe"])}).panel.instruments}

    def query(self, q: dict):
        """One data query on the timeframe's development window (or the other exchange's, venue binance)."""
        P = self.P; bar = q["bar"]; P.use(bar)
        on = None
        if q.get("venue") not in (None, P.datas[P.dk]["venue"]):               # the other exchange's development data
            on = self.g_rep.get(bar)
            if not on or (P.cfg.get("tree") or {}).get("replicate_private"):   # replicate_private: the replication data is a test, not material
                return {"error": "this campaign holds no other exchange's data you can query on this timeframe"}
        cx = P.sess.context(on["data"] if on else P.dk, {"universe": dict(self.ms["universe"])}); mv = cx.panel; w = on or dev_window(P.tcfg)
        rows = (mv.times >= to_ns(w["from"])) & (mv.times < to_ns(w["to"])); bpd = int(86400 * 10**9 // BAR_NS[bar])
        keep = set(cx.cache)
        try:
            ev = lambda e: np.broadcast_to(np.asarray(E.evaluate(E.parse(e, cx.bpd), cx), float), mv["close"].shape)
            x = ev(q["expr"]); k = q["kind"]; uni = cx.universe
            if q.get("coins"):
                cm = M.coin_columns(mv.instruments, q["coins"])
                if not cm.any():
                    return {"error": "none of the named coins is in this data"}
                uni = uni & cm[None, :]
            if k == "describe":
                return OB.describe(x, uni, rows, mv.times, bpd)
            if k == "count":
                return OB.count(x, uni, rows, mv.times, bpd)
            if k == "relate":
                return OB.relate(x, ev(q["expr2"]), uni, rows)
            fee, slip = EX.cost_rates(P.ex, list(mv.instruments)); cost = float(np.median(fee + slip)) if len(fee) else 0.0
            fund = mv["funding"] if "funding" in mv.fields else None
            if k == "sort":
                return OB.sort(x, mv["close"], uni, rows, q["hold"], cost, 365 * 86400 * 10**9 / BAR_NS[bar], fund)
            if k == "trade":
                return OB.trade(x, mv["open"], mv["high"], mv["low"], mv["close"], uni, rows, q["exit"], cost, 86400 * 10**9 / BAR_NS[bar], fund)
            if k == "spread":
                ia, ib = M.leg_columns(mv.instruments, q["legs"]); cond = np.isfinite(x[:, ia[0]]) & (x[:, ia[0]] > 0)
                sp = {**q["spread"], "direction": q["spread"].get("direction", "revert")}
                return {int(sp["limit"]): M.spread_profile(mv["open"], mv["close"], ia, ib, cond, rows, sp, cost, fund, bars_per_day=86400 * 10**9 / BAR_NS[bar], min_trades=15, min_clusters=8)
                        or {"error": "the limit is longer than the data"}}
            return OB.event(x, mv["close"], uni, rows, q["hold"], cost, bpd, fund)
        finally:
            for kk in [kk for kk in cx.cache if kk not in keep]:
                del cx.cache[kk]

    def session(self, role: str, purpose: str, system: str, user: str, who: dict) -> dict:
        """A member's turn as a session with the data: steps of queries and their results, then the final answer.
        Returns the final call with the session's cost, its steps and the number of counted queries ("looks")."""
        client = self.members[role]["client"]; S = int((self.obs.get("steps_by") or {}).get(role, self.obs["steps"])); steps, cost, looks, calls = [], 0.0, 0, 0
        for i in range(1, S + 1):
            last = i == S
            tail = (f"STEP {i} OF {S}. " + ("This is your LAST step: give your final answer now (no more queries)." if last else
                                         "Answer with {\"observe\": [...]} to ask the data, or with your final answer."))
            c = self.chat(client, role, purpose, system, "\n\n".join(x for x in (user, OB.session_text(steps), tail) if x))
            cost += float(c.get("cost") or 0.0); calls += 1
            o = _obj(c.get("text") or "") if not c.get("error") else {}
            if last or c.get("error") or not isinstance(o.get("observe"), list) or not o["observe"]:
                return dict(c, cost=cost, steps=len(steps), looks=looks, calls=calls)
            res, n, note = self.run_queries(o["observe"], {"member": role, **who})
            looks += n; steps.append({"results": res, "note": note})
        return dict(c, cost=cost, steps=len(steps), looks=looks, calls=calls)

    def ask_move(self, role: str, mv: dict, hist: list[dict]) -> dict:
        P = self.P; impl = mv["kind"] == "implement"
        parts = [f"RESEARCH BRIEF\n{self.brief}", self.knowledge if impl else "", BR.text(self.mechanics), SCOUT.text(self.literature),
                 getattr(P, "screen_text", ""), self.desk_text() if self.desk else "", M.needs_text(self.p_needs), M.tree_text(self.tree, mv.get("claim"))]
        if impl:
            parts += [TU.ideas_text(P.rows), f"THE COUNCIL'S STRATEGIES IN THIS CAMPAIGN (development period only)\n{PR.history_table(hist, limit=30)}"]
        task = self.task_text(mv)
        if self.ms.get("trial_bar") and not impl:
            n = len(self.tree.claims) + (mv["kind"] != "remeasure")
            task += (f"\nTHE BAR NOW: this tree has measured {len(self.tree.claims)} claims, and the best of that many worthless ideas would reach t {M.luck_bar(n):.2f} by luck. "
                     f"A main prediction must reach a median t of at least {M.main_bar(self.ms, n):.2f} (more after counted queries or re-measurement). "
                     "Do not offer an effect you expect to be modest: it cannot pass.")
        parts.append(task + (f"\nThis is the council's idea number {len(hist) + 1} or later." if impl else ""))
        system = self.system if impl else self.system_claim
        user = "\n\n".join(x for x in parts if x)
        if self.obs and not impl:
            call = self.session(role, mv["kind"], system, user, {"move": mv["kind"], "claim": mv.get("claim")})
        else:
            call = self.chat(self.members[role]["client"], role, mv["kind"], system, user)
        return {"role": role, "task": task, "move": mv, "call": call}

    def split(self, a: dict) -> list[dict]:
        """A session's answer as one answer per claim: {"claims": [...]} becomes several (the cost stays on the first);
        the session's counted queries and notes go with each."""
        mv = a["move"]; call = a["call"]; a = dict(a, looks=int(call.get("looks") or 0))
        if mv["kind"] == "implement" or call.get("error"):
            return [a]
        o = _obj(call.get("text") or "")
        a["notes"] = o.get("notes") if isinstance(o.get("notes"), list) else None
        cl = o.get("claims")
        if mv["kind"] != "claim" or not isinstance(cl, list) or not cl:
            return [a]
        cl = [x for x in cl if isinstance(x, dict)][:int((self.obs or OB.DEFAULT)["claims"])]
        return [dict(a, call=dict(call, text=json.dumps(x), cost=call.get("cost") if i == 0 else 0.0), notes=a["notes"] if i == 0 else None) for i, x in enumerate(cl)] or [a]

    def note_need(self, text: str, who: dict) -> None:
        """An answer's "engine_needed": a capability the member says the tools lack, filed for a person to read."""
        try:
            n = (_obj(text or "") or {}).get("engine_needed")
        except Exception:                                                     # noqa: BLE001
            return
        if isinstance(n, dict) and isinstance(n.get("what"), str) and n["what"].strip():
            with open(self.p_needs, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "campaign": self.P.campaign, "round": self.round, **who,
                                    "kind": n.get("kind") if n.get("kind") in ("engine", "data", "venue", "timeframe", "shape") else "engine", "second": bool(n.get("second")),
                                    "what": n["what"].strip()[:400], "why": str(n.get("why") or "").strip()[:600]}) + "\n")
            self.P.log(f"  engine request by {who.get('member')}: {n['what'].strip()[:160]}")

    def event(self, rec: dict) -> None:
        with open(self.p_claims, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "round": self.round, **rec}, default=float) + "\n")

    def read_back(self, ans: dict, only=None) -> tuple[dict, list]:
        """The reader's verdict on the claim's formulas: ({"call"...}, [(id, issues)] for the predictions it says would not
        test their text). A reader that fails or answers badly flags nothing: the claim is measured as written."""
        from . import catalog as CT
        ps = [p for p in ans["predictions"] if only is None or p.get("id") in only]
        mech = ans.get("mechanism"); mech = mech if isinstance(mech, str) else json.dumps(mech)
        line = lambda p: (f"- {p.get('id')} [{p.get('kind')}, {p.get('test')} on {p.get('bar')}, expect {p.get('expect')}" + (", hedged with BTC" if p.get("hedge") else "") + f"]\n  TEXT: {p.get('text', '')}\n  FORMULA: {p.get('expr')}"
                          f"\n  GRID: {json.dumps(p.get('grid') or {})}" + (f"\n  EXIT: {json.dumps(p.get('exit'))}" if p.get("test") == "trade" else f"\n  LEGS: {json.dumps(p.get('legs'))}\n  SPREAD: {json.dumps(p.get('spread'))}" if p.get("test") == "spread" else f"\n  HOLD (bars): {p.get('hold')}")
                          + (f"\n  COINS: {p.get('coins')}" if p.get("coins") else "") + (f"\n  COMPARED WITH: {p.get('vs')}" if p.get("vs") else ""))
        user = (f"THE FORMULA LANGUAGE\n{CT.reference(None)}\n\nINPUTS:\n{CT.features()}\n\nTHE CLAIM: {ans.get('claim')}\nMECHANISM: {str(mech)[:3000]}\n\nCHECK:\n" + "\n".join(line(p) for p in ps))
        c = self.chat(self.reader, "reader", "read-back", READER, user)
        v = _obj(c.get("text") or "") or {}; ids = {p.get("id") for p in ps}
        bad = [(str(x.get("id")), [str(i)[:400] for i in (x.get("issues") or [])][:6]) for x in (v.get("predictions") or [])
               if isinstance(x, dict) and x.get("verdict") == "changes_the_test" and x.get("id") in ids]
        return c, bad

    def take_claim(self, a: dict) -> dict:
        """A claim, an explanation or a new measurement: checked (one repair), measured, judged, recorded in the tree."""
        mv, role, calls, t = a["move"], a["role"], [a["call"]], self.tree
        base = {"member": role, "model": self.members[role]["id"], "move": mv["kind"]}
        old = t.claims[mv["claim"]] if mv["kind"] == "remeasure" else None
        if mv["kind"] == "explain":
            f = mv["anomaly"]["formula"]; t.asked[f] = t.asked.get(f, 0) + 1; base["anomaly"] = f

        def read(text):
            ans = _obj(text or "")
            if not ans:
                return ans, "the answer is not a JSON object"
            if old is not None and ans.get("abandon"):
                return ans, None
            if mv["kind"] == "explain" and ans.get("claim") is None and ans.get("pass"):
                return ans, None
            if old is not None:                                               # the claim stays; predictions are replaced or added by id
                new = [p for p in (ans.get("predictions") or []) if isinstance(p, dict)]
                ids = {p.get("id") for p in new}
                merged = [p for p in old["predictions"].values() if p["id"] not in ids] + new
                ans = {"claim": old["name"], "origin": old["origin"], "source": old.get("source"), "mechanism": old["mechanism"], "predictions": merged, "_new": sorted(ids)}
                if not new:
                    return ans, "no predictions given: give the predictions you measure again (same \"id\") with their new formulas"
            elif mv["kind"] == "explain":
                ans["origin"] = "data"; ans["source"] = mv["anomaly"]["formula"]
            if old is None:
                ans["_parent"] = mv.get("parent"); ans["_looks"] = int(a.get("looks") or 0)
            if "spread_coins" not in self.ms and any(isinstance(p, dict) and p.get("test") == "spread" for p in (ans.get("predictions") or [])):
                self.ms["spread_coins"] = self.coin_names()
            err = M.check_claim(ans, self.P.bars, self.ms, self.parse)
            mt = (self.P.cfg.get("tree") or {}).get("main_test")               # a campaign about one kind of test: the main prediction must be of it
            if err is None and old is None and mt and next(p for p in ans["predictions"] if p["kind"] == "main")["test"] not in mt:
                err = "in this campaign the main prediction's \"test\" must be " + " or ".join(f"\"{x}\"" for x in mt)
            needs = (self.P.cfg.get("tree") or {}).get("main_needs")             # a campaign about new tables: the main prediction must use one
            if err is None and old is None and needs:
                m = next(p for p in ans["predictions"] if p["kind"] == "main")
                if not re.search(r"ext\(\s*name\s*=\s*['\"](" + "|".join(map(re.escape, needs)) + r")['\"]", m["expr"]):
                    err = ("the main prediction must use at least one of this campaign's new tables: " + ", ".join(f"ext(name='{x}', ...)" for x in needs))
            if err is None and old is None and not t.find(ans["claim"]):
                m = next(p for p in ans["predictions"] if p["kind"] == "main")
                dup = self.closed.get((m["bar"], m["test"], M.formula_key(m)))
                if dup:
                    err = (f"the main formula is the one of \"{dup['name']}\", which was already closed by a check on later data ({dup['status']}); "
                           "another lookback or threshold is the same claim: propose a different one")
            if err is None and old is None and t.find(ans["claim"]):
                x = t.find(ans["claim"]); err = f"a claim named \"{x['name']}\" is already in the tree ({x['id']}, {x['status']}): propose a different claim"
            if err is None and old is not None:
                same = [p["id"] for p in ans["predictions"] if p["id"] in old["predictions"] and p["id"] in ans["_new"]
                        and (p["expr"], p.get("grid") or {}, [1] if p["test"] in ("trade", "spread") else p["hold"], p["bar"], p["test"], p.get("exit"), [str(c).upper() for c in p.get("coins") or []],
                            json.dumps(p.get("legs"), sort_keys=True).upper(), json.dumps(p.get("spread"), sort_keys=True))
                        == tuple((old["predictions"][p["id"]].get(k) or ({} if k == "grid" else [] if k == "coins" else None)) for k in ("expr", "grid", "hold", "bar", "test", "exit", "coins"))
                        + (json.dumps(old["predictions"][p["id"]].get("legs"), sort_keys=True).upper(), json.dumps(old["predictions"][p["id"]].get("spread"), sort_keys=True))]
                if same:
                    err = f"prediction {same[0]} is unchanged: a new measurement needs a different formula, timeframe or test"
            return ans, err
        ans, err = read(a["call"].get("text"))
        if a["call"].get("error"):
            err = f"model call failed: {a['call']['error']}"
        errors = []
        if err is not None and self.repairer is not None and (a["call"].get("text") or "").strip() and not a["call"].get("error"):
            errors.append(err)
            c2 = self.chat(self.repairer, "repairer", "repair", self.system_claim, f"{REPAIR_CLAIM}\n\nERROR: {err}\n\nTHE ANSWER:\n{a['call'].get('text', '')[:20000]}")
            calls.append(c2)
            ans, err = read(c2.get("text"))
            if c2.get("error"):
                err = f"repair call failed: {c2['error']}"
        if err is None and self.reader is not None and ans.get("predictions") and not (old is not None and ans.get("abandon")):
            rc, bad = self.read_back(ans, set(ans["_new"]) if old is not None else None); calls.append(rc)
            if bad:                                                           # one revision by the author, then measured as answered
                base["read_back"] = {"flagged": [b[0] for b in bad], "issues": {b[0]: b[1] for b in bad}}
                note = "\n".join(f"- {i}: " + " | ".join(iss) for i, iss in bad)
                prev = json.dumps({k: v for k, v in ans.items() if not k.startswith("_")})[:20000]
                c3 = self.chat(self.members[role]["client"], role, "revise", self.system_claim, f"{REVISE}\n\nTHE READER'S FINDINGS:\n{note}\n\nYOUR CLAIM:\n{prev}")
                calls.append(c3); ans2, err2 = read(c3.get("text"))
                if err2 is None and not c3.get("error") and ans2.get("predictions"):
                    ch = [p["id"] for p in ans2["predictions"] if any(q.get("id") == p.get("id") and (q.get("expr"), q.get("text")) != (p.get("expr"), p.get("text")) for q in ans["predictions"])]
                    ans = ans2; base["read_back"]["revised"] = ch
                else:
                    base["read_back"]["revision_failed"] = str(err2 or c3.get("error"))[:200]
        self.log_calls(calls)
        cost = round(float(sum(c.get("cost") or 0.0 for c in calls)), 5)
        if err is not None:
            if old is not None:                                               # a member that cannot produce a new measurement is not asked for ever
                old["bad_remeasure"] = int(old.get("bad_remeasure", 0)) + 1
            rec = {**base, "status": "invalid", "error": err, "errors": errors + [err], "cost": cost, "claim": old["id"] if old else None}
            self.event(rec); t.save(); return rec
        if old is not None and ans.get("abandon"):
            old["status"] = "abandoned"; old["abandoned"] = str(ans["abandon"])[:400]
            rec = {**base, "status": "abandoned", "claim": old["id"], "name": old["name"], "cost": cost}
            self.event(rec); t.save(); return rec
        if mv["kind"] == "explain" and ans.get("claim") is None:
            rec = {**base, "status": "passed over", "why": str(ans.get("pass"))[:400], "cost": cost}
            self.event(rec); t.save(); return rec
        if old is None:
            c = t.add(ans, {"campaign": self.P.campaign, "round": self.round, "member": role, "model": self.members[role]["id"]})
            changed = []
            for p in ans["predictions"]:
                c["predictions"][p["id"]] = M.clean_prediction(p); changed.append(p["id"])
        else:
            c = old; changed = []
            if a.get("looks"):
                c["looks"] = int(c.get("looks", 0)) + int(a["looks"])
            for p in ans["predictions"]:
                if p["id"] in ans["_new"]:
                    q = M.clean_prediction(p); q["attempts"] = int(c["predictions"].get(p["id"], {}).get("attempts", 0))
                    c["predictions"][p["id"]] = q; changed.append(p["id"])
        t0 = time.time()
        try:
            self.test_claim(c, changed)
            if c["status"] == "coherent":
                self.run_gates(c)
        except Exception as e:                                                # noqa: BLE001 - the claim stays in the tree, unmeasured
            rec = {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}", "claim": c["id"], "name": c["name"], "cost": cost}
            self.event(rec); t.save(); return rec
        t.save()
        rec = {**base, "status": c["status"], "claim": c["id"], "name": c["name"], "origin": c["origin"], "source": c.get("source"), "coherence": c["coherence"],
               "replication": c.get("replication"), "confirmation": ({"state": c["confirmation"]["state"]} if c.get("confirmation") else None),
               "predictions": {i: {k: v for k, v in (p.get("result") or {}).items()} for i, p in c["predictions"].items()}, "measured": changed,
               "repaired": len(calls) > 1, "errors": errors, "cost": cost, "seconds": round(time.time() - t0, 1)}
        self.event(rec)
        self.P.log(f"  claim {c['id']} \"{c['name']}\" [{c['origin']}] by {role}: {c['status']}" + (f" ({c['coherence']['why']})" if c['coherence'].get('why') else "")
                   + f"; main t {(next(p for p in c['predictions'].values() if p['kind'] == 'main').get('result') or {}).get('med_t')}")
        return rec

    def tested_book(self, cid: str) -> dict | None:
        """The book a newly coherent claim was tested as, run through the idea pipeline without a model call."""
        P = self.P; c = self.tree.claims[cid]
        if any(i.get("move") == "tested_book" for i in c["impls"]) or len(P.rows) >= P.n_max or (c["impls"] and not M.confirmed(c)) or not self.cleared(c):
            return None
        main = next(p for p in c["predictions"].values() if p["kind"] == "main")
        P.use(main["bar"]); tu = TU.spec_of(P.cfg) if hasattr(TU, "spec_of") else {}
        jw = LP_judge_windows(P.tcfg)                                          # the book names the exchange it is judged and traded on
        ans = M.tested_book(c, P.datas[(jw[0] if jw else {"data": P.dk})["data"]]["venue"], dict(self.ms["universe"]), int((tu or {}).get("min_variants", 4)), int((tu or {}).get("max_variants", 16)), self.ms["book"])
        if ans is None:
            return None
        rep, self.repairer = self.repairer, None                              # the pipeline's book is not sent to a model for repair
        try:
            return self.take_impl({"role": "pipeline", "task": "the book the claim's main prediction was tested as", "move": {"kind": "implement", "claim": cid, "move": "tested_book"},
                                   "call": {"text": json.dumps(ans), "cost": 0.0, "tokens_in": 0, "tokens_out": 0, "model": "none", "role": "pipeline", "purpose": "tested_book"}})
        finally:
            self.repairer = rep

    def take_impl(self, a: dict) -> dict:
        """An implementation of a coherent claim: the idea pipeline, with the claim's attempt-adjusted bar."""
        P, mv = self.P, a["move"]; c = self.tree.claims[mv["claim"]]
        p = self.vet(a)
        if p.get("strategy") is not None:
            p["idea"] = c["name"]
        r = P.evaluate(p, {"member": a["role"], "model": (self.members.get(a["role"]) or {}).get("id", "none"), "round": self.round, "task": a["task"][:600], "claim": c["id"], "move": mv["move"]})
        tt = ((r.get("tune") or {}).get("tuned") or {}).get("tstat")
        tt = tt if tt is not None else (r.get("dev") or {}).get("tstat")
        k = 1 + sum(i.get("status") == "ok" for i in c["impls"])
        need = M.z_needed(k, self.ms["base_p"])
        if r.get("eligible") and tt is not None and tt < need:
            r["eligible"] = False
            r["stage"] = f"development only (passed the gate, but this is implementation {k} of the claim: the bar is now t >= {need:.2f}, it reached {tt:.2f})"
        st = str(r.get("stage") or "")
        if (mv["move"] == "tested_book" and M.confirmed(c) and r.get("status") == "ok" and not r.get("eligible") and (tt or 0) > 0
                and not any(x in st for x in ("already validated", "same idea", "validation shot"))):
            # the claim held on development, on the other exchange and on later data, and this book is its main prediction with
            # nothing chosen: the tuned strategy's own development gate would only repeat those checks on less data
            r["eligible"] = True; r["stage"] = f"sent to the final shot as tested: its claim passed development, replication and confirmation (tuned t {tt:.2f} on development; was: {st[:120]})"
        hz = r.get("horizon") or {}; hp = (hz.get("ic") or {}).get(hz.get("hold")) or (hz.get("ic") or {}).get(str(hz.get("hold")))
        if hp is None and hz.get("ic"):                                       # the profile's horizon nearest the hold
            k = min(hz["ic"], key=lambda h: abs(int(h) - int(hz.get("hold") or 1))); hp = hz["ic"][k]
        upside = bool(hp and hp[1] is not None and hp[1] <= -2.0 and (tt or 0) < 0)      # the score ranks the coins the wrong way round, reliably
        dv = r.get("dev") or {}; g = dv.get("gross")
        cshare = round(abs(dv.get("cost") or 0.0) / g, 2) if g is not None and g > 0 else None      # the share of the gross return that trading costs took
        c["impls"].append({"campaign": P.campaign, "n": r["n"], "move": mv["move"], "status": r["status"], "t": tt, "upside_down": upside, "cost_share": cshare, "gross": g, "cost": dv.get("cost"), "turn_day": dv.get("turn_day"), "stage": r.get("stage") or r.get("error"),
                           "alarms": r.get("alarms") or [], "breadth": (r.get("tune") or {}).get("share")})
        return r

    # ---------------------------------------------------------------- a round
    def one_round(self) -> dict:
        P = self.P; P.frozen(); self.round += 1; t0 = time.time()
        notes = self.arrivals() if self.desk else []
        hist = [visible(r) for r in P.rows]
        self.anomalies = EN.load(self.tree.dir, P.bars)                       # the machine screen may finish while the campaign runs
        free = [r for r in self.members if r not in self.pending]
        moves = M.schedule(self.tree, free, self.ms, self.round, self.anomalies, {"venue": bool(self.mechanics), "literature": bool(self.literature)})
        futs = {}
        for role in free:
            f = self.pool.submit(self.ask_move, role, moves[role], hist)
            if self.members[role]["blocking"]:
                futs[role] = f
            else:
                self.pending[role] = f
        answers = [f.result() for f in futs.values()]
        for role, f in list(self.pending.items()):
            if f.done():
                answers.append(f.result()); del self.pending[role]
        dead = bool(answers) and all(a["call"].get("error") for a in answers)       # every model call failed (no credit, no network)
        self.dead_rounds = self.dead_rounds + 1 if dead else 0
        rows, claims = [], []
        self.data_lock.acquire()                                              # a slow member's session may still be querying the panels
        answers = [b for a in answers for b in self.split(a)]
        for c in list(self.tree.claims.values()):                             # a coherent claim with a check missing (an older tree, an interrupted round): run it now
            if c["status"] == "coherent" and not self.cleared(c):
                try:
                    self.run_gates(c)
                except Exception as e:                                        # noqa: BLE001 - left open with the error on record
                    P.log(f"  claim {c['id']} checks failed to run: {type(e).__name__}: {str(e)[:200]}")
                if c["status"] == "coherent" and not self.cleared(c):
                    c["status"] = "unconfirmed"
                self.tree.save()
        for c in list(self.tree.claims.values()):                             # a confirmed claim whose tested book has not run yet (an earlier round, a restart)
            if c["status"] == "coherent" and M.confirmed(c) and not rows:
                tb = self.tested_book(c["id"])
                if tb is not None:
                    rows.append(tb)
        for a in answers:                                                     # one at a time: they share the panels
            mv = a["move"]
            self.note_need(a["call"].get("text"), {"member": a["role"], "move": mv["kind"], "claim": mv.get("claim")})
            if a.get("notes"):
                self.tree.note(a["notes"][:int((self.obs or OB.DEFAULT)["notes"])], {"member": a["role"], "round": self.round, "campaign": P.campaign})
            if mv["kind"] == "implement":
                c = self.tree.claims[mv["claim"]]
                if not self.cleared(c):                                       # a slow member's answer to a claim since closed, or one with a check not passed
                    self.log_calls([dict(a["call"], purpose="discarded")]); continue
                rows.append(self.take_impl(a))
            else:
                if mv["kind"] == "remeasure" and self.tree.claims[mv["claim"]]["status"] != "open":
                    self.log_calls([dict(a["call"], purpose="discarded")]); continue
                claims.append(self.take_claim(a))
                if claims[-1].get("status") == "coherent":                    # trade what was tested, at once
                    tb = self.tested_book(claims[-1]["claim"])
                    if tb is not None:
                        rows.append(tb)
        sent = advance_round(rows, P, lambda r: P.save(r, t0))
        for r in rows:                                                        # the tree learns each implementation's final stage and a shot
            c = self.tree.claims[r["claim"]]
            im = next(i for i in reversed(c["impls"]) if i["n"] == r["n"] and i["campaign"] == P.campaign)
            im["stage"] = r.get("stage") or r.get("error")
            if r.get("validation"):
                c["status"] = "shot"; c["shot"] = {"campaign": P.campaign, "n": r["n"], "result": r["validation"]}
        self.closed.update(self.tree.closed_formulas())
        self.tree.save()
        self.data_lock.release()
        if self.desk and self.steward_due():
            notes += self.steward_round()
        st = {}
        for c in self.tree.claims.values():
            st[c["status"]] = st.get(c["status"], 0) + 1
        rec = {"round": self.round, "moves": {k: {**v, **({"anomaly": v["anomaly"]["formula"]} if v.get("anomaly") else {})} for k, v in moves.items()},
               "proposals": [r["n"] for r in rows], "by": {r["n"]: r["member"] for r in rows},
               "claims": [{"claim": x.get("claim"), "status": x["status"], "move": x["move"]} for x in claims], "tree": st,
               "validated": sent, "holdout": [r["n"] for r in rows if r.get("holdout")], "successes": [r["n"] for r in rows if r.get("success")],
               "data": [x for x in notes if x.startswith("data:")], "next": self.plan, "pending": sorted(self.pending), "spent": round(P.spent, 4),
               "seconds": round(time.time() - t0, 1)}
        if self.dead_rounds >= 2:
            rec["stop"] = "every model call failed in two rounds running: " + str(answers[0]["call"].get("error"))[:160]
        with open(self.p_rounds, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        P.log(f"round {self.round}: claims {[(x.get('claim'), x['status']) for x in claims]}, implementations {[r['n'] for r in rows]}, validated {sent}"
              + (f", SUCCESS {rec['successes']}" if rec["successes"] else "") + f" | tree {st} | ${P.spent:.2f}")
        return rec
