"""The data desk: how the research council gets data it does not have.

  requests  an economist who cannot test a mechanism with the data at hand files a structured request (what, how often,
            which venue, which theses it would unblock); requests live across campaigns in the desk's folder
  steward   every few rounds a model reads the open requests, the catalog and the budget, and decides per request:
              fetch    run a vetted connector (bt.data.connectors) in the background, within the campaign's budget
              derive   define a named formula (d_<name>()) from data already held: no code, checked like any formula
              draft    ask the data engineer for a new connector (pilot.data_drafts): it waits for a person's approval
              decline  with a reason (not measurable, already available, too costly)
  arrival   when a fetch finishes the store is snapshotted again, the campaign's data specs move to the new snapshot
            with the table added, panels are rebuilt, and the council is told; theses written before that never saw it

Files in the desk folder: requests.jsonl, derived.json, jobs.jsonl, steward.jsonl, drafts/."""
from __future__ import annotations
import json, os, re, subprocess, sys, time
from bt.data.connectors import CONNECTORS
from bt.strategy import expr as E

NAME = re.compile(r"^d_[a-z][a-z0-9_]{1,30}$")
CALL = re.compile(r"\b(d_[a-z][a-z0-9_]{1,30})\(\)")


def expand(text: str, derived: dict, depth: int = 0) -> str:
    """Replace d_name() with its formula in parentheses (named formulas may use each other, three levels deep)."""
    if depth > 3:
        raise E.ExprError("named formulas nest more than three levels")

    def sub(m):
        d = derived.get(m.group(1))
        if d is None:
            raise E.ExprError(f"unknown named formula {m.group(1)}()")
        return "(" + expand(d["formula"], derived, depth + 1) + ")"
    return CALL.sub(sub, text)


STEWARD = """You are the research council's data steward. Economists file requests for data they need to test mechanisms.
Decide what to do with each open request:
- "fetch": a vetted connector from the CATALOG provides it (or most of it). Fetching costs money (shown) and runs in the
  background; the data arrives in a later round. Do not fetch what is already available or being fetched.
- "derive": it can be computed from data already held as a formula over existing features. Give it a name d_<name>
  (lowercase), the formula, and a one-line description; the council then calls it as d_<name>(). Prefer this when it
  answers the request: it is immediate and free.
- "draft": no connector provides it, it is measurable from a public source you can name, and several theses need it. A
  data engineer then writes a connector, which waits for a person's approval before any data is downloaded; it is slow,
  so draft rarely and only for data that would open a class of mechanisms.
- "decline": not measurable, not public, already available (say which feature), or not worth the cost; give the reason.
Answer with one JSON object:
{"fetch": [{"connector": "<name>", "args": {}, "requests": ["R1"], "why": "..."}],
 "derive": [{"name": "d_...", "formula": "...", "doc": "...", "requests": ["R2"]}],
 "draft": [{"requests": ["R3"], "source": "<public source and what to take from it>"}],
 "decline": [{"request": "R4", "why": "..."}],
 "notes": "<one or two sentences>"}"""


class DataDesk:
    def __init__(self, root: str, store, campaign: str, usd_max: float = 200.0, log=print):
        self.root = os.path.expanduser(root); os.makedirs(os.path.join(self.root, "drafts"), exist_ok=True)
        self.store, self.campaign, self.usd_max, self.log = store, campaign, float(usd_max), log
        self.p_req, self.p_der, self.p_jobs = (os.path.join(self.root, f) for f in ("requests.jsonl", "derived.json", "jobs.jsonl"))
        self.p_stew = os.path.join(self.root, "steward.jsonl"); self.p_arr = os.path.join(self.root, "arrivals.jsonl")

    # ---------------------------------------------------------------- files
    def _rows(self, p):
        return [json.loads(x) for x in open(p)] if os.path.exists(p) else []

    def _write(self, p, rows):
        with open(p + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        os.replace(p + ".tmp", p)

    def requests(self):
        return self._rows(self.p_req)

    def jobs(self):
        return self._rows(self.p_jobs)

    def derived(self) -> dict:
        return json.load(open(self.p_der)) if os.path.exists(self.p_der) else {}

    def update_request(self, rid: str, **kw):
        rows = self.requests()
        for r in rows:
            if r["id"] == rid:
                r.update(kw, updated=time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
        self._write(self.p_req, rows)

    # ---------------------------------------------------------------- requests
    def file(self, req, by: dict) -> str | None:
        """A request from an economist's answer (a string or {what, frequency, venues, why}); returns its id."""
        if not req:
            return None
        r = req if isinstance(req, dict) else {"what": str(req)}
        what = str(r.get("what") or r.get("data") or "").strip()[:500]
        if not what:
            return None
        rows = self.requests(); rid = f"R{len(rows) + 1}"
        rows.append({"id": rid, "campaign": self.campaign, **by, "what": what, "frequency": str(r.get("frequency") or "")[:60],
                     "venues": r.get("venues") if isinstance(r.get("venues"), list) else [], "why": str(r.get("why") or "")[:400],
                     "status": "open", "created": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
        self._write(self.p_req, rows)
        return rid

    def open_requests(self):
        return [r for r in self.requests() if r["status"] == "open"]

    # ---------------------------------------------------------------- budget and jobs
    def spent(self) -> float:
        return round(sum(float(j.get("usd") or j.get("estimate", {}).get("usd") or 0) for j in self.jobs() if j.get("campaign") == self.campaign), 2)

    def job_state(self, j: dict) -> dict:
        """A running job's state from its process and the last line of its log (the connector prints a JSON summary)."""
        if j["status"] != "running":
            return j
        alive = False
        try:
            os.kill(int(j["pid"]), 0); alive = True
        except (OSError, TypeError, ValueError):
            pass
        if alive:
            return j
        last = ""
        try:
            last = open(j["log"]).read().strip().splitlines()[-1]
        except (OSError, IndexError):
            pass
        try:
            res = json.loads(last)
            j.update(status="done" if not res.get("stopped") or "budget" in str(res.get("stopped")) else "stopped", result=res,
                     usd=res.get("usd", 0.0))
        except (json.JSONDecodeError, TypeError):
            j.update(status="failed", error=last[-300:])
        j["finished"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
        return j

    def poll(self) -> list[dict]:
        """Jobs that finished since the last poll (their status changed)."""
        rows = self.jobs(); new = []
        for j in rows:
            was = j["status"]; self.job_state(j)
            if was == "running" and j["status"] != "running":
                new.append(j)
        if new:
            self._write(self.p_jobs, rows)
        return new

    def running(self, connector: str):
        return next((j for j in self.jobs() if j["connector"] == connector and self.job_state(j)["status"] == "running"), None)

    def start(self, connector: str, args: dict, requests: list, store_root: str) -> dict:
        c = CONNECTORS[connector]
        if self.running(connector):
            return {"status": "already running"}
        est = c.estimate(args)
        if self.spent() + est["usd"] > self.usd_max:
            return {"status": "over budget", "estimate": est, "spent": self.spent(), "cap": self.usd_max}
        jid = f"J{len(self.jobs()) + 1}"; logp = os.path.join(self.root, f"{jid}_{connector}.log")
        args = dict(args, usd_max=min(float(args.get("usd_max", 1e9)), self.usd_max - self.spent()))
        p = subprocess.Popen([sys.executable, "-m", "bt.data.connectors", store_root, connector, json.dumps(args)],
                             stdout=open(logp, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        j = {"id": jid, "campaign": self.campaign, "connector": connector, "args": args, "requests": requests, "estimate": est,
             "status": "running", "pid": p.pid, "log": logp, "started": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
        rows = self.jobs(); rows.append(j); self._write(self.p_jobs, rows)
        return {"status": "started", "job": jid, "estimate": est}

    def adopt(self, connector: str, pid: int, log: str, args: dict | None = None) -> str:
        """Register a connector run started by hand (so the desk tracks its arrival)."""
        jid = f"J{len(self.jobs()) + 1}"
        rows = self.jobs(); rows.append({"id": jid, "campaign": self.campaign, "connector": connector, "args": args or {}, "requests": [],
                                         "estimate": {}, "status": "running", "pid": pid, "log": log, "adopted": True,
                                         "started": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
        self._write(self.p_jobs, rows)
        return jid

    def record_arrival(self, table: str, venue: str, snapshot: str):
        with open(self.p_arr, "a") as f:
            f.write(json.dumps({"table": table, "venue": venue, "snapshot": snapshot, "campaign": self.campaign,
                                "time": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}) + "\n")

    def apply_arrivals(self, datas: dict) -> list[str]:
        """Tables that arrived in earlier campaigns: every data spec of their venue reads the latest such snapshot (a
        snapshot holds every earlier file, so the latest one serves all) with the tables added."""
        arr = self._rows(self.p_arr)
        if not arr:
            return []
        latest = arr[-1]["snapshot"]; out = []
        for k, d in datas.items():
            add = [a["table"] for a in arr if a["venue"] in ("any", d["venue"]) and a["table"] not in d.get("tables", [])]
            if add or any(a["venue"] in ("any", d["venue"]) for a in arr):
                d["snapshot"] = latest; d["tables"] = list(d.get("tables", [])) + add
                out.append(k)
        return out

    # ---------------------------------------------------------------- derived formulas
    def derive(self, name: str, formula: str, doc: str, by: dict, bpd: int = 6) -> str | None:
        """Save a named formula; returns an error or None."""
        if not NAME.match(name or ""):
            return f"name must look like d_<lowercase name>, not {name!r}"
        d = self.derived()
        if name in d:
            return f"{name} already exists"
        try:
            E.parse(expand(str(formula), d), bpd)
        except Exception as e:                                                  # noqa: BLE001
            return f"formula: {e}"
        d[name] = {"formula": str(formula), "doc": str(doc)[:300], **by, "created": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
        json.dump(d, open(self.p_der + ".tmp", "w"), indent=1); os.replace(self.p_der + ".tmp", self.p_der)
        return None

    # ---------------------------------------------------------------- prompts
    def catalog_text(self, tables_held: set) -> str:
        L = []
        for n, c in CONNECTORS.items():
            j = self.running(n)
            state = "AVAILABLE in this campaign's data" if c.table in tables_held else ("being fetched (arrives in a later round)" if j else
                                                                                         "not fetched yet")
            L.append(f"- {c.describe()} [{state}]")
        return "\n".join(L)

    def derived_text(self) -> str:
        d = self.derived()
        return "\n".join(f"- {k}(): {v['doc']}  = {v['formula']}" for k, v in d.items()) if d else "(none yet)"

    def requests_text(self, limit: int = 25) -> str:
        rows = self.requests()[-limit:]
        return "\n".join(f"- {r['id']} [{r['status']}{': ' + r['resolution'] if r.get('resolution') else ''}] {r['what']}"
                         + (f" (for {r['thesis']})" if r.get("thesis") else "") for r in rows) if rows else "(none)"

    def budget_text(self) -> str:
        return f"data budget: {self.spent():.2f} of {self.usd_max:.0f} USD spent in this campaign"
