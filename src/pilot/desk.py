"""The data desk inside a council: members file data requests with their answers, a steward decides on them every few
rounds (fetch through a vetted connector, define a named formula from data already held, draft a new source for a
person's approval, or decline), and data that arrives is added to the campaign's datasets mid-campaign.

Shared by the thesis council and the strategy/idea council. A council using it provides self.P (the Pilot), self.brief,
self.round, self.chat(client, role, purpose, system, user), self.log_calls(calls) and may override:
  _data_changed()     after new data is added to the datasets (caches to clear)
  _derived_changed()  after a new named formula
  desk_reference()    the formula language the steward reads"""
from __future__ import annotations
import json, os, time
from .data_requests import DataDesk, STEWARD, expand
from . import data_drafts as DR
from bt.data.connectors import CONNECTORS

DATA_ANSWER = """DATA REQUESTS. When an idea needs data the council does not have, add to your answer
 "data_needed": {"what": "<the measurement>", "frequency": "<hourly, daily...>", "venues": ["hyperliquid"|"binance"|...], "why": "<which mechanism it would test>"}
If the idea cannot be tested with the data at hand, answer with "strategy": null and only the request. A data steward reads
the requests every few rounds: it fetches through vetted connectors, defines named formulas from data already held (call
them as d_<name>() in any formula), or has a connector drafted for a new source, which a person approves before any
download. New data is announced to the council when it arrives. See DATA below for what exists and what was asked."""


class DeskMixin:
    desk = None; steward = None; data_engineer = None; steward_every = 3

    def init_desk(self, spec: dict, mk) -> None:
        dd = spec.get("data_desk")
        P = self.P
        self.desk = DataDesk(dd["dir"], P.store, P.campaign, dd.get("usd_max", 200.0), P.log) if dd else None
        self.steward = mk(spec["steward"]) if spec.get("steward") and dd else None
        self.data_engineer = mk(spec["data_engineer"]) if spec.get("data_engineer") and dd else None
        self.steward_every = int((dd or {}).get("steward_every", 3))
        if self.desk:
            self._derived_changed()
            before = {k: d.get("snapshot") for k, d in P.datas.items()}
            moved = self.desk.apply_arrivals(P.datas)                          # tables that arrived in earlier campaigns
            age = lambda sid: os.path.getmtime(os.path.join(P.store.root, "snapshots", f"{sid}.json")) if sid and os.path.exists(os.path.join(P.store.root, "snapshots", f"{sid}.json")) else 0.0
            for k, d in P.datas.items():                                       # a config pinned to a later snapshot keeps it (it holds every earlier file)
                if before[k] != d.get("snapshot") and age(before[k]) > age(d.get("snapshot")):
                    d["snapshot"] = before[k]
            if moved:
                P.log(f"data desk: earlier arrivals applied to {moved}")

    # hooks
    def _data_changed(self) -> None:
        self.P.sess.panels.clear(); self.P.sess.ctx.clear()

    def _derived_changed(self) -> None:
        pass

    def desk_reference(self) -> str:
        return ""

    # the desk
    def tables_held(self) -> set:
        return {t for d in self.P.datas.values() for t in d.get("tables", [])}

    def derived(self) -> dict:
        return self.desk.derived() if self.desk else {}

    def expand_named(self, s):
        """A strategy (or any JSON value) with every d_name() replaced by its formula."""
        if not self.desk or not isinstance(s, (dict, list, str)):
            return s
        d = self.derived()
        if not d:
            return s
        return json.loads(expand(json.dumps(s), d))

    def desk_text(self) -> str:
        if not self.desk:
            return ""
        return ("DATA\nConnectors (vetted sources the steward can fetch):\n" + self.desk.catalog_text(self.tables_held())
                + f"\nNamed formulas (call as d_<name>()):\n{self.desk.derived_text()}\nRequests to the data desk:\n{self.desk.requests_text()}\n"
                + self.desk.budget_text())

    def file_request(self, req, by: dict) -> str | None:
        return self.desk.file(req, {"round": self.round, **by}) if self.desk and req else None

    def steward_due(self) -> bool:
        return (self.steward is not None and bool(self.desk.open_requests())
                and (self.round % self.steward_every == 0 or len(self.desk.open_requests()) >= 6))

    def arrivals(self) -> list[str]:
        """Finished fetches and approved drafts: a new snapshot, the table added to the data of its venue."""
        from bt.data import snapshot as snap
        notes = []
        P = self.P
        for m in [x for x in DR.drafts(self.desk) if x["status"] == "approved"]:     # approved by a person since the last round
            r = DR.run_approved(self.desk, m["id"], P.store, P.log)
            if r["status"] != "imported":
                notes.append(f"data: approved draft {m['id']} failed: {'; '.join(r.get('errors', []))[:200]}"); continue
            sid = time.strftime("research-%Y%m%d-%H%M-", time.gmtime()) + r["table"].replace(":", "-").replace("_", "")
            snap.create(P.store, sid, f"data desk: {r['table']} imported ({P.campaign})")
            self.desk.record_arrival(r["table"], r["spec"]["venue"], sid)
            venue = r["spec"]["venue"]
            for d in P.datas.values():
                if venue in ("any", d["venue"]):
                    d["snapshot"] = sid; d["tables"] = list(d.get("tables", [])) + ([r["table"]] if r["table"] not in d.get("tables", []) else [])
            self._data_changed()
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
            snap.create(P.store, sid, f"data desk: {j['connector']} arrived ({P.campaign})")
            self.desk.record_arrival(c.table, c.venue, sid)
            moved = []
            for k, d in P.datas.items():
                if d["venue"] == c.venue:
                    d["snapshot"] = sid
                    if c.table not in d.get("tables", []):
                        d["tables"] = list(d.get("tables", [])) + [c.table]
                    moved.append(k)
            self._data_changed()
            for rid in j.get("requests", []):
                self.desk.update_request(rid, status="available", resolution=f"{c.table} table: {', '.join(c.features)}")
            notes.append(f"data: NEW DATA AVAILABLE from round {self.round}: {c.describe()}")
            P.log(f"data arrived: {j['connector']} -> snapshot {sid} for {moved}")
        return notes

    def steward_round(self) -> list[str]:
        """The steward decides on the open requests; fetches start in the background."""
        from bt.util import BAR_NS
        P = self.P
        bpd = 86400 * 10**9 // BAR_NS[P.bars[0]]
        user = (f"RESEARCH BRIEF\n{self.brief}\n\nCATALOG OF CONNECTORS\n{self.desk.catalog_text(self.tables_held())}\n\n"
                f"NAMED FORMULAS\n{self.desk.derived_text()}\n\nDRAFTS SO FAR (new sources; do not re-draft one that failed twice)\n{DR.drafts_text(self.desk)}\n\nOPEN REQUESTS\n"
                + "\n".join(f"- {r['id']}: {r['what']} | {r.get('frequency', '')} | {', '.join(r.get('venues') or [])} | why: {r.get('why', '')}"
                            + (f" | thesis {r['thesis']}" if r.get("thesis") else "") + (f" | idea {r['idea']}" if r.get("idea") else "")
                            for r in self.desk.open_requests())
                + f"\n\n{self.desk.budget_text()}\n\nThe formula language and features:\n{self.desk_reference()}")
        c = self.chat(self.steward, "steward", "steward", STEWARD, user); self.log_calls([c])
        o = _obj(c.get("text") or ""); notes = []
        open_ids = {r["id"] for r in self.desk.open_requests()}
        for f in o.get("fetch") or []:
            n = f.get("connector"); ids = [x for x in f.get("requests") or [] if x in open_ids]
            if n not in CONNECTORS:
                notes.append(f"data: steward asked for unknown connector {n!r}"); continue
            if not ids:
                continue                                                        # no open request it answers
            if CONNECTORS[n].table in self.tables_held():
                for rid in ids:
                    self.desk.update_request(rid, status="available", resolution=f"already held: the {CONNECTORS[n].table} table ({', '.join(CONNECTORS[n].features)})")
                notes.append(f"data: {ids} answered by the {CONNECTORS[n].table} table already held"); continue
            try:
                r = self.desk.start(n, f.get("args") or {}, ids, P.store.root)
            except Exception as ex:                                             # noqa: BLE001
                r = {"status": f"failed to start: {type(ex).__name__}: {str(ex)[:150]}"}
            for rid in ids:
                self.desk.update_request(rid, status="fetching" if r["status"] in ("started", "already running") else "open",
                                         resolution=f"{n}: {r['status']}")
            notes.append(f"data: fetch {n} for {ids}: {r['status']}" + (f" (estimate {r['estimate']['usd']} USD)" if r.get("estimate") else ""))
        for d in o.get("derive") or []:
            err = self.desk.derive(str(d.get("name")), str(d.get("formula")), str(d.get("doc") or ""), {"campaign": P.campaign, "round": self.round}, bpd)
            ids = [x for x in d.get("requests") or [] if x in open_ids]
            if err:
                notes.append(f"data: named formula {d.get('name')} refused: {err}")
            else:
                self._derived_changed()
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
                    did = DR.queue(self.desk, ids, str(d.get("source") or ""), P.campaign)
                    if self.data_engineer is not None:
                        def chat(system, user):
                            c = self.chat(self.data_engineer, "data_engineer", "draft connector", system, user); self.log_calls([c])
                            return c.get("text") or ""
                        m = DR.draft(self.desk, did, chat)
                        msg = (f"draft {did} written; awaiting a person's approval before any download" if m["status"] == "awaiting approval"
                               else f"draft {did} failed its checks: {'; '.join(m.get('errors', []))[:200]}")
                        if m["status"] == "awaiting approval":
                            P.log(f"DATA DRAFT {did} AWAITS APPROVAL: python -m pilot data show {did} --config ... ; then approve or reject")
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
            f.write(json.dumps({"campaign": P.campaign, "round": self.round, "decision": o, "notes": notes}, default=str) + "\n")
        return notes


def _obj(text: str) -> dict:
    from .council import _obj as o
    return o(text)
