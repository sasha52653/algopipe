"""The research knowledge base: every recorded result in one SQLite file, rebuilt from the sources of truth (the
governance registries with their run folders, and the pilot logs). It holds everything, including results on windows
that judge strategies and on the holdout once released. What a model may read is decided by a View (view.py), never
by the store, so the store can be complete without leaking hidden results into a search.

Sync is incremental and idempotent: each registry run or validation is read once (by source and run id); pilot logs
and test-run marks are refreshed on every sync. Deleting the file and syncing again gives the same content."""
from __future__ import annotations
import contextlib, json, os, sqlite3, time
import numpy as np, pandas as pd
from bt import registry as R, strategy as ST, execution as EX, api
from bt.validation import apply_overrides, daily
from bt.util import to_ns, BAR_NS
from .describe import features_of, book_of, signal_text

SCHEMA = """
CREATE TABLE IF NOT EXISTS strategies (config TEXT PRIMARY KEY, family TEXT, name TEXT, strategy TEXT, execution TEXT,
    signal TEXT, features TEXT, book TEXT, portfolio TEXT, hold_bars INTEGER, first_recorded TEXT, first_campaign TEXT);
CREATE TABLE IF NOT EXISTS results (id INTEGER PRIMARY KEY, source TEXT, run_id TEXT, kind TEXT, label TEXT, config TEXT,
    family TEXT, campaign TEXT, venues TEXT, t0 INTEGER, t1 INTEGER, net REAL, sharpe REAL, sharpe_daily REAL, maxdd REAL,
    cost REAL, funding REAL, turn_day REAL, beta_btc REAL, top_instrument_share REAL, top_month_share REAL, metrics TEXT,
    alarms TEXT, recorded TEXT, is_test INTEGER DEFAULT 0, UNIQUE(source, run_id, kind, label));
CREATE TABLE IF NOT EXISTS daily (result_id INTEGER, day INTEGER, net REAL, PRIMARY KEY(result_id, day));
CREATE TABLE IF NOT EXISTS validations (source TEXT, run_id TEXT, config TEXT, family TEXT, campaign TEXT, verdict TEXT,
    pass_value INTEGER, dsr REAL, trials INTEGER, variance_from TEXT, reasons TEXT, scheme TEXT, windows TEXT, recorded TEXT,
    is_test INTEGER DEFAULT 0, PRIMARY KEY(source, run_id));
CREATE TABLE IF NOT EXISTS proposals (campaign TEXT, n INTEGER, config TEXT, proposer TEXT, model TEXT, hypothesis TEXT,
    differs TEXT, status TEXT, error TEXT, stage TEXT, gate INTEGER, cost REAL, tokens_in INTEGER, tokens_out INTEGER, out TEXT,
    PRIMARY KEY(campaign, n));
CREATE TABLE IF NOT EXISTS insights (id INTEGER PRIMARY KEY, created TEXT, author TEXT, campaign TEXT, scope TEXT, text TEXT,
    based_on TEXT);
CREATE TABLE IF NOT EXISTS ingested (source TEXT, run_id TEXT, PRIMARY KEY(source, run_id));
CREATE INDEX IF NOT EXISTS results_config ON results(config);
"""
KEYS = ("net", "sharpe", "sharpe_daily", "maxdd", "cost", "funding", "turn_day", "beta_btc", "top_instrument_share", "top_month_share")
DAY = 86400 * 10**9


@contextlib.contextmanager
def _governance(runs: str):
    """Read one governance folder whatever BT_GOVERNANCE says (a pilot sets it to its own folder)."""
    old = os.environ.get("BT_GOVERNANCE"); os.environ["BT_GOVERNANCE"] = runs
    try:
        yield R.Registry(runs)
    finally:
        if old is None:
            os.environ.pop("BT_GOVERNANCE", None)
        else:
            os.environ["BT_GOVERNANCE"] = old


def stale_fit(s: dict, t0: int, t1: int) -> bool:
    """A model strategy measured from before its training end (rows_to) to well after it: walk-forward refits stop at
    rows_to, so the later part is scored by a frozen model. Such a run (an earlier model strategy run on a longer window
    without retraining) is neither a development result nor a judgement; validation and holdout runs start at the
    training end and are not stale."""
    e = trained_to(s)
    return e is not None and t0 < e and t1 > e + DAY


def trained_to(s: dict) -> int | None:
    """The latest rows_to of a model strategy's training sources (None for other strategies)."""
    ms = (s.get("signal") or {}).get("model_spec") if isinstance(s.get("signal"), dict) else None
    if not isinstance(ms, dict) or not ms.get("train"):
        return None
    ends = [to_ns(t["rows_to"]) for t in ms["train"] if isinstance(t, dict) and t.get("rows_to")]
    return max(ends) if ends else None


def _num(x):
    return float(x) if isinstance(x, (int, float)) and x is not None and np.isfinite(x) else None


class KB:
    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(path)); os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.db = sqlite3.connect(self.path); self.db.executescript(SCHEMA)
        if "trained_to" not in set(self.q("PRAGMA table_info(results)")["name"]):
            self.db.execute("ALTER TABLE results ADD COLUMN trained_to INTEGER")   # a model run's training end (rows_to)

    def q(self, sql: str, args=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.db, params=args)

    # ---------------------------------------------------------------- sync
    def sync(self, sources: list[dict], pilots=()) -> dict:
        """sources: [{"name": "research", "runs": "~/algopipe-runs"}, ...] (governance folders); pilots: pilot out
        folders, or folders holding them (any subfolder with a proposals.jsonl)."""
        out = {}
        for src in sources:
            name, runs = src["name"], os.path.abspath(os.path.expanduser(src["runs"]))
            if not os.path.exists(os.path.join(runs, "registry.jsonl")):
                out[name] = {"error": f"no registry in {runs}"}; continue
            with _governance(runs) as reg:
                lines, tests = reg.lines(), reg.test_runs()
                done = set(self.q("SELECT run_id FROM ingested WHERE source=?", (name,))["run_id"])
                n = {"runs": 0, "validations": 0, "missing": 0}
                for r in lines:
                    if r.get("status") != "ok" or r.get("kind") not in ("run", "validate") or not r.get("run_id") or r["run_id"] in done:
                        continue
                    d = r.get("run_dir") or reg.run_dir(r["run_id"])
                    if not os.path.exists(os.path.join(d, "result.json")):
                        n["missing"] += 1; continue
                    (self._run if r["kind"] == "run" else self._validation)(name, r, d)
                    self.db.execute("INSERT OR IGNORE INTO ingested VALUES (?, ?)", (name, r["run_id"])); done.add(r["run_id"])
                    n["runs" if r["kind"] == "run" else "validations"] += 1
                self.db.execute("UPDATE results SET is_test=0 WHERE source=?", (name,))
                self.db.execute("UPDATE validations SET is_test=0 WHERE source=?", (name,))
                for rid in tests:
                    self.db.execute("UPDATE results SET is_test=1 WHERE source=? AND run_id=?", (name, rid))
                    self.db.execute("UPDATE validations SET is_test=1 WHERE source=? AND run_id=?", (name, rid))
            self.db.commit(); out[name] = n
        out["proposals"] = self._pilots(pilots); self._drop_stale(); self.db.commit()
        return out

    def _drop_stale(self):
        """Results ingested before stale_fit was checked at ingest (the same content a rebuild gives)."""
        st = self.q("SELECT s.config, s.strategy FROM strategies s WHERE s.strategy LIKE '%\"model_spec\"%'")
        if st.empty:
            return
        specs = {c: json.loads(j) for c, j in zip(st["config"], st["strategy"])}
        r = self.q("SELECT id, config, t0, t1, trained_to FROM results WHERE kind='run' AND config IN (" + ",".join("?" * len(specs)) + ")", list(specs))
        e = lambda c, tt: int(tt) if pd.notna(tt) else trained_to(specs[c])      # the run's own training end when recorded
        bad = [int(i) for i, c, a, b, tt in zip(r["id"], r["config"], r["t0"], r["t1"], r["trained_to"])
               if pd.notna(b) and (x := e(c, tt)) is not None and int(a) < x and int(b) > x + DAY]
        for i in bad:
            self.db.execute("DELETE FROM daily WHERE result_id=?", (i,)); self.db.execute("DELETE FROM results WHERE id=?", (i,))

    def _strategy(self, s: dict, ex: dict, config: str, campaign: str | None, recorded: str | None):
        sig = signal_text(s)
        self.db.execute("INSERT OR IGNORE INTO strategies VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (config, R.family_id(s), s.get("name"), json.dumps(s, sort_keys=True), json.dumps(ex, sort_keys=True), sig,
                         ",".join(sorted(features_of(s))), book_of(s), (s.get("portfolio") or {}).get("type"),
                         int((s.get("portfolio") or {}).get("hold_bars", 1)), recorded, campaign))

    def _result(self, source, rid, kind, label, config, family, campaign, venues, t0, t1, m, alarms, recorded, bars=None) -> int:
        cur = self.db.execute("INSERT OR IGNORE INTO results (source, run_id, kind, label, config, family, campaign, venues, t0, t1, "
                              + ", ".join(KEYS) + ", metrics, alarms, recorded) VALUES (" + ",".join("?" * (10 + len(KEYS) + 3)) + ")",
                              (source, rid, kind, label, config, family, campaign, ",".join(venues), int(t0), int(t1) if t1 is not None else None,
                               *[_num(m.get(k)) for k in KEYS], json.dumps(m, default=float), json.dumps(alarms or []), recorded))
        if cur.rowcount and bars is not None and len(bars):
            x = daily(bars)
            self.db.executemany("INSERT OR IGNORE INTO daily VALUES (?,?,?)", [(cur.lastrowid, int(dd), float(v)) for dd, v in x.items()])
        return cur.lastrowid

    def _run(self, source: str, r: dict, d: str):
        res = json.load(open(os.path.join(d, "result.json"))); man = json.load(open(os.path.join(d, "manifest.json")))
        s, ex = man["inputs"]["strategy"], man["inputs"]["execution"]
        cfg = r.get("config") or R.config_id(s, ex); w = res["window"]; fam = r.get("family")
        if stale_fit(s, w["t0"], w["t1"] + 1):
            return                                    # a model measured past its training end from inside it: not a development result
        orig = (man["inputs"].get("signal_inputs") or {}).get("backfill_of")
        known = self.q("SELECT family FROM strategies WHERE config=?", (orig,)) if orig else None
        if known is not None and len(known):
            cfg, fam = orig, known["family"].iloc[0]  # an earlier model strategy retrained on a later window: filed under it
        else:
            self._strategy(s, ex, cfg, r.get("campaign", "default"), r.get("recorded"))
        tt = trained_to(s)
        venues = sorted({x["venue"] for x in r.get("windows") or []}) or api.venues(man["inputs"]["data"])
        bars = pd.read_parquet(os.path.join(d, "ledger", "bars.parquet")) if os.path.exists(os.path.join(d, "ledger", "bars.parquet")) else None
        self._result(source, r["run_id"], "run", f"{w['first_measured'][:10]}..{w['last_measured'][:10]}", cfg, fam, r.get("campaign", "default"),
                     venues, w["t0"], w["t1"] + 1, res["metrics"], res.get("alarms"), r.get("recorded"), bars)
        if tt is not None:
            self.db.execute("UPDATE results SET trained_to=? WHERE source=? AND run_id=? AND kind='run'", (tt, source, r["run_id"]))

    def _validation(self, source: str, r: dict, d: str):
        res = json.load(open(os.path.join(d, "result.json"))); man = json.load(open(os.path.join(d, "manifest.json")))
        inp = man["inputs"]; base, ex = inp["strategy"], inp["execution"]
        sel = res.get("selected")
        s = base
        if isinstance(sel, dict) and not any(str(k).startswith("step_") for k in sel):
            try:
                s = ST.load(apply_overrides(base, sel))
            except ValueError:                        # a spec written under older rules (checks only grow): as recorded
                s = apply_overrides(base, sel)
        cfg = R.config_id(s, EX.load(ex)); fam = res.get("family")
        self._strategy(s, ex, cfg, res.get("campaign"), r.get("recorded"))
        wins = []
        for w in res.get("windows", []):
            p = os.path.join(d, "ledger", f"{w['name'].replace(':', '_')}.parquet")
            bars = pd.read_parquet(p) if os.path.exists(p) else None
            t0 = to_ns(w["from"]); t1 = to_ns(w["to"]) if w.get("to") else (int(bars["time"].max()) + 1 if bars is not None and len(bars) else None)
            venues = api.venues(inp["data"][w["data"]])
            wins.append({"name": w["name"], "groups": w["groups"], "venues": venues, "t0": t0, "t1": t1})
            self._result(source, r["run_id"], "validate_window", w["name"], cfg, fam, res.get("campaign"), venues, t0, t1, w["metrics"],
                         [a for a in res.get("alarms", []) if a.startswith(w["name"] + ":")], r.get("recorded"), bars)
        byname = {w["name"]: w for w in wins}
        for key, rows in (res.get("robustness") or {}).items():
            for x in rows:
                w = byname.get(x["window"])
                if w and "net" in x["metrics"]:
                    self._result(source, r["run_id"], "robustness", f"{x['window']} {key}", cfg, fam, res.get("campaign"), w["venues"], w["t0"], w["t1"],
                                 x["metrics"], [], r.get("recorded"))
        ds = res.get("deflated_sharpe") or {}
        self.db.execute("INSERT OR REPLACE INTO validations (source, run_id, config, family, campaign, verdict, pass_value, dsr, trials, variance_from, "
                        "reasons, scheme, windows, recorded) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (source, r["run_id"], cfg, fam, res.get("campaign"), res.get("verdict"),
                         None if (res.get("pass") or {}).get("value") is None else int(bool(res["pass"]["value"])), _num(ds.get("dsr")),
                         ds.get("trials"), ds.get("variance_from"), json.dumps(res.get("reasons") or []), json.dumps(inp.get("scheme"), sort_keys=True),
                         json.dumps(wins), r.get("recorded")))

    def _pilots(self, pilots) -> int:
        outs = []
        for p in pilots or ():
            p = os.path.abspath(os.path.expanduser(p))
            if os.path.exists(os.path.join(p, "proposals.jsonl")):
                outs.append(p)
            elif os.path.isdir(p):
                outs += sorted(os.path.join(p, x) for x in os.listdir(p) if os.path.exists(os.path.join(p, x, "proposals.jsonl")))
        n = 0
        for o in outs:
            cfg = json.load(open(os.path.join(o, "config.json"))) if os.path.exists(os.path.join(o, "config.json")) else {}
            camp = cfg.get("campaign") or os.path.basename(o)
            for x in open(os.path.join(o, "proposals.jsonl")):
                r = json.loads(x)
                model = r.get("model") or ((cfg.get("model") or {}).get("id") if r.get("proposer") == "llm" else None)   # a council row names its member's model
                self.db.execute("INSERT OR REPLACE INTO proposals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (camp, r["n"], r.get("config"), r.get("proposer"), model, r.get("hypothesis"), r.get("differs"), r.get("status"),
                                 str(r.get("error"))[:1000] if r.get("error") else None, r.get("stage"), None if r.get("gate") is None else int(bool(r["gate"])),
                                 r.get("cost"), r.get("tokens_in"), r.get("tokens_out"), o))
                n += 1
        return n

    # ---------------------------------------------------------------- insights
    def add_insight(self, author: str, campaign: str | None, scope: list[dict], text: str, based_on: dict) -> int:
        cur = self.db.execute("INSERT INTO insights (created, author, campaign, scope, text, based_on) VALUES (?,?,?,?,?,?)",
                              (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), author, campaign, json.dumps(scope), text, json.dumps(based_on)))
        self.db.commit()
        return cur.lastrowid

    def stats(self) -> dict:
        one = lambda sql: int(self.db.execute(sql).fetchone()[0])
        return {"path": self.path, "strategies": one("SELECT COUNT(*) FROM strategies"), "results": one("SELECT COUNT(*) FROM results"),
                "results_not_test": one("SELECT COUNT(*) FROM results WHERE is_test=0"), "validations": one("SELECT COUNT(*) FROM validations"),
                "proposals": one("SELECT COUNT(*) FROM proposals"), "insights": one("SELECT COUNT(*) FROM insights"),
                "campaigns": sorted(set(self.q("SELECT DISTINCT campaign FROM results")["campaign"].dropna()))}
