"""The data desk: structured requests, named formulas, the steward's decisions, a fetch arriving mid-campaign, and new
sources drafted by a model that run only after a person approves them, in an isolated process."""
import json, os
import numpy as np, pandas as pd, pytest
from bt.data.store import Store
from bt.data import snapshot as snap
from pilot import loop as LP, thesis as TH, thesis_council as TC, data_requests as DQ, data_drafts as DR
from test_pilot import cfg  # noqa: F401
from test_council import Fake, make
from test_thesis_council import T1, th

SPEC = {"orchestrator": {"id": "lead"}, "members": [{"role": "economist", "id": "gpt"}], "skeptic": {"id": "skep"}, "engineer": {"id": "eng"},
        "steward": {"id": "stew"}, "data_engineer": {"id": "de"}, "max_horizon": {"4h": 30}}


@pytest.fixture()
def dcfg(cfg, tmp_path):
    Fake.prompts = []; TH.DERIVED.clear()
    return dict(cfg, campaign="dd", budget={"proposals": 6, "usd": 5.0}), dict(SPEC, data_desk={"dir": str(tmp_path / "desk"), "usd_max": 50, "steward_every": 1})


def test_requests_and_named_formulas(tmp_path):
    d = DQ.DataDesk(str(tmp_path / "desk"), None, "c")
    r1 = d.file({"what": "liquidations by side", "frequency": "hourly", "venues": ["hyperliquid"], "why": "cascades"}, {"thesis": "T3"})
    assert r1 == "R1" and d.open_requests()[0]["venues"] == ["hyperliquid"] and d.file("", {}) is None
    assert d.derive("d_carry", "funding_ann(bars=18) - mom(bars=18)", "carry minus momentum", {}) is None
    assert "already exists" in d.derive("d_carry", "mom(bars=3)", "", {})
    assert "name must" in d.derive("Carry", "mom(bars=3)", "", {}) and "formula" in d.derive("d_bad", "nosuch(bars=2)", "", {})
    assert d.derive("d_two", "rank(d_carry()) * 2", "", {}) is None
    assert DQ.expand("d_two() > 0", d.derived()) == "(rank((funding_ann(bars=18) - mom(bars=18))) * 2) > 0"
    with pytest.raises(Exception, match="unknown named formula"):
        DQ.expand("d_nope() > 1", d.derived())


def test_steward_derives_fetches_and_data_arrives_mid_campaign(dcfg, monkeypatch, tmp_path):
    c, spec = dcfg
    state = {"r": 0}

    def econ(s, u):
        state["r"] += 1
        if state["r"] == 1:                                                    # round 1: only a data request
            return json.dumps({"thesis": None, "data_needed": {"what": "liquidations by side", "frequency": "hourly", "venues": ["hyperliquid"], "why": "cascades"}})
        if state["r"] == 2:                                                    # round 2: a thesis with a request and a named formula
            return th(dict(T1, event="d_fall() < -0.3"), data_needed="carry minus momentum")
        return th(dict(T1, name="forced sellers", event="liq(bars=6, side='long') > 0.0"))
    def stew(s, u):
        if "- R2:" in u:
            return json.dumps({"derive": [{"name": "d_fall2", "formula": "rank(mom(bars=12))", "doc": "slower", "requests": ["R2"]}]})
        return json.dumps({"fetch": [{"connector": "hl_fills", "args": {}, "requests": ["R1"], "why": "liquidations"}],
                           "derive": [{"name": "d_fall", "formula": "rank(mom(bars=6))", "doc": "momentum rank", "requests": []}], "notes": "n"})
    models = {"lead": lambda s, u: json.dumps({"notes": "n", "next": {"economist": "x"}}), "gpt": econ, "stew": stew,
              "skep": lambda s, u: json.dumps({"decision": "test", "reason": "ok"}), "eng": lambda s, u: "{}", "de": lambda s, u: "{}"}
    monkeypatch.setattr(TC, "Client", make(models))
    started = []

    def fake_start(self, connector, args, requests, root):                     # the job: its log says it finished
        log = os.path.join(self.root, "J1.log"); open(log, "w").write(json.dumps({"days": 1, "rows": 5, "usd": 0.5}) + "\n")
        rows = self.jobs(); rows.append({"id": "J1", "campaign": self.campaign, "connector": connector, "args": args, "requests": requests,
                                         "estimate": {"usd": 0.5}, "status": "running", "pid": 999999999, "log": log}); self._write(self.p_jobs, rows)
        started.append(connector); return {"status": "started", "estimate": {"usd": 0.5}}
    monkeypatch.setattr(DQ.DataDesk, "start", fake_start)
    pl = LP.Pilot(c, None, log=lambda m: None)
    st = Store(c["store"])                                                       # the fetched table, as the connector would write it
    pn = pl.sess.panel(pl.dk); ins = [i for i in pn.instruments if i.startswith("hl:perp:")][:6]
    hrs = pn.times[0] + 3600 * 10**9 * np.arange(1, len(pn.times) * 4)
    st.write("hyperliquid_node", "hl_flow", None, pd.DataFrame({"time": np.repeat(hrs, len(ins)), "instrument": np.tile(ins, len(hrs)),
                                                                 "liq_long": 1000.0, "tk_open_long": 10.0}))
    co = TC.ThesisCouncil(pl, spec, "brief", None)
    co.run(max_rounds=3)
    reg = {e["id"]: e for e in (json.loads(x) for x in open(co.p_reg))}
    req = {r["id"]: r for r in co.desk.requests()}
    assert reg["T1"]["request_only"] == "R1" and co.status(reg["T1"]) == "data request R1 only"
    assert started == ["hl_fills"] and req["R1"]["status"] == "available" and "hl_flow" in req["R1"]["resolution"]
    assert req["R2"]["status"] == "available" and {"d_fall", "d_fall2"} <= set(co.desk.derived()) and reg["T2"].get("dev")      # the named formula ran
    assert "hl_flow" in pl.datas[pl.dk]["tables"] and pl.datas[pl.dk]["snapshot"].startswith("research-")
    assert reg["T3"].get("dev") and reg["T3"]["dev"]["events"] > 0, reg["T3"].get("error")                 # liq() reads the arrived table
    assert any("NEW DATA AVAILABLE" in p for p in Fake.prompts)
    assert "data budget" in co.wishlist_text() and "being fetched" not in co.wishlist_text()
    # a later campaign starts with the arrived table and its snapshot
    c2 = LP.load_config(dict(c, campaign="dd2", out=c["out"] + "2"))
    pl2 = LP.Pilot(c2, None, log=lambda m: None); TC.ThesisCouncil(pl2, spec, "brief", None)
    assert "hl_flow" in pl2.datas[pl2.dk]["tables"] and pl2.datas[pl2.dk]["snapshot"] == pl.datas[pl.dk]["snapshot"]


GOOD = '''import pandas as pd
def parse(paths):
    rows = []
    for p in paths:
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            rows.append({"time": int(r["t"]), "instrument": "BTC", "field": "flows", "value": float(r["v"]), "avail_time": int(r["t"]) + 3600 * 10**9})
    return pd.DataFrame(rows)
'''

MANI = {"name": "etf_flows", "description": "daily ETF net flows", "domain": "data.example.org", "max_mb": 5,
        "urls": {"pattern": "https://data.example.org/flows/{date}.csv", "from": "2026-01-01", "to": "2026-01-03"},
        "kind": "snapshot", "key": "asset", "venue": "any", "fields": ["flows"], "max_age_hours": 48, "point_in_time": "published an hour later",
        "license": "public"}


def test_drafts_are_checked_and_need_approval(tmp_path, monkeypatch):
    assert DR.check_parser(GOOD) == []
    for src, msg in [("import os\ndef parse(p): return os.listdir('.')", "import os"), ("def parse(p): return eval('1')", "uses eval"),
                     ("def parse(p): return ().__class__", "uses .__class__"), ("def parse(p): return open('/etc/passwd').read()", "outside its files"),
                     ("import socket\ndef parse(p): pass", "import socket"), ("import pandas as pd\ndef parse(p): return pd.read_csv('https://x.org/a')", "a URL"), ("x = 1", "no top-level parse")]:
        assert any(msg in b for b in DR.check_parser(src)), (src, DR.check_parser(src))
    assert any("not https on" in b for b in DR.check_manifest(dict(MANI, urls=["https://evil.example.com/x"], parser=GOOD)))
    assert DR.check_manifest(dict(MANI, parser=GOOD)) == [] and len(DR.urls_of(MANI)) == 3
    st = Store(str(tmp_path / "s")); d = DQ.DataDesk(str(tmp_path / "desk"), st, "c")
    rid = d.file("spot ETF flows", {"thesis": "T1"}); did = DR.queue(d, [rid], "issuer sites", "c")
    m = DR.draft(d, did, lambda s, u: json.dumps(dict(MANI, parser=GOOD)))
    assert m["status"] == "awaiting approval" and "parser.py" in DR.show(d, did)
    with pytest.raises(ValueError, match="only an approved draft"):
        DR.run_approved(d, did, st)
    raw = tmp_path / "raw"; raw.mkdir(); t0 = pd.Timestamp("2026-01-01", tz="UTC").value
    for k in range(3):
        pd.DataFrame({"t": [t0 + k * 86400 * 10**9], "v": [k * 1.5]}).to_csv(raw / f"{k}.csv", index=False)
    monkeypatch.setattr(DR, "download", lambda m_, r_, log=print: [str(raw / f"{k}.csv") for k in range(3)])
    DR.decide(d, did, True, "me")
    # the parser reads files outside its folder: the runner refuses (they are copied in normally; here: absolute paths)
    out = DR.run_approved(d, did, st)
    assert out["status"] == "failed" and "may read only its own files" in " ".join(out["errors"])


def test_an_approved_draft_is_imported_and_read_as_ext(tmp_path, monkeypatch):
    from test_data import bars, T0, H4
    from bt.data import panel as P
    from bt.features import Context
    st = Store(str(tmp_path / "s")); d = DQ.DataDesk(str(tmp_path / "desk"), st, "c")
    did = DR.queue(d, [d.file("flows", {})], "x", "c"); DR.draft(d, did, lambda s, u: json.dumps(dict(MANI, parser=GOOD))); DR.decide(d, did, True)
    ddir = os.path.join(d.root, "drafts", did)

    def dl(m_, r_, log=print):                                                  # files inside the draft folder, as the downloader writes them
        os.makedirs(r_, exist_ok=True); out = []
        for k in range(3):
            f = os.path.join(r_, f"{k:06d}"); pd.DataFrame({"t": [T0 + k * H4], "v": [k + 1.0]}).to_csv(f, index=False); out.append(f)
        return out
    monkeypatch.setattr(DR, "download", dl)
    out = DR.run_approved(d, did, st)
    assert out["status"] == "imported", out.get("errors")
    assert d.requests()[0]["status"] == "available" and os.path.exists(os.path.join(st.root, "meta", "ext_etf_flows.json"))
    st.write("binance_archive", "bars", "4h", bars("binance:perp:BTCUSDT", 12)); snap.create(st, "e", "t")
    spec = {"schema": "data/1", "snapshot": "e", "venue": "binance", "bar": "4h", "tables": ["bars", "ext:etf_flows"],
            "from": pd.Timestamp(T0 + H4, unit="ns", tz="UTC").isoformat(), "to": pd.Timestamp(T0 + 10 * H4, unit="ns", tz="UTC").isoformat()}
    pn = P.build(st, spec); t = list(pn.times)
    v = Context(pn, np.ones(pn.shape, bool), "binance:perp:BTCUSDT").get("ext", name="etf_flows", field="flows")[:, 0]
    assert v[t.index(T0 + H4)] == 1.0 and v[t.index(T0 + 2 * H4)] == 2.0         # the row stamped T0 + 4h is known an hour later: read at 8h
    assert v[t.index(T0 + 3 * H4)] == 3.0


def test_the_engineer_gets_its_errors_back_and_a_failing_source_is_not_redrafted(tmp_path):
    d = DQ.DataDesk(str(tmp_path / "desk"), None, "c")
    assert len(DR.urls_of({"urls": {"pattern": "https://x.org/a?page={page}", "pages": [1, 5]}})) == 5
    seen = []

    def chat(system, user):
        seen.append(user)
        return json.dumps(dict(MANI, name="Bad-Name", parser=GOOD)) if len(seen) == 1 else json.dumps(dict(MANI, parser=GOOD))
    did = DR.queue(d, [d.file("flows", {})], "issuer pages on data.example.org", "c")
    m = DR.draft(d, did, chat)
    assert m["status"] == "awaiting approval" and m["attempts"] == 2 and "FAILED THESE CHECKS" in seen[1] and "name must" in seen[1]
    for _ in range(2):                                                       # two drafts for one source fail, even with feedback
        x = DR.queue(d, ["R1"], "the archive at data.example.org", "c"); DR.draft(d, x, lambda s, u: "not json")
    assert DR.failed_twice(d, "data.example.org announcements") and not DR.failed_twice(d, "other.org feed")
    assert "rejected by checks" in DR.drafts_text(d)
