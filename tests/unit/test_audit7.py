"""Fixes after the seventh audit (Neon): each test fails on the code before its fix."""
import copy, json, os, threading, time
import numpy as np, pandas as pd
import pytest
from bt import registry as R, strategy as ST
from bt.data import derive as DV
from bt.data.store import Store
from bt.strategy.build import InvalidSpec
from pilot import loop as LP, proposers as PR, jobs as PJ
from pilot.council import advance_round
from test_pilot import cfg, strat, A, C, UNI, ml_strat, ML  # noqa: F401
from test_derive import minutes


# ---- strategy specs: what a builder would silently drop or crash on is refused when the spec is loaded
def _with(pf=None, risk=None, post=None):
    s = copy.deepcopy(A)
    if pf is not None:
        s["portfolio"] = pf
    if risk is not None:
        s["risk"] = risk
    if post is not None:
        s["signal"]["post"] = post
    return s


@pytest.mark.parametrize("s, msg", [
    (_with(pf={"type": "top_bottom", "n_long": 3, "n_short": 3, "hold_bars": 6, "when": "mom(bars=6) > 0"}), "has no when"),
    (_with(pf={"type": "top_bottom", "top_n": 3, "hold_bars": 6}), "has no top_n"),
    (_with(pf={"type": "basket", "side": "short", "hold_bars": 6, "hedge": {"instrument": "factor"}},
           risk=[{"rule": "stop", "side": "both", "pct": 0.05, "cooloff_bars": 6}]), "hedged basket cannot use a stop with cooloff_bars"),
    (_with(pf={"type": "pair", "join": "spot", "hold_bars": 6}, risk=[{"rule": "stop", "side": "both", "pct": 0.05, "cooloff_bars": 6}]),
     "pair cannot use a stop with cooloff_bars"),
    (_with(pf={"type": "pair", "hold_bars": 6}), "needs join"),
    (_with(risk=[{"rule": "max_weight"}]), "needs per_instrument"),
    (_with(risk=[{"rule": "vol_target"}]), "needs annual_vol"),
    (_with(post=[{"op": "clip"}]), "needs lo"),
    (_with(post=[{"op": "demean_within", "by": {"feature": "vol_bucket", "params": {"n": 5}}}]), "takes \"by\": \"<feature name>\""),
])
def test_spec_errors_are_refused_at_load(s, msg):
    if s["portfolio"]["type"] in ("basket", "pair"):
        s["signal"] = {"type": "expression", "expr": "mom(bars=6) > 0"}
    with pytest.raises(InvalidSpec, match=msg):
        ST.load(s)


def test_an_empty_hedge_is_the_default_hedge_not_none(cfg):
    from bt import api
    from bt.data.store import Store as S
    base = {"type": "basket", "side": "short", "hold_bars": 6, "gross": 0.5}
    s1 = dict(copy.deepcopy(A), signal={"type": "expression", "expr": "mom(bars=6) > 0"}, portfolio=dict(base, hedge={}))
    s2 = dict(copy.deepcopy(s1), portfolio=dict(base, hedge={"instrument": "factor", "ratio": 1.0}))
    assert R.family_id(s1) == R.family_id(s2)
    st = S(cfg["store"]); d = cfg["data"]["g"]
    a = api.backtest(s1, d, cfg["execution"], st, cfg["dev"]["from"], cfg["dev"]["to"])["metrics"]
    b = api.backtest(s2, d, cfg["execution"], st, cfg["dev"]["from"], cfg["dev"]["to"])["metrics"]
    assert a["net"] == b["net"]


def test_bucket_neutral_refuses_a_continuous_bucket_feature():
    from bt.strategy import portfolio as PF
    T, N = 3, 20
    with pytest.raises(ValueError, match="whole numbers"):
        PF.bucket_neutral(np.ones((T, N)), np.full((T, N), 1e9), np.ones((T, N)), {"btc": np.zeros((T, N)), "alt": np.zeros((T, N))})


def test_feature_with_empty_brackets_is_the_same_family():
    s1 = dict(copy.deepcopy(A)); s1["signal"] = {"type": "expression", "expr": "-sum(lret, 3) / sigma"}
    s2 = dict(copy.deepcopy(A)); s2["signal"] = {"type": "expression", "expr": "-sum(lret(), 3) / sigma()"}
    assert R.family_id(s1) == R.family_id(s2)
    old = R.hash_obj({"family": 2, "s": R._blank2(R._defaults(s2), None, True)})[:16]      # how older lines spelled it
    assert old in R.family_ids(s2) and R.family_id(s1) in R.family_ids(s2)


def test_sigma_with_a_short_window_runs(cfg):
    from bt import api
    s = copy.deepcopy(A); s["signal"] = {"type": "expression", "expr": "-mom(bars=6) / sigma(days=3)"}
    api.backtest(s, cfg["data"]["g"], cfg["execution"], Store(cfg["store"]), cfg["dev"]["from"], cfg["dev"]["to"])


# ---- rules: only a boolean true passes
def test_a_number_or_nan_is_not_a_pass():
    assert LP._true(True) and LP._true(np.True_)
    assert not LP._true(float("nan")) and not LP._true(1.0) and not LP._true(None)


# ---- derived bars: the bar at a month's end waits for its last minute
def test_a_month_end_bar_is_not_written_short_a_minute(tmp_path):
    t0 = pd.Timestamp("2024-01-31 22:00", tz="UTC").value; end = pd.Timestamp("2024-02-01", tz="UTC").value
    m = minutes(n=120, ins=("binance:perp:AUSDT",), t0=t0).assign(avail_time=lambda d: d["time"])
    st = Store(str(tmp_path / "s")); st.write(DV.FROM, "bars", "1m", m[m["time"] < end])      # the next day's file is not there yet
    DV.derive(st, ("1h",))
    h = st.read(st.files(DV.SOURCE, "bars", "1h")) if st.files(DV.SOURCE, "bars", "1h") else pd.DataFrame(columns=["time"])
    assert end not in set(h["time"])
    st.write(DV.FROM, "bars", "1m", m[m["time"] >= end]); DV.derive(st, ("1h",))
    h = st.read(st.files(DV.SOURCE, "bars", "1h")); r = h[h["time"] == end].iloc[0]
    assert r["trades"] == 180.0                                                                # all 60 minutes


# ---- remote jobs
class FakeSSH(PJ.SSH):
    def __init__(self, store, files):
        super().__init__(store, host="h", port=22, runner=self._run); self.files = files; self.calls = []

    def prepare(self, sp, log):
        pass

    def _run(self, cmd, timeout=600, input_=None):
        self.calls.append(cmd)
        if cmd[0] == "rsync" and ":" not in cmd[-1]:                          # a copy back from the remote
            open(cmd[-1].rstrip("/"), "w").close()
        return json.dumps({"done": True, "files": self.files}) if cmd[0] == "ssh" else ""


@pytest.mark.parametrize("bad", ["../../etc/passwd", "/etc/passwd", "data/raw/x.parquet", "cache/../../x"])
def test_remote_job_files_must_stay_in_the_stores_caches(tmp_path, bad):
    st = Store(str(tmp_path / "s"))
    with pytest.raises(RuntimeError, match="outside the store"):
        FakeSSH(st, [bad]).run({"key": "k", "datas": {}}, lambda m: None)
    FakeSSH(st, ["cache/predictions/a.npz"]).run({"key": "k", "datas": {}}, lambda m: None)


class SlowLocal:
    name = "vps"

    def __init__(self, workers):
        self.workers, self.now, self.peak, self.lock = workers, 0, 0, threading.Lock()

    def run(self, sp, log):
        with self.lock:
            self.now += 1; self.peak = max(self.peak, self.now)
        time.sleep(0.05)
        with self.lock:
            self.now -= 1
        return {"backend": "vps"}


class Broken:
    name = "runpod"

    def __init__(self):
        self.workers, self.tries, self.closed = 2, 0, False

    def run(self, sp, log):
        self.tries += 1; raise RuntimeError("pod did not start")

    def close(self, log):
        self.closed = True


def test_a_failing_backend_is_dropped_for_good_and_fallbacks_wait_for_a_vps_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(PJ.J, "spec", lambda datas, s, key, refit: {"key": f"{s}-{key}", "datas": {}})
    monkeypatch.setattr(PJ.J, "path", lambda store, sp: str(tmp_path / sp["key"]))
    monkeypatch.setattr(PJ.J, "vault_check", lambda sp: None)
    loc, bad = SlowLocal(2), Broken()
    r = PJ.Runner(Store(str(tmp_path / "s")), {}, [loc, bad], log=lambda m: None)
    r.ensure([(i, "g", None) for i in range(6)])
    assert loc.peak <= 2 and bad.tries == 2 and bad.closed                     # never more VPS jobs than its workers
    r.ensure([(i, "h", None) for i in range(6)])
    assert bad.tries == 2                                                      # not tried again in later calls


def test_jobs_check_the_vault_before_anything_is_sent(tmp_path, monkeypatch):
    from bt.validation import governance as GV
    from bt.registry import GovernanceError
    runs = str(tmp_path / "runs"); os.makedirs(runs); monkeypatch.setenv("BT_GOVERNANCE", runs)
    GV.Vault(runs).reserve("binance", "2026-01-01", None, "holdout")
    ds = {"schema": "data/1", "snapshot": "x", "venue": "binance", "kind": "perp", "bar": "4h", "from": "2025-06-01 00:00", "to": "2026-03-01 00:00"}
    sent = []
    monkeypatch.setattr(PJ.J, "spec", lambda datas, s, key, refit: {"key": "k", "datas": {"d": ds}})
    monkeypatch.setattr(PJ.J, "path", lambda store, sp: str(tmp_path / "none"))

    class Remote(Broken):
        def run(self, sp, log):
            sent.append(sp); return {"backend": "runpod"}
    with pytest.raises(GovernanceError):
        PJ.Runner(Store(str(tmp_path / "s")), {}, [SlowLocal(0), Remote()], log=lambda m: None).ensure([(1, "d", None)])
    assert not sent


# ---- council: a sibling of a family validated this round counts as judged
class FakeP:
    def __init__(self):
        self.validated, self.advanced = set(), []

    def advance(self, r):
        self.validated.add(r["family"]); self.advanced.append(r["n"])


def test_a_round_holds_back_the_same_idea_as_a_sibling_of_a_validated_family():
    rows = [{"n": 1, "family": "F1", "eligible": True, "same_idea": []},
            {"n": 2, "family": "F1", "eligible": True, "same_idea": []},
            {"n": 3, "family": "F2", "eligible": True, "same_idea": ["#2"]}]
    P = FakeP(); sent = advance_round(rows, P)
    assert sent == [1] and P.advanced == [1]
    assert "family was validated this round" in rows[1]["stage"] and "same idea as #2" in rows[2]["stage"]


# ---- backfill: earlier model strategies are retrained on the new window and filed under their own configuration
def test_backfill_retrains_earlier_model_strategies(cfg):
    from kb import KB
    from test_stages import kb_block
    old = dict(cfg, campaign="old", ml=ML, budget={"proposals": 1, "usd": 1.0}, dev=dict(cfg["dev"], to="2026-04-05 00:00"),
               data=dict(cfg["data"], g=dict(cfg["data"]["g"], to="2026-04-05 00:00")))
    pl0 = LP.Pilot(old, PR.ScriptedProposer([ml_strat()]), log=lambda m: None); pl0.run()
    oc = pl0.rows[0]["config"]
    c = dict(cfg, campaign="new", ml=ML, out=cfg["out"] + "2", budget={"proposals": 1, "usd": 1.0})
    c["kb"] = dict(kb_block(c, os.path.dirname(c["out"])), analyst=False)
    pl = LP.Pilot(c, None, log=lambda m: None)
    r = pl.backfill()
    assert r["run_on_the_development_window"] == 1 and not r["failed"], r
    runs = [x for x in R.Registry(cfg["runs"]).lines() if x.get("kind") == "run" and x.get("campaign") == "old"]
    man = [json.load(open(os.path.join(x["run_dir"], "manifest.json")))["inputs"] for x in runs]
    new = [m for m in man if (m.get("signal_inputs") or {}).get("backfill_of") == oc]
    assert len(new) == 1 and new[0]["strategy"]["signal"]["model_spec"]["train"][0]["rows_to"] == c["dev"]["to"]   # retrained through the new window
    k = KB(c["kb"]["path"])
    res = k.q("SELECT config, t1 FROM results WHERE kind='run' AND campaign='old'")
    assert oc in set(res["config"]) and new[0]["strategy"] and R.config_id(new[0]["strategy"], new[0]["execution"]) not in set(res["config"])
    assert pl.backfill()["run_on_the_development_window"] == 0                 # filed under the old config: done


def test_a_model_run_past_its_training_end_is_not_a_development_result(tmp_path):
    from kb.store import stale_fit
    s = {"signal": {"type": "model", "model_spec": {"train": [{"rows_to": "2024-08-01 00:00"}]}}}
    t = lambda x: pd.Timestamp(x, tz="UTC").value
    assert stale_fit(s, t("2024-03-01"), t("2026-01-01"))                     # an old model scored on 2024-08..2026 without refits
    assert not stale_fit(s, t("2024-03-01"), t("2024-08-01"))                 # its own development run
    assert not stale_fit(s, t("2024-08-01"), t("2025-01-01"))                 # a validation run after the training end


def test_the_digest_uses_each_strategys_whole_window_not_a_tail_run(tmp_path):
    from kb import KB, View
    k = KB(str(tmp_path / "kb.sqlite")); D = 86400 * 10**9
    t0, t1 = pd.Timestamp("2024-01-01", tz="UTC").value, pd.Timestamp("2026-01-01", tz="UTC").value
    for i, (a, sh) in enumerate([(t0, 0.8), (t1 - 180 * D, 3.2)]):
        k.db.execute("INSERT INTO results (source, run_id, kind, label, config, family, campaign, venues, t0, t1, sharpe) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     ("research", f"r{i}", "run", f"l{i}", "c1", "f", "x", "binance", a, t1, sh))
    v = View(k, [{"venue": "binance", "from": "2024-01-01", "to": "2026-01-01"}])
    m = v.main_window(v.results())
    assert len(m) == 1 and m["sharpe"].iloc[0] == 0.8


def test_judging_windows_of_every_timeframe_judge_each_reader(cfg):
    from kb import windows_for
    from test_timeframes import two_timeframes
    c = two_timeframes(cfg); tfs = LP.tf_configs(c)
    _, j1 = windows_for(tfs["1h"]); _, j = windows_for(tfs["1h"], list(tfs.values()))
    starts = lambda js: {x["from"] for x in js}
    assert starts(windows_for(tfs["4h"])[1]) <= starts(j) and len(j) > len(j1)
