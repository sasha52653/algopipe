"""Walk-forward prediction jobs: a job run in a subprocess (the VPS backend) fills the cache the pilot reads; the SSH
backend's copy-run-copy-back sequence against a fake remote (a local folder); dispatch across backends and the
fall-back to the VPS; the pilot using jobs for model strategies."""
import json, os, shutil, subprocess
import pytest
from bt import jobs as J
from bt.data.store import Store
from bt.validation import Session
from pilot import jobs as PJ, loop as LP, proposers as PR
from test_pilot import cfg, ml_strat, ML  # noqa: F401
import make_golden as MG


def _spec(cfg, s):
    pl = LP.Pilot(dict(cfg, ml=ML), None, log=lambda m: None)
    return pl, pl.ml_fill(s)


def test_local_job_fills_the_cache_the_session_reads(cfg):
    pl, s = _spec(cfg, ml_strat())
    st = Store(cfg["store"])
    r = PJ.Runner(st, pl.datas, [PJ.Local(st)], log=lambda m: None)
    out = r.ensure([(s, "g", pl.refit), (s, "g", pl.refit)])                   # the same job twice is run once
    assert len(out) == 1 and out[0]["backend"] == "vps" and out[0]["done"]
    sp = J.spec(pl.datas, s, "g", pl.refit)
    assert J.done(st, sp) and all(os.path.exists(os.path.join(st.root, f)) for f in J.files(st, sp))
    assert r.ensure([(s, "g", pl.refit)]) == []                                # cached
    logs = []
    Session(st, pl.datas, logs.append).model_signal(s, "g", pl.refit)
    assert any("from cache" in m for m in logs)
    bad = dict(sp, code="0" * 16)
    with pytest.raises(RuntimeError, match="training code differs"):
        J.run(st, bad)
    with pytest.raises(RuntimeError, match="library versions differ"):
        J.run(st, dict(sp, libs=dict(sp["libs"], numpy="0.0.1")))


class FakeRemote:
    """ssh runs the command locally (remote paths are local folders); rsync copies with shutil."""
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, cmd, timeout=None, input_=None):
        self.calls.append(cmd[0])
        if self.fail and cmd[0] == "ssh" and "bt.jobs run" in cmd[-1]:
            raise RuntimeError("pod gone")
        if cmd[0] == "ssh":
            env = dict(os.environ)
            r = subprocess.run(["bash", "-c", cmd[-1]], capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-500:])
            return r.stdout
        src, dst = [x.split(":", 1)[1] if "@" in x.split("/")[0] else x for x in cmd[-2:]]
        if os.path.isdir(src.rstrip("/")):
            shutil.copytree(src.rstrip("/"), dst.rstrip("/"), dirs_exist_ok=True)
        else:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True); shutil.copy2(src, dst)
        return ""


def test_ssh_backend_copies_code_and_snapshot_runs_and_copies_back(cfg, tmp_path):
    pl, s = _spec(cfg, ml_strat(params={"alpha": 3.0}))
    st = Store(cfg["store"]); remote = tmp_path / "remote"
    fake = FakeRemote()
    b = PJ.SSH(st, host="pod", port=22, remote_repo=str(remote / "algopipe"), remote_store=str(remote / "store"), python="python3", runner=fake)
    from bt import train as TR
    b.ready = " ".join(f"{k}=={v}" for k, v in sorted(TR.lib_versions().items()) if v) + " jsonschema"   # skip installing packages on the 'pod'
    r = PJ.Runner(st, pl.datas, [b], log=lambda m: None)
    import sys
    b.python = sys.executable
    out = r.ensure([(s, "g", pl.refit)])
    assert out[0]["backend"] == "ssh" and os.path.exists(remote / "store" / "snapshots" / "golden.json")
    assert os.path.exists(remote / "algopipe" / "src" / "bt" / "jobs.py")
    sp = J.spec(pl.datas, s, "g", pl.refit)
    assert J.done(st, sp) and all(os.path.exists(os.path.join(st.root, f)) for f in J.files(st, sp))   # copied back


def test_dispatch_uses_both_backends_and_falls_back_to_the_vps(cfg, tmp_path):
    pl, s = _spec(cfg, ml_strat(params={"alpha": 7.0}))
    st = Store(cfg["store"])
    b = PJ.SSH(st, host="pod", port=22, remote_repo=str(tmp_path / "r" / "a"), remote_store=str(tmp_path / "r" / "s"), runner=FakeRemote(fail=True))
    from bt import train as TR
    b.ready = " ".join(f"{k}=={v}" for k, v in sorted(TR.lib_versions().items()) if v) + " jsonschema"
    r = PJ.Runner(st, pl.datas, [PJ.Local(st), b], log=lambda m: None)
    s2 = pl.ml_fill(ml_strat(params={"alpha": 9.0}))
    out = r.ensure([(s, "g", pl.refit), (s2, "g", pl.refit)])
    assert len(out) == 2 and {o["backend"] for o in out} == {"vps"}          # the 'pod' failed: both ran on the VPS


def test_runpod_backend_is_off_without_keys(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    st = Store(cfg["store"])
    logs = []
    r = PJ.Runner.from_config(st, {}, {"vps_workers": 2, "runpod": {"api_key_file": str(tmp_path / "none"), "ssh_key": str(tmp_path / "k"),
                                                                     "network_volume": "x"}}, log=logs.append)
    assert [b.name for b in r.backends] == ["vps"] and "VPS only" in logs[0]


def test_pilot_uses_jobs_for_model_strategies(cfg):
    c = dict(cfg, ml=dict(ML, compute={"vps_workers": 1}), budget={"proposals": 1, "usd": 1.0})
    pl = LP.Pilot(c, PR.ScriptedProposer([ml_strat(params={"alpha": 2.0})]), log=lambda m: None)
    pl.run()
    assert pl.rows[0]["status"] == "ok" and pl.rows[0].get("validation")
    assert "g" in {h["key"] for h in pl.jobs.history} and all(h["backend"] == "vps" for h in pl.jobs.history)


def test_runpod_pod_lifecycle_with_a_fake_api(cfg, tmp_path, monkeypatch):
    key = tmp_path / "k"; key.write_text("private"); (tmp_path / "k.pub").write_text("ssh-ed25519 AAA test")
    st = Store(cfg["store"])
    b = PJ.RunPod(st, {"api_key_file": str(tmp_path / "none"), "ssh_key": str(key)}, runner=lambda cmd, timeout=None, input_=None: "")
    b.api_key = "x"
    calls = []
    state = {"created": 0}
    def api(method, path, body=None):
        calls.append((method, path, (body or {}).get("cpu", {}).get("vcpuCount") if body else None, (body or {}).get("action")))
        if method == "GET" and path == "/pods":
            return {"pods": [{"id": "old", "name": "algopipe-worker", "status": "EXITED"}]}
        if path == "/pods/old/action" and body["action"] == "start":
            raise RuntimeError("HTTP 409 host busy")
        if method == "POST" and path == "/pods":
            state["created"] += 1
            if body["cpu"]["vcpuCount"] == 8:
                raise RuntimeError("HTTP 400 no instances")
            return {"id": "new", "cost": 0.12}
        if method == "GET" and path == "/pods/new":
            return {"status": "RUNNING", "ssh": {"direct": {"host": "1.2.3.4", "port": 4022, "username": "root"}}}
        return {}
    monkeypatch.setattr(b, "api", api); monkeypatch.setattr(PJ.time, "sleep", lambda s: None)
    b.ensure_pod(lambda m: None)
    assert (b.host, b.port, b.pod_id) == ("1.2.3.4", 4022, "new")
    assert ("POST", "/pods/old/action", None, "terminate") in calls                 # could not start the old pod: replaced
    assert [c[2] for c in calls if c[:2] == ("POST", "/pods")] == [8, 8, 4]        # 8 vCPU twice (two flavors), then 4
    b.close(lambda m: None)
    assert calls[-1] == ("POST", "/pods/new/action", None, "terminate") and b.host is None   # no volume: terminated
