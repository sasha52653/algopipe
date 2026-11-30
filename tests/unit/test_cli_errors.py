"""Broken inputs must fail cleanly: one JSON object on stdout, the right exit code, a message that names the problem."""
import json, os, shutil, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "golden"); sys.path.insert(0, G)
import make_golden as MG
from bt.cli import main


@pytest.fixture()
def env(tmp_path, monkeypatch):
    root = tmp_path / "store"
    shutil.copytree(os.path.join(G, "store"), root, ignore=shutil.ignore_patterns("models", "cache"))
    monkeypatch.setenv("BT_STORE", str(root)); monkeypatch.setenv("BT_RUNS", str(tmp_path / "runs"))
    def w(name, obj):
        p = tmp_path / name
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj)); return str(p)
    strat = {"schema": "strategy/1", "name": "s", "universe": MG.UNI, "bar": "4h", "signal": {"type": "expression", "expr": "-mom(bars=6)"},
             "portfolio": {"type": "top_bottom", "n_long": 2, "n_short": 2, "hold_bars": 6, "min_names": 6}}
    return {"w": w, "strategy": strat, "data": dict(MG.DATA), "exec": w("exec.json", MG.EXEC["research"])}


def run(capsys, *argv):
    rc = main(list(argv)); out = capsys.readouterr().out.strip().splitlines()[-1]
    return rc, json.loads(out)


def go(env, capsys, strategy=None, data=None, frm="2026-03-20 00:00", to=None):
    s = env["w"]("s.json", strategy if strategy is not None else env["strategy"]); d = env["w"]("d.json", data if data is not None else env["data"])
    return run(capsys, "run", s, "--data", d, "--exec", env["exec"], "--from", frm, *(["--to", to] if to else []))


def test_ok_baseline(env, capsys):
    rc, out = go(env, capsys)
    assert rc == 0 and "metrics" in out


@pytest.mark.parametrize("change, words", [
    (lambda e: (e["strategy"], dict(e["data"], snapshot="nope")), "snapshot 'nope' not found"),
    (lambda e: (dict(e["strategy"], bar="1h"), e["data"]), "differs from data bar"),
    (lambda e: (dict(e["strategy"], signal={"type": "expression", "expr": "mean(sigma, 5000)"}), e["data"]), "beyond the limit"),
    (lambda e: (dict(e["strategy"], signal={"type": "expression", "expr": "mom(bars=6) +"}), e["data"]), "expected"),
    (lambda e: (dict(e["strategy"], risk=[{"rule": "stop", "pct": 30}]), e["data"]), "fraction of the entry price"),
    (lambda e: (dict(e["strategy"], risk=[{"rule": "stop", "pct": 0.3, "sigma": 2}]), e["data"]), "exactly one of sigma or pct"),
    (lambda e: (dict(e["strategy"], signal={"type": "model"}), e["data"]), "signal"),
    (lambda e: (dict(e["strategy"], surprise=1), e["data"]), "surprise"),
    (lambda e: (e["strategy"], dict(e["data"], factor="hl:perp:NOPE")), "factor"),
])
def test_invalid_inputs_exit_2(env, capsys, change, words):
    s, d = change(env)
    rc, out = go(env, capsys, s, d)
    assert rc == 2 and out["error"] == "invalid_input" and words in out["detail"], out


def test_window_problems(env, capsys):
    rc, out = go(env, capsys, frm="2026-03-01 00:00")                         # no history to build the book
    assert rc == 2 and "bars of history" in out["detail"]
    rc, out = go(env, capsys, frm="2026-07-01 00:00")                         # after the data
    assert rc == 2 and "shorter than 2 bars" in out["detail"]


def test_bad_json_and_missing_file(env, capsys):
    s = env["w"]("bad.json", "{not json")
    rc, out = run(capsys, "run", s, "--data", env["w"]("d.json", env["data"]), "--exec", env["exec"], "--from", "2026-03-20 00:00")
    assert rc == 2
    rc, out = run(capsys, "run", "/no/such/file.json", "--data", env["w"]("d.json", env["data"]), "--exec", env["exec"], "--from", "2026-03-20 00:00")
    assert rc == 2 and "No such file" in out["detail"]


def test_empty_universe_runs_but_raises_an_alarm(env, capsys):
    s = dict(env["strategy"], universe=dict(MG.UNI, min_adv_usd=1e15))
    rc, out = go(env, capsys, s)
    assert rc == 0 and out["metrics"]["gross_exposure"] == 0 and any("no positions" in a for a in out["alarms"])


def test_bad_schemes(env, capsys):
    s = env["w"]("s.json", env["strategy"]); d = env["w"]("d.json", env["data"])
    base = {"schema": "validation/1", "split": {"type": "regimes", "data": "g", "windows": {"a": ["2026-03-20 00:00", None]}}, "pass": "all(regimes, net > 0)"}
    for sch, words in ((dict(base, split={"type": "sideways"}), "sideways"), (dict(base, pass_="x", **{"pass": "all(regimes, net >"}), "expected"),
                       (dict(base, split=dict(base["split"], data="other")), "was not given"),
                       (dict(base, search={"on": "nosuch", "grid": {"portfolio.hold_bars": [3]}, "select": {"maximize": "sharpe"}}), "not a window group")):
        sch.pop("pass_", None)
        rc, out = run(capsys, "validate", s, "--data", f"g={d}", "--exec", env["exec"], "--scheme", env["w"]("sch.json", sch))
        assert rc == 2 and words in out["detail"], (words, out)
    rc, out = run(capsys, "validate", s, "--data", d, "--exec", env["exec"], "--scheme", env["w"]("sch.json", base))
    assert rc == 2 and "key=spec.json" in out["detail"]
