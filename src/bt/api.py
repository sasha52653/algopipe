"""Python API; mirrors the command line one to one and returns what the commands print."""
from __future__ import annotations
import json
import numpy as np
from .util import to_ns, hash_obj
from .data.store import Store
from .data import panel as P, snapshot as snap
from .features import Context
from . import strategy as ST, execution as EX, metrics as M, registry as R
from .engine import simulate

DEFAULT_FACTOR = {"hyperliquid": "hl:perp:BTC", "binance": "binance:perp:BTCUSDT"}


class GovernanceError(RuntimeError):
    pass


def _obj(x):
    return json.load(open(x)) if isinstance(x, str) else x


def run(strategy, data, execution, store: Store, frm: str, to: str | None = None, runs: str | None = "runs", panel=None) -> dict:
    """One backtest on one decision window [frm, to). Returns {run_id, run_dir, metrics, alarms, trials, ...}.
    runs=None runs without recording (tests, acceptance checks); every recorded run is a trial."""
    s, ds, ex = ST.load(_obj(strategy)), _obj(data), EX.load(_obj(execution))
    from .schemas import validate
    validate(ds, "data")
    if s["bar"] != ds["bar"]:
        raise ValueError(f"strategy bar {s['bar']} differs from data bar {ds['bar']}")
    pn = panel if panel is not None else P.build(store, ds)
    factor = ds.get("factor") or DEFAULT_FACTOR[ds["venue"]]
    if factor not in pn.instruments:
        raise ValueError(f"factor {factor} is not in the panel")
    cx = Context(pn, ST.build.universe_mask(s, pn), factor)
    Wt = ST.decisions(s, cx, store)
    start = int(np.searchsorted(pn.times, to_ns(frm), side="left"))
    end = int(np.searchsorted(pn.times, to_ns(to), side="left")) if to else len(pn.times)
    hold = int(s["portfolio"].get("hold_bars", 1)); delay = EX.delay_bars(ex) + int(s.get("schedule", {}).get("delay_bars", 0))
    if end - start <= hold + delay + 1:
        raise ValueError("window shorter than the book build-up")
    fee, slip = EX.cost_rates(ex, pn.instruments)
    led = simulate(Wt, hold, pn.times, pn.instruments, pn["close"], cx.get("ret"),
                   pn.fields.get("funding") if EX.funding_enabled(ex) else None, fee, slip, start, end, delay)
    mb = led.bars[led.bars["phase"] == "measure"]
    rows = np.searchsorted(pn.times, mb["time"].to_numpy())
    met = M.compute(mb, pn.bar, cx.get("factor_ret")[rows], cx.get("alt_ret")[rows])
    al = M.alarms(met, led.by_instrument, mb)
    window = {"from": frm, "to": to, "first_measured": str(np.datetime64(int(mb["time"].iloc[0]), "ns")) + "Z",
              "last_measured": str(np.datetime64(int(mb["time"].iloc[-1]), "ns")) + "Z", "build_bars": hold + delay}
    out = {"metrics": met, "alarms": al, "window": window, "ledger": led}
    if runs is None:
        return out
    man_snap = snap.load(store, pn.snapshot_id)
    code = R.code_state()
    inputs = {"strategy": s, "data": ds, "execution": ex, "scheme": None, "window": {"from": frm, "to": to}}
    rid = R.run_id(inputs, man_snap["content_hash"], code["commit"]); fam = R.family_id(s)
    reg = R.Registry(runs)
    reg.append({"run_id": rid, "family": fam, "kind": "run", "status": "ok", "trial": True, "dev": code["dev"],
                "net": met.get("net"), "sharpe": met.get("sharpe"), "strategy": s.get("name")})
    tr = reg.trials(fam)
    manifest = {"schema": "manifest/1", "run_id": rid, "family": fam, "inputs": inputs,
                "hashes": {k: hash_obj(v) for k, v in inputs.items() if v is not None},
                "snapshot": {"id": man_snap["id"], "content_hash": man_snap["content_hash"]}, "code": code, "versions": R.versions(), "seed": 0}
    result = {"schema": "result/1", "run_id": rid, "verdict": None, "dev": code["dev"], "window": window, "metrics": met, "alarms": al,
              "trials": tr}
    d = R.write_run(reg, rid, manifest, result, led)
    out.update({"run_id": rid, "run_dir": d, "family": fam, "trials": tr, "dev": code["dev"]})
    return out
