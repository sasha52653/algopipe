"""Python API; mirrors the command line one to one and returns what the commands print."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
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


def backtest(strategy, data, execution, store: Store, frm: str, to: str | None = None, panel=None, signal=None, cx=None) -> dict:
    """One backtest measured on [frm, to), nothing recorded. signal: a precomputed (n_times, n_main) score array that
    replaces the strategy's own signal (walk-forward model predictions); cx: a Context to reuse (same panel, same universe)."""
    s, ds, ex = ST.load(_obj(strategy)), _obj(data), EX.load(_obj(execution))
    from .schemas import validate
    validate(ds, "data")
    if s["bar"] != ds["bar"]:
        raise ValueError(f"strategy bar {s['bar']} differs from data bar {ds['bar']}")
    pn = panel if panel is not None else P.build(store, ds)
    factor = ds.get("factor") or DEFAULT_FACTOR[ds["venue"]]
    if factor not in pn.instruments:
        raise ValueError(f"factor {factor} is not in the panel")
    mv = pn.main_view()                                      # features and signals on the main-venue columns only
    if cx is None or cx.panel is not mv:
        cx = Context(mv, ST.build.universe_mask(s, mv), factor)
    Wt = ST.decisions(s, cx, store, pn, signal=signal)
    start = int(np.searchsorted(pn.times, to_ns(frm), side="left"))
    end = int(np.searchsorted(pn.times, to_ns(to), side="left")) if to else len(pn.times)
    hold = int(s["portfolio"].get("hold_bars", 1)); delay = EX.delay_bars(ex) + int(s.get("schedule", {}).get("delay_bars", 0))
    if start < hold + delay + 1:
        raise ValueError(f"--from leaves {start} bars of history in the panel; the book needs {hold + delay + 1} to build")
    if end - start < 2:
        raise ValueError("measured window shorter than 2 bars")
    fee, slip = EX.cost_rates(ex, pn.instruments)
    ret = pd.DataFrame(pn["close"]).pct_change(fill_method=None).to_numpy() if mv is not pn else cx.get("ret")
    led = simulate(Wt, hold, pn.times, pn.instruments, pn["close"], ret,
                   pn.fields.get("funding") if EX.funding_enabled(ex) else None, fee, slip, start, end, delay)
    mb = led.bars[led.bars["phase"] == "measure"]
    rows = np.searchsorted(pn.times, mb["time"].to_numpy())
    met = M.compute(mb, pn.bar, cx.get("factor_ret")[rows], cx.get("alt_ret")[rows])
    bi = led.by_instrument
    if s["portfolio"]["type"] == "pair":                       # judge concentration per asset: both legs of a pair together
        back = {p: m for m, p in pn.meta["joins"][s["portfolio"]["join"]].items()}
        bi = bi.assign(instrument=bi["instrument"].map(lambda i: back.get(i, i))).groupby("instrument", as_index=False).sum()
    al = M.alarms(met, bi, mb)
    if s["signal"]["type"] == "model" and "model_id" in s["signal"]:
        from . import models
        tt = models.load(store, s["signal"]["model_id"]).get("trained_through")
        if tt and to_ns(tt) >= int(mb["time"].iloc[0]):
            al.append(f"model {s['signal']['model_id']} was trained on labels up to {tt}: the measured window overlaps its training data")
    window = {"from": frm, "to": to, "first_measured": str(np.datetime64(int(mb["time"].iloc[0]), "ns")) + "Z",
              "last_measured": str(np.datetime64(int(mb["time"].iloc[-1]), "ns")) + "Z", "build_bars": hold + delay,
              "venue": ds["venue"], "t0": int(mb["time"].iloc[0]), "t1": int(mb["time"].iloc[-1])}
    return {"metrics": met, "alarms": al, "window": window, "ledger": led, "strategy": s, "execution": ex, "cx": cx,
            "factor_ret": cx.get("factor_ret")[rows], "alt_ret": cx.get("alt_ret")[rows]}


def run(strategy, data, execution, store: Store, frm: str, to: str | None = None, runs: str | None = "runs", panel=None, campaign: str = "default") -> dict:
    """One backtest measured on [frm, to); the book is built from data before frm. Returns {run_id, run_dir, metrics, ...}.
    runs=None runs without recording (tests, acceptance checks); every recorded run is a trial of its family."""
    s, ds, ex = ST.load(_obj(strategy)), _obj(data), EX.load(_obj(execution))
    if runs is not None:
        from .validation import governance as GV
        GV.Vault(runs).check([{"venue": ds["venue"], "t0": to_ns(frm), "t1": to_ns(to) if to else None}], consume_for="run")
    out = backtest(s, ds, ex, store, frm, to, panel)
    met, al, window, led = out["metrics"], out["alarms"], out["window"], out["ledger"]
    if runs is None:
        return out
    man_snap = snap.load(store, ds["snapshot"])
    code = R.code_state()
    inputs = {"strategy": s, "data": ds, "execution": ex, "scheme": None, "window": {"from": frm, "to": to}}
    rid = R.run_id(inputs, man_snap["content_hash"], code["commit"]); fam = R.family_id(s)
    reg = R.Registry(runs)
    reg.append({"run_id": rid, "family": fam, "config": R.config_id(s, ex), "kind": "run", "status": "ok", "trial": True, "dev": code["dev"], "campaign": campaign,
                "net": met.get("net"), "sharpe": met.get("sharpe"), "sharpe_daily": met.get("sharpe_daily"), "strategy": s.get("name"),
                "windows": [{"venue": window["venue"], "t0": window["t0"], "t1": window["t1"]}]})
    tr = reg.trials(fam)
    manifest = {"schema": "manifest/1", "run_id": rid, "family": fam, "inputs": inputs,
                "hashes": {k: hash_obj(v) for k, v in inputs.items() if v is not None},
                "snapshot": {"id": man_snap["id"], "content_hash": man_snap["content_hash"]}, "code": code, "versions": R.versions(), "seed": 0}
    result = {"schema": "result/1", "run_id": rid, "verdict": None, "dev": code["dev"], "window": window, "metrics": met, "alarms": al,
              "trials": tr}
    d = R.write_run(reg, rid, manifest, result, led)
    out.update({"run_id": rid, "run_dir": d, "family": fam, "trials": tr, "dev": code["dev"]})
    return out
