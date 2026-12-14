"""Python API; mirrors the command line one to one and returns what the commands print."""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
from .util import to_ns, hash_obj, BAR_NS
from .data.store import Store
from .data import panel as P, snapshot as snap
from .features import Context
from . import strategy as ST, execution as EX, metrics as M, registry as R
from .engine import simulate

DEFAULT_FACTOR = {"hyperliquid": "hl:perp:BTC", "binance": "binance:perp:BTCUSDT"}


from .registry import GovernanceError  # noqa: E402,F401  (one error type for every governance refusal)


def _obj(x):
    return json.load(open(x)) if isinstance(x, str) else x


def venues(ds: dict) -> list[str]:
    """The venues whose data a data spec reads: its own and those of the joins in extra."""
    out = [ds["venue"]]
    for e in ds.get("extra", []) or []:
        if e.get("venue") and e["venue"] not in out:
            out.append(e["venue"])
    return out


def vault_windows(ds: dict, t0: int, t1: int | None, **kw) -> list[dict]:
    """The vault's view of reading a data spec over [t0, t1]: one window per venue, with the spec's bar (a reservation
    can hold out some timeframes only)."""
    return [dict(kw, venue=v, t0=t0, t1=t1, bar=ds.get("bar")) for v in venues(ds)]


def read_span(ds: dict, s: dict | None = None, ex: dict | None = None, frm: str | None = None) -> tuple:
    """What a run on this data spec loads, for the vault: the panel reads the spec's whole span [from, to] whatever the
    measured window (its rows also shape how missing bars before the window are filled), so a run whose window stops
    before a holdout still needs a release when its data runs into one. An open-ended spec is open."""
    t0 = to_ns(ds["from"]) if ds.get("from") else build_start(s, ex, to_ns(frm))
    return t0, (to_ns(ds["to"]) if ds.get("to") else None)


def build_start(s: dict, ex: dict, frm_ns: int) -> int:
    """First bar the run decides and holds positions on: hold_bars + delay + 1 bars before the measured window (the
    staggered book is built before it), so a vault check covers the bars the run trades on, not only those it measures."""
    n = (int((s.get("portfolio") or {}).get("hold_bars", 1)) + int(((ex.get("fill") or {}).get("delay_bars")) or 0)
         + int(((s.get("schedule") or {}).get("delay_bars")) or 0) + 1)
    return frm_ns - n * BAR_NS[s["bar"]]


def engine_for(s: dict, ex: dict) -> str:
    """'event' when a risk rule, the fill model or margin depends on the path of positions, else 'vector'."""
    return "event" if ST.build.path_rules(s) or EX.needs_event(ex) else "vector"


def backtest(strategy, data, execution, store: Store, frm: str, to: str | None = None, panel=None, signal=None, cx=None, engine: str = "auto",
             _recorded: bool = False) -> dict:
    """One backtest measured on [frm, to), nothing recorded. signal: a precomputed (n_times, n_main) score array that
    replaces the strategy's own signal (walk-forward model predictions); cx: a Context to reuse (same panel, same universe).
    engine: auto (vectorized unless the strategy or execution needs the event engine), vector or event."""
    s, ds, ex = ST.load(_obj(strategy)), _obj(data), EX.load(_obj(execution))
    from .schemas import validate
    validate(ds, "data")
    if not _recorded and os.environ.get("BT_GOVERNANCE"):      # an unrecorded backtest may not look at a reserved holdout
        from .validation import governance as GV
        hit = GV.Vault(os.environ["BT_GOVERNANCE"]).touches(vault_windows(ds, *read_span(ds, s, ex, frm)))
        if hit:
            raise GovernanceError(f"window touches the holdout vault {hit[0]['id']}; an unrecorded backtest cannot use it (bt validate with a release can)")
    if s["bar"] != ds["bar"]:
        raise ValueError(f"strategy bar {s['bar']} differs from data bar {ds['bar']}")
    pn = panel if panel is not None else P.build(store, ds)
    factor = ds.get("factor") or DEFAULT_FACTOR[ds["venue"]]
    if factor not in pn.instruments:
        raise ValueError(f"factor {factor} is not in the panel")
    mv = pn.main_view()                                      # features and signals on the main-venue columns only
    if cx is None or cx.panel is not mv:
        cx = Context(mv, ST.build.universe_mask(s, mv), factor)
    need = engine_for(s, ex)
    eng = need if engine == "auto" else engine
    if eng not in ("vector", "event"):
        raise ValueError(f"engine must be auto, vector or event, not {engine!r}")
    if eng == "vector" and need == "event":
        raise ValueError("this strategy or execution spec depends on the path of positions (stop, vol_target, kill_switch, maker fills or margin); it needs the event engine")
    Wt, rebook = ST.decisions(s, cx, store, pn, signal=signal, with_rebook=True)
    start = int(np.searchsorted(pn.times, to_ns(frm), side="left"))
    end = int(np.searchsorted(pn.times, to_ns(to), side="left")) if to else len(pn.times)
    hold = int(s["portfolio"].get("hold_bars", 1)); delay = EX.delay_bars(ex) + int(s.get("schedule", {}).get("delay_bars", 0))
    if start < hold + delay + 1:
        raise ValueError(f"--from leaves {start} bars of history in the panel; the book needs {hold + delay + 1} to build")
    if end - start < 2:
        raise ValueError("measured window shorter than 2 bars")
    fee, slip = EX.cost_rates(ex, pn.instruments)
    ret = pd.DataFrame(pn["close"]).pct_change(fill_method=None).to_numpy() if mv is not pn else cx.get("ret")
    fund = pn.fields.get("funding") if EX.funding_enabled(ex) else None
    sigma = _sigma_full(cx, pn, mv)
    from .data.universe import adv_usd
    impact = EX.impact_model(ex, adv_usd(pn, 7) if ex["fill"]["type"] == "taker_impact" else None, sigma, cx.bpd)
    engine_info = {"engine": eng}
    if eng == "vector":
        led = simulate(Wt, hold, pn.times, pn.instruments, pn["close"], ret, fund, fee, slip, start, end, delay, impact=impact, rebalance=bool(ex.get("charge_rebalance")))
    else:
        if ex.get("charge_rebalance"):
            raise ValueError("charge_rebalance is implemented in the vectorized engine only (this strategy or execution needs the event engine)")
        from .engine.event import simulate_event, parse_rules
        led, extras = simulate_event(Wt, hold, pn.times, pn.instruments, pn["close"], pn["high"], pn["low"], ret, fund, sigma, fee, slip, start, end,
                                     delay, rules=parse_rules(s.get("risk"), hold), rebook=rebook, execution=ex["fill"],
                                     maker_fee=EX.maker_rates(ex, pn.instruments), impact=impact, margin=ex.get("margin"),
                                     open_=pn.fields.get("open"), bpd=cx.bpd)
        engine_info = {k: v for k, v in extras.items() if k not in ("events", "state")}
        engine_info["_events"] = extras["events"]; engine_info["_state"] = extras["state"]
    mb = led.bars[led.bars["phase"] == "measure"]
    rows = np.searchsorted(pn.times, mb["time"].to_numpy())
    met = M.compute(mb, pn.bar, cx.get("factor_ret")[rows], cx.get("alt_ret")[rows])
    bi = led.by_instrument
    if s["portfolio"]["type"] == "pair":                       # judge concentration per asset: both legs of a pair together
        back = {p: m for m, p in pn.meta["joins"][s["portfolio"]["join"]].items()}
        bi = bi.assign(instrument=bi["instrument"].map(lambda i: back.get(i, i))).groupby("instrument", as_index=False).sum()
    al = M.alarms(met, bi, mb)
    met.update(M.concentration(bi, mb))
    if s["signal"]["type"] == "model" and "model_id" in s["signal"]:
        from . import models
        tt = models.load(store, s["signal"]["model_id"]).get("trained_through")
        if tt and to_ns(tt) >= int(mb["time"].iloc[0]):
            al.append(f"model {s['signal']['model_id']} was trained on labels up to {tt}: the measured window overlaps its training data")
    window = {"from": frm, "to": to, "first_measured": str(np.datetime64(int(mb["time"].iloc[0]), "ns")) + "Z",
              "last_measured": str(np.datetime64(int(mb["time"].iloc[-1]), "ns")) + "Z", "build_bars": hold + delay,
              "venue": ds["venue"], "t0": int(mb["time"].iloc[0]), "t1": int(mb["time"].iloc[-1])}
    events, state = engine_info.pop("_events", None), engine_info.pop("_state", None)
    return {"metrics": met, "alarms": al, "window": window, "ledger": led, "strategy": s, "execution": ex, "cx": cx,
            "factor_ret": cx.get("factor_ret")[rows], "alt_ret": cx.get("alt_ret")[rows], "engine": engine_info, "events": events, "state": state}


def _sigma_full(cx, pn, mv) -> np.ndarray:
    """Per-bar volatility for every column of the full panel: the sigma feature for main-venue columns, and the same
    rolling window on their own log returns (no cross-sectional floor) for partner columns added by a join, so that
    maker limits, stops and impact costs also work on the partner leg of a pair."""
    x = cx.get("sigma")
    if mv is pn:
        return x
    out = np.full(pn.shape, np.nan); ix = np.asarray(mv.meta["full_index"]); out[:, ix] = x
    rest = np.setdiff1d(np.arange(pn.shape[1]), ix)
    if len(rest):
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = pd.DataFrame(np.log(pn["close"][:, rest])).diff()
        out[:, rest] = lr.rolling(14 * cx.bpd, min_periods=7 * cx.bpd).std().to_numpy()
    return out


def run(strategy, data, execution, store: Store, frm: str, to: str | None = None, runs: str | None = "runs", panel=None, campaign: str = "default",
        engine: str = "auto", signal=None, signal_inputs: dict | None = None) -> dict:
    """One backtest measured on [frm, to); the book is built from data before frm. Returns {run_id, run_dir, metrics, ...}.
    runs=None runs without recording (tests, acceptance checks): it is an unrecorded backtest, so with BT_GOVERNANCE set
    it may not touch a reserved holdout. Every recorded run is a trial of its family. A vault release is checked before
    the run and consumed (by this run id) only once the run has a result.
    signal: a precomputed (n_times, n_main) score array (walk-forward predictions of a model_spec strategy) with
    signal_inputs, everything it was computed from (refit block, training data specs), recorded as part of the run."""
    s, ds, ex = ST.load(_obj(strategy)), _obj(data), EX.load(_obj(execution))
    if signal is not None and not signal_inputs:
        raise ValueError("a recorded run with a precomputed signal needs signal_inputs: what the signal was computed from")
    if runs is None:
        return backtest(s, ds, ex, store, frm, to, panel, signal=signal, engine=engine, _recorded=False)
    from .validation import governance as GV
    vw = vault_windows(ds, *read_span(ds, s, ex, frm))
    GV.Vault(runs).check(vw, consume_for=None)
    out = backtest(s, ds, ex, store, frm, to, panel, signal=signal, engine=engine, _recorded=True)
    met, al, window, led = out["metrics"], out["alarms"], out["window"], out["ledger"]
    man_snap = snap.load(store, ds["snapshot"])
    code = R.code_state()
    inputs = {"strategy": s, "data": ds, "execution": ex, "scheme": None, "window": {"from": frm, "to": to}}
    if engine != "auto":
        inputs["engine"] = engine                           # a forced engine is part of what was run
    if signal_inputs:
        inputs["signal_inputs"] = signal_inputs             # how the walk-forward signal was made
    rid = R.run_id(inputs, man_snap["content_hash"], code["commit"]); fam = R.family_id(s)
    releases = GV.Vault(runs).check(vw, consume_for=rid)
    reg = R.Registry(runs)
    reg.append({"run_id": rid, "family": fam, "config": R.config_id(s, ex), "kind": "run", "status": "ok", "trial": True, "dev": code["dev"], "campaign": campaign,
                "net": met.get("net"), "sharpe": met.get("sharpe"), "sharpe_daily": met.get("sharpe_daily"), "strategy": s.get("name"),
                "run_dir": os.path.abspath(reg.run_dir(rid)),
                "windows": vault_windows(ds, window["t0"], window["t1"] + 1)})   # end not included; every venue the data spec reads
    tr = reg.trials(R.family_ids(s))
    manifest = {"schema": "manifest/1", "run_id": rid, "family": fam, "inputs": inputs,
                "hashes": {k: hash_obj(v) for k, v in inputs.items() if v is not None},
                "snapshot": {"id": man_snap["id"], "content_hash": man_snap["content_hash"]}, "code": code, "versions": R.versions(), "seed": 0}
    result = {"schema": "result/1", "run_id": rid, "verdict": None, "dev": code["dev"], "window": window, "metrics": met, "alarms": al,
              "trials": tr, "engine": out["engine"], "vault_releases": releases}
    d = R.write_run(reg, rid, manifest, result, led, events=out.get("events"))
    out.update({"run_id": rid, "run_dir": d, "family": fam, "trials": tr, "dev": code["dev"]})
    return out
