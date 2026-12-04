"""Command line. Every command prints one JSON object and sets an exit code:
0 ok / passed, 1 pass rule failed, 2 invalid input, 3 refused by governance, 4 internal error."""
from __future__ import annotations
import argparse, json, os, sys, time
import jsonschema


def _store(a):
    from .data.store import Store
    return Store(a.store or os.environ.get("BT_STORE", "store"))


def _log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, file=sys.stderr, flush=True)      # log stamps only; never used in results


def status(st, now_ns: int, max_age_hours: float | None, per_series: dict | None = None) -> dict:
    """Newest stored time per source/table/bar, and how old it is. stale lists series older than max_age_hours, or
    than per_series[name] for a series whose source/table/bar key contains name (e.g. {"instruments": 30} for a
    table synced once a day)."""
    import pyarrow.parquet as pq
    base = os.path.join(st.root, "raw"); out, stale = {}, []
    for src in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        for table in sorted(os.listdir(os.path.join(base, src))):
            for bar in sorted(os.listdir(os.path.join(base, src, table))):
                d = os.path.join(base, src, table, bar); fs = sorted(f for f in os.listdir(d) if f.endswith(".parquet"))
                if not fs:
                    continue
                t = pq.read_table(os.path.join(d, fs[-1]), columns=["time", "instrument"]).to_pandas()
                newest = int(t["time"].max()); age = (now_ns - newest) / 3.6e12
                key = f"{src}/{table}/{bar}"
                out[key] = {"newest": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(newest // 10**9)), "age_hours": round(age, 2), "files": len(fs),
                            "instruments_in_newest_file": int(t["instrument"].nunique()), "mb": round(sum(os.path.getsize(os.path.join(d, f)) for f in fs) / 1e6, 1)}
                lim = next((h for n_, h in (per_series or {}).items() if n_ in key.split("/")), max_age_hours)
                out[key]["max_age_hours"] = lim
                if lim is not None and age > lim:
                    stale.append(key)
    return {"series": out, "stale": stale}


def validate_file(path: str) -> dict:
    from .schemas import validate
    obj = json.load(open(path))
    validate(obj)
    return obj


def cmd_data(a) -> dict:
    from .data import snapshot as snap, importers, quality
    st = _store(a)
    if a.action == "import-research":
        out = {}
        if a.hl_dir: out["hyperliquid"] = importers.import_hl(st, a.hl_dir, _log)
        if a.binance_dir: out["binance"] = importers.import_binance(st, a.binance_dir, _log)
        if a.map: out["symbols"] = importers.import_symbol_map(st, a.map)
        return out
    if a.action == "sync":
        now_ns = int(time.time()) * 10**9                       # the only clock read in the package, with paper steps
        tables = a.tables.split(",")
        if a.source == "hyperliquid_api":
            from .data.adapters import hyperliquid_api as hl
            from .util import to_ns
            return hl.sync(st, tables, a.bar, now_ns, a.instruments.split(",") if a.instruments else None, kinds=tuple(a.kinds.split(",")),
                           since_ns=to_ns(a.since) if a.since else None, log=_log)
        if a.source == "binance_archive":
            from .data.adapters import binance_archive as ba
            import pandas as pd
            syms = a.instruments.split(",") if a.instruments else ba.list_symbols("perp")
            months = list(pd.period_range(a.month_from, a.month_to or a.month_from, freq="M").strftime("%Y-%m"))
            return ba.sync(st, tables, a.bar, syms, months, log=_log)
        raise ValueError(f"unknown source {a.source!r}")
    if a.action == "status":
        per = {}
        for x in a.max_age or []:
            k, _, v = x.partition("=")
            if not k or not v:
                raise ValueError(f"--max-age takes series=hours (e.g. instruments=30), got {x!r}")
            per[k] = float(v)
        return status(st, int(time.time()) * 10**9, a.max_age_hours, per)        # exit 1 when any series is stale
    if a.action == "derive":                                   # 5m / 15m / 1h bars from the 1-minute archive
        from .data import derive as DV
        import pandas as pd
        months = set(pd.period_range(a.month_from, a.month_to or a.month_from, freq="M").strftime("%Y-%m")) if a.month_from else None
        return DV.derive(st, tuple(a.bars.split(",")), months, log=_log)
    if a.action == "snapshot":
        m = snap.create(st, a.id, a.note or "")
        return {"id": m["id"], "content_hash": m["content_hash"], "n_files": m["n_files"], "n_rows": m["n_rows"]}
    if a.action == "check":
        from .data import panel as P
        man = snap.load(st, a.id); src = a.venue                       # every source of the venue, relistings applied: what panels see
        bars = P.read_effective(st, man, a.venue, "bars", a.bar); fund = P.read_effective(st, man, a.venue, "funding", None)
        f = quality.check_bars(bars, a.bar, src) + quality.check_funding(fund, src) + quality.check_coverage(bars, fund, src)
        by = {}
        for x in f: by[x["check"]] = by.get(x["check"], 0) + 1
        return {"snapshot": a.id, "venue": a.venue, "bar": a.bar, "findings": len(f), "by_check": by, "detail": f if a.detail else f[:20]}
    raise ValueError(a.action)


def _runs(a) -> str:
    return a.runs or os.environ.get("BT_RUNS", "runs")


def cmd_run(a) -> dict:
    from . import api, registry as R
    from .util import hash_obj
    try:
        res = api.run(a.strategy, a.data, a.exec, _store(a), a.frm, a.to, runs=_runs(a), campaign=a.campaign, engine=a.engine)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as e:
        try:
            raw = json.load(open(a.strategy))
            R.Registry(_runs(a)).append({"run_id": None, "family": R.family_id(raw) if isinstance(raw, dict) else None, "kind": "run",
                                         "status": "invalid", "trial": False, "detail": str(e)[:300], "strategy_hash": hash_obj(raw)[:16]})
        except Exception:                                        # noqa: BLE001  (unreadable file: nothing to attribute)
            pass
        raise
    out = {k: res[k] for k in ("run_id", "run_dir", "family", "trials", "dev", "metrics", "alarms", "window", "engine")}
    if a.report:
        from .report import render, render_chart
        out["report"] = render(res["run_dir"])["report"]
        out["chart"] = render_chart(res["run_dir"], _store(a)).get("chart")      # single-instrument runs: price with the trades
    return out


def cmd_report(a) -> dict:
    from .report import render, render_validation
    from .registry import safe_id
    d = os.path.join(_runs(a), safe_id(a.run_id, "run id"))
    kind = json.load(open(os.path.join(d, "manifest.json"))).get("kind")
    if kind == "validate":
        return render_validation(d)
    out = render(d)
    if os.environ.get("BT_STORE") or getattr(a, "store", None):       # price-and-trades chart for single-instrument runs
        from .report import render_chart
        ch = render_chart(d, _store(a), os.path.join(_runs(a), safe_id(a.baseline, "baseline run id")) if a.baseline else None,
                          [int(x) for x in a.avg.split(",")] if a.avg else None)
        out["chart"] = ch.get("chart")
        out["files"] = sorted(set(out.get("files", [])) | set(ch.get("files", [])))
        if not ch.get("chart"):
            out["chart_note"] = ch.get("reason")
    return out


def campaign_summary(reg, campaign: str) -> dict:
    """Every validation in a campaign, with its deflated Sharpe recomputed at the campaign's final trial count
    (a strategy validated early in a search was judged against fewer trials than it now faces)."""
    import numpy as np, pandas as pd
    from .validation import stats, daily, trial_sharpes, ref_windows, pool_daily, holdout_judgements
    from . import api
    tr = reg.trials_union(set(), campaign)
    n = max(tr["campaign"] or 1, tr["registry_total"] or 1)             # the count validate itself uses: every trial in the registry
    rows, elsewhere = [], []
    for r in reg.lines():
        if r.get("kind") != "validate" or r.get("campaign", "default") != campaign or r.get("status") != "ok":
            continue
        d = r.get("run_dir") or reg.run_dir(r["run_id"])
        if not os.path.exists(os.path.join(d, "result.json")):          # recorded from another runs folder (shared governance)
            elsewhere.append(r["run_id"]); continue
        res = json.load(open(os.path.join(d, "result.json")))
        prim = [w["name"] for w in res["windows"] if any(g in w["groups"] for g in ("confirm", "test", "tests", "folds", "regimes"))]
        x = pool_daily([daily(pd.read_parquet(os.path.join(d, "ledger", f"{w.replace(':', '_')}.parquet"))) for w in prim])
        inp = json.load(open(os.path.join(d, "manifest.json")))["inputs"]
        name = res.get("strategy_name") or inp["strategy"].get("name")
        df = (inp["scheme"] or {}).get("deflate") or {}                   # the scheme's own way of counting, as validate used it
        if df.get("variance") == "null":
            sh, src = [], "null"
        else:
            sh, src, _ = trial_sharpes(reg, campaign, {res.get("family")}, ref_windows(inp["scheme"], inp["data"], inp["strategy"]["bar"]))
        used = {w.get("data") for g in ((inp["scheme"] or {}).get("split") or {}).values() if isinstance(g, list) for w in g if isinstance(w, dict)} - {None}
        dss = [inp["data"][k] for k in sorted(used) if k in inp["data"]] or list(inp["data"].values())   # the data its windows read, as validate counts
        n_now = holdout_judgements(reg.root, [x for d in dss for x in api.vault_windows(d, *api.read_span(d))]) if df.get("trials") == "holdout_judgements" else n
        rows.append({"run_id": r["run_id"], "strategy": name, "verdict": res["verdict"], "dsr_at_validation": res["deflated_sharpe"].get("dsr"),
                     "trials_at_validation": res["deflated_sharpe"].get("trials"), "trials_now": n_now,
                     "dsr_now": stats.deflated_sharpe(x, n_now, [v / np.sqrt(365) for v in sh]).get("dsr"), "variance_from": src})
    return {"campaign": campaign, "trials": tr, "trials_used": n, "validations": rows, "not_in_this_runs_folder": elsewhere}


def cmd_registry(a) -> dict:
    from . import registry as R
    reg = R.Registry(_runs(a))
    if a.action == "list":
        rows = reg.lines()[-a.limit:]
        return {"runs": rows, "total_lines": len(reg.lines())}
    if a.action == "show":
        d = reg.run_dir(a.run_id)                                # run_dir refuses ids that are not plain identifiers
        return {"result": json.load(open(os.path.join(d, "result.json"))), "manifest": json.load(open(os.path.join(d, "manifest.json")))}
    if a.action == "trials":
        if a.campaign:
            return reg.trials_union({a.run_id} if a.run_id else set(), a.campaign)
        return reg.trials(a.run_id)
    if a.action == "import-trials":
        fam = R.family_id(json.load(open(a.strategy))) if a.strategy else "prior"
        return R.import_trials(reg, a.count, a.campaign or "default", fam, a.note or "")
    if a.action == "campaign":
        return campaign_summary(reg, a.campaign or "default")
    if a.action == "verify":                                  # reads the chain, the vault and the frozen specs; raises if any was edited
        from .validation import governance as GV
        n = len(reg.lines()); v = GV.Vault(_runs(a)).list(); sp = GV.FrozenSpecs(_runs(a)).lines()
        return {"registry_lines": n, "governance_folder": reg.gov, "vault_windows": len(v["reserved"]), "frozen_specs": len(sp), "intact": True}
    if a.action == "reseal":
        return reg.reseal(a.note or "")
    if a.action == "mark-test":                               # run ids: the positional one and any --run-id
        return reg.mark_test(([a.run_id] if a.run_id else []) + (a.run_ids or []), a.note or "")
    raise ValueError(a.action)


def cmd_scores(a) -> dict:
    import numpy as np, pandas as pd
    from .data import scores as SC
    if a.file.endswith(".npz"):
        z = np.load(a.file, allow_pickle=False)
        df = pd.DataFrame({"time": z["t"].astype("int64"), "instrument": [a.prefix + str(x) for x in z["sym"]], "score": z[a.column]})
    else:
        df = pd.read_parquet(a.file)
    h = SC.put(_store(a), df)
    return {"scores_id": h, "rows": len(df), "instruments": int(df["instrument"].nunique())}


def _short(res: dict) -> dict:
    keep = ("run_id", "spec_id", "verdict", "exit_code", "reasons", "pass", "selected", "windows", "robustness", "baseline", "deflated_sharpe", "alarms",
            "trials", "campaign", "governance", "run_dir", "strategy_file")
    out = {k: res.get(k) for k in keep if k in res}
    for w in out.get("windows", []):
        w["metrics"] = {k: w["metrics"].get(k) for k in ("net", "sharpe", "sharpe_daily", "maxdd", "worst_day", "gross", "cost", "funding")}
    return out


def cmd_validate(a) -> dict:
    """One strategy: its result, exit code = verdict. Several strategies (a batch, e.g. from a proposer): panels and
    features are built once; one result per strategy; exit 0 when every strategy was evaluated (verdicts are inside),
    2 when any file was invalid input."""
    from .validation import validate, Session
    data = {}
    for d in a.data:
        if "=" not in d:
            raise ValueError(f"--data takes key=spec.json, got {d!r}")
        k, v = d.split("=", 1); data[k] = json.load(open(v))
    st = _store(a)
    files = []
    for f in a.strategy:
        files += sorted(os.path.join(f, x) for x in os.listdir(f) if x.endswith(".json")) if os.path.isdir(f) else [f]
    if len(files) == 1:
        res = validate(files[0], data, a.exec, a.scheme, st, runs=_runs(a), log=_log, campaign=a.campaign, planned_trials=a.planned_trials)
        return _short(res)
    sess = Session(st, data, _log); out, invalid = [], 0
    for f in files:
        try:
            r = _short(validate(f, data, a.exec, a.scheme, st, runs=_runs(a), log=_log, campaign=a.campaign, session=sess,
                                planned_trials=max(a.planned_trials or 0, len(files))))     # a batch is judged as a whole from its first file
        except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError, jsonschema.ValidationError) as e:
            r = {"verdict": "invalid", "exit_code": 2, "reasons": [str(e)]}; invalid += 1
        r["strategy_file"] = f; out.append(r)
    return {"batch": len(files), "passed": [r["strategy_file"] for r in out if r.get("verdict") == "pass"], "results": out,
            "exit_code": 2 if invalid else 0}


def cmd_vault(a) -> dict:
    from .validation import governance as GV
    v = GV.Vault(_runs(a))
    if a.action == "reserve":
        return v.reserve(a.venue, a.frm, a.to, a.note or "", bars=a.bars.split(",") if a.bars else None)
    if a.action == "end":
        return v.end(a.id, a.at, a.note or "")
    if a.action == "release":
        return v.release(a.id, a.note or "")
    return v.list()


def cmd_model(a) -> dict:
    from . import models
    feats = {"set": a.features} if not a.features.endswith(".json") else {"columns": json.load(open(a.features))}
    mid = models.put(_store(a), a.files, feats, a.note or "", a.trained_through)
    return {"model_id": mid, "boosters": len(a.files), "features": feats}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bt")
    p.add_argument("--store", default=None, help="store directory (default: $BT_STORE or ./store)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data"); d.add_argument("action", choices=["import-research", "sync", "status", "snapshot", "check", "derive"])
    d.add_argument("--bars", default="5m,15m,1h", help="derive: bars to build from 1-minute data")
    d.add_argument("id", nargs="?"); d.add_argument("--note")
    d.add_argument("--hl-dir"); d.add_argument("--binance-dir"); d.add_argument("--map")
    d.add_argument("--source"); d.add_argument("--tables", default="bars,funding"); d.add_argument("--bar", default="4h")
    d.add_argument("--instruments"); d.add_argument("--month-from"); d.add_argument("--month-to")
    d.add_argument("--kinds", default="perp,hip3,spot"); d.add_argument("--since"); d.add_argument("--max-age-hours", type=float)
    d.add_argument("--max-age", action="append", help="per-series limit, series=hours (repeatable), e.g. instruments=30")
    d.add_argument("--venue", default="hyperliquid"); d.add_argument("--detail", action="store_true")
    c = sub.add_parser("check"); c.add_argument("file")
    r = sub.add_parser("run", help="one backtest on one decision window [--from, --to)")
    r.add_argument("strategy"); r.add_argument("--data", required=True); r.add_argument("--exec", required=True)
    r.add_argument("--from", dest="frm", required=True); r.add_argument("--to", default=None)
    r.add_argument("--runs", default=None, help="runs directory (default: $BT_RUNS or ./runs)"); r.add_argument("--report", action="store_true")
    r.add_argument("--campaign", default="default")
    r.add_argument("--engine", choices=["auto", "vector", "event"], default="auto",
                   help="auto: the event engine when a stop, vol_target or kill_switch rule, maker fills or margin need it")
    rp = sub.add_parser("report"); rp.add_argument("run_id"); rp.add_argument("--runs", default=None)
    rp.add_argument("--baseline", default=None, help="run id of a comparison run over the same bars (for example buy and hold), drawn on the chart")
    rp.add_argument("--avg", default=None, help="moving-average lengths in bars to draw on the chart, e.g. 120,600 (default: those in the strategy's rule)")
    rg = sub.add_parser("registry"); rg.add_argument("action", choices=["list", "show", "trials", "import-trials", "campaign", "verify", "reseal", "mark-test"]); rg.add_argument("run_id", nargs="?")
    rg.add_argument("--run-id", dest="run_ids", action="append", help="mark-test: a run id (repeat for several)")
    rg.add_argument("--runs", default=None); rg.add_argument("--limit", type=int, default=20); rg.add_argument("--campaign")
    rg.add_argument("--count", type=int); rg.add_argument("--strategy"); rg.add_argument("--note")
    sc = sub.add_parser("scores", help="import external predictions"); sc.add_argument("action", choices=["import"]); sc.add_argument("file")
    sc.add_argument("--prefix", default="", help="prepended to symbols in an .npz (e.g. hl:perp:)"); sc.add_argument("--column", default="pred")
    md = sub.add_parser("model", help="store LightGBM boosters as one model bundle"); md.add_argument("action", choices=["import"])
    md.add_argument("files", nargs="+"); md.add_argument("--features", default="portable64", help="feature set name, or a JSON file of [name, feature, params] columns")
    md.add_argument("--note"); md.add_argument("--trained-through", help="last label time the training saw (in-sample alarm)")
    va = sub.add_parser("validate", help="full validation of one strategy under one scheme")
    va.add_argument("strategy", nargs="+", help="strategy files or directories of them (a batch shares panels and features)")
    va.add_argument("--data", action="append", required=True, help="key=spec.json, once per data key the scheme uses")
    va.add_argument("--campaign", default="default", help="trials are counted across all strategies validated under this name")
    va.add_argument("--planned-trials", type=int, default=None, help="strategies the whole search will try; the deflated Sharpe never uses fewer (a batch uses at least its size)")
    va.add_argument("--exec", required=True); va.add_argument("--scheme", required=True); va.add_argument("--runs", default=None)
    vt = sub.add_parser("vault", help="holdout windows"); vt.add_argument("action", choices=["reserve", "release", "end", "list"]); vt.add_argument("id", nargs="?")
    vt.add_argument("--bars", help="comma-separated timeframes the reservation holds out (default: all)"); vt.add_argument("--at", help="end: when the reservation ends")
    vt.add_argument("--venue"); vt.add_argument("--from", dest="frm"); vt.add_argument("--to"); vt.add_argument("--note"); vt.add_argument("--runs", default=None)
    a = p.parse_args(argv)
    try:
        if a.cmd == "check":
            validate_file(a.file)
            spec = json.load(open(a.file)); kind = str(spec.get("schema", "")).split("/")[0]
            if kind == "strategy":                            # the checks bt run would make: formulas, rule values, options not built yet
                from .strategy import load as _load; _load(spec)
            elif kind == "execution":
                from .execution import load as _load; _load(spec)
            elif kind == "validation":
                from .validation import load_scheme as _load; _load(spec)
            out = {"valid": True, "file": a.file}
        elif a.cmd == "run":
            out = cmd_run(a)
        elif a.cmd == "report":
            out = cmd_report(a)
        elif a.cmd == "registry":
            out = cmd_registry(a)
        elif a.cmd == "scores":
            out = cmd_scores(a)
        elif a.cmd == "model":
            out = cmd_model(a)
        elif a.cmd == "validate":
            out = cmd_validate(a)
            print(json.dumps(out, sort_keys=True, default=str)); return int(out.get("exit_code", 4))
        elif a.cmd == "vault":
            out = cmd_vault(a)
        else:
            out = cmd_data(a)
        print(json.dumps(out, sort_keys=True, default=str))
        return 1 if isinstance(out, dict) and out.get("stale") else 0
    except Exception as e:                                       # noqa: BLE001
        from .validation.governance import GovernanceError
        if isinstance(e, GovernanceError):
            print(json.dumps({"error": "refused", "detail": str(e)})); return 3
        if isinstance(e, (ValueError, FileNotFoundError, json.JSONDecodeError, jsonschema.ValidationError, KeyError)):
            print(json.dumps({"error": "invalid_input", "detail": str(e)})); return 2
        print(json.dumps({"error": "internal", "detail": f"{type(e).__name__}: {e}"})); return 4

if __name__ == "__main__":
    sys.exit(main())
