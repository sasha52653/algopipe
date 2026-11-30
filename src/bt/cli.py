"""Command line. Every command prints one JSON object and sets an exit code:
0 ok / passed, 1 pass rule failed, 2 invalid input, 3 refused by governance, 4 internal error."""
from __future__ import annotations
import argparse, json, os, sys, time
import jsonschema

SCHEMA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "schemas")


def _store(a):
    from .data.store import Store
    return Store(a.store or os.environ.get("BT_STORE", "store"))


def _log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, file=sys.stderr, flush=True)      # log stamps only; never used in results


def status(st, now_ns: int, max_age_hours: float | None) -> dict:
    """Newest stored time per source/table/bar, and how old it is. stale lists series older than max_age_hours."""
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
                if max_age_hours is not None and age > max_age_hours:
                    stale.append(key)
    return {"series": out, "stale": stale}


def validate_file(path: str) -> dict:
    obj = json.load(open(path))
    kind = str(obj.get("schema", "")).split("/")[0]
    sp = os.path.join(SCHEMA_DIR, f"{kind}.schema.json")
    if not os.path.exists(sp):
        raise ValueError(f"unknown schema {obj.get('schema')!r}")
    errs = sorted(jsonschema.Draft202012Validator(json.load(open(sp))).iter_errors(obj), key=lambda e: list(e.path))
    if errs:
        raise ValueError("; ".join(f"{'/'.join(map(str, e.path)) or '.'}: {e.message}" for e in errs))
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
        return status(st, int(time.time()) * 10**9, a.max_age_hours)
    if a.action == "snapshot":
        m = snap.create(st, a.id, a.note or "")
        return {"id": m["id"], "content_hash": m["content_hash"], "n_files": m["n_files"], "n_rows": m["n_rows"]}
    if a.action == "check":
        man = snap.load(st, a.id); src = {"hyperliquid": "hyperliquid_api", "binance": "binance_archive"}[a.venue]
        bars = st.read(snap.select(man, src, "bars", a.bar)); fund = st.read(snap.select(man, src, "funding", None))
        f = quality.check_bars(bars, a.bar, src) + quality.check_funding(fund, src) + quality.check_coverage(bars, fund, src)
        by = {}
        for x in f: by[x["check"]] = by.get(x["check"], 0) + 1
        return {"snapshot": a.id, "venue": a.venue, "bar": a.bar, "findings": len(f), "by_check": by, "detail": f if a.detail else f[:20]}
    raise ValueError(a.action)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bt")
    p.add_argument("--store", default=None, help="store directory (default: $BT_STORE or ./store)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data"); d.add_argument("action", choices=["import-research", "sync", "status", "snapshot", "check"])
    d.add_argument("id", nargs="?"); d.add_argument("--note")
    d.add_argument("--hl-dir"); d.add_argument("--binance-dir"); d.add_argument("--map")
    d.add_argument("--source"); d.add_argument("--tables", default="bars,funding"); d.add_argument("--bar", default="4h")
    d.add_argument("--instruments"); d.add_argument("--month-from"); d.add_argument("--month-to")
    d.add_argument("--kinds", default="perp,hip3,spot"); d.add_argument("--since"); d.add_argument("--max-age-hours", type=float)
    d.add_argument("--venue", default="hyperliquid"); d.add_argument("--detail", action="store_true")
    c = sub.add_parser("check"); c.add_argument("file")
    a = p.parse_args(argv)
    try:
        if a.cmd == "check":
            validate_file(a.file); out = {"valid": True, "file": a.file}
        else:
            out = cmd_data(a)
        print(json.dumps(out, sort_keys=True, default=str))
        return 1 if isinstance(out, dict) and out.get("stale") else 0
    except (ValueError, FileNotFoundError, json.JSONDecodeError, jsonschema.ValidationError) as e:
        print(json.dumps({"error": "invalid_input", "detail": str(e)})); return 2
    except Exception as e:                                       # noqa: BLE001
        print(json.dumps({"error": "internal", "detail": f"{type(e).__name__}: {e}"})); return 4


if __name__ == "__main__":
    sys.exit(main())
