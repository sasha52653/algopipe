"""Run directories and the run registry.

<runs>/<run_id>/manifest.json   inputs (full copies), their hashes, snapshot, code commit, package versions
<runs>/<run_id>/result.json     window, metrics, alarms, trial counts (no wall-clock times: reruns are byte-identical)
<runs>/<run_id>/ledger/*.parquet
<runs>/registry.jsonl           append-only, one line per run attempt, including invalid ones (those are not trials)

run_id    = first 16 hex of sha256 over the canonical JSON of strategy, data spec, execution spec, scheme, window,
            snapshot content hash and code commit.
family_id = hash of the strategy with its name and every numeric value blanked: strategies that differ only in numbers
            share a family. Trials of a family = distinct run_ids recorded for it. Phase 4 refines families with search blocks.
A run from a working tree with uncommitted changes is marked dev (counted as a trial; it can never pass a validation).
"""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from .util import canonical_json, hash_obj

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def code_state() -> dict:
    try:
        commit = subprocess.run(["git", "-C", PKG_DIR, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", PKG_DIR, "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip() != ""
    except Exception:                                                   # noqa: BLE001  (not a git checkout)
        commit, dirty = "unknown", True
    return {"commit": commit, "dev": dirty}


def versions() -> dict:
    import numpy, pandas, pyarrow
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__, "pyarrow": pyarrow.__version__}


def _blank(o):
    if isinstance(o, dict):
        return {k: _blank(v) for k, v in o.items() if k != "name"}
    if isinstance(o, list):
        return [_blank(v) for v in o]
    if isinstance(o, bool) or not isinstance(o, (int, float)):
        return o
    return None


def family_id(strategy: dict) -> str:
    return hash_obj(_blank(strategy))[:16]


def config_id(strategy: dict, execution: dict) -> str:
    """A trial is one strategy configuration (strategy + execution); evaluating it on more windows is not a new trial."""
    return hash_obj({"s": {k: v for k, v in strategy.items() if k != "name"}, "e": {k: v for k, v in execution.items() if k != "name"}})[:16]


def run_id(inputs: dict, snapshot_hash: str, commit: str) -> str:
    return hash_obj({"inputs": inputs, "snapshot": snapshot_hash, "commit": commit})[:16]


class Registry:
    def __init__(self, root: str):
        self.root = os.path.abspath(root); os.makedirs(self.root, exist_ok=True)
        self.path = os.path.join(self.root, "registry.jsonl")

    def lines(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        return [json.loads(x) for x in open(self.path) if x.strip()]

    def trials(self, family: str | None = None) -> dict:
        """Distinct configurations tried per family (lines with trial=true; older lines without a config count by run_id)."""
        seen = {}
        for r in self.lines():
            if r.get("trial"):
                seen.setdefault(r["family"], set()).add(r.get("config") or r["run_id"])
        total = sum(len(v) for v in seen.values())
        return {"this_strategy_family": len(seen.get(family, ())) if family else None, "registry_total": total}

    def trials_union(self, families) -> dict:
        """Distinct configurations tried across several family ids (a validation's family and its candidates' own)."""
        fs, seen, total = set(families), set(), set()
        for r in self.lines():
            if r.get("trial"):
                total.add((r["family"], r.get("config") or r["run_id"]))
                if r["family"] in fs:
                    seen.add(r.get("config") or r["run_id"])
        return {"this_strategy_family": len(seen), "registry_total": len(total)}

    def family_sharpes(self, family: str) -> list[float]:
        """Daily Sharpe of each configuration tried in the family (last value recorded per configuration)."""
        out = {}
        for r in self.lines():
            if r.get("trial") and r.get("family") == family and r.get("sharpe_daily") is not None:
                out[r.get("config") or r["run_id"]] = float(r["sharpe_daily"])
        return list(out.values())

    def append(self, row: dict) -> int:
        """Append one line; returns its line number (0-based), which orders runs against frozen-spec registrations."""
        row = dict(row, recorded=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0); n = sum(1 for x in f if x.strip())
            f.write(json.dumps(row, sort_keys=True, default=float) + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
        return n

    def run_dir(self, rid: str) -> str:
        return os.path.join(self.root, rid)


def _parquet(df: pd.DataFrame, path: str) -> None:
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None), path,
                   compression="zstd", compression_level=3, write_statistics=False)


def write_run(reg: Registry, rid: str, manifest: dict, result: dict, ledger) -> str:
    d = reg.run_dir(rid); os.makedirs(os.path.join(d, "ledger"), exist_ok=True)
    for name, obj in (("manifest.json", manifest), ("result.json", result)):
        with open(os.path.join(d, name), "w") as f:
            f.write(json.dumps(obj, sort_keys=True, indent=1, default=float) + "\n")
    for name in ("bars", "positions", "fills", "by_instrument"):
        _parquet(getattr(ledger, name), os.path.join(d, "ledger", f"{name}.parquet"))
    return d
