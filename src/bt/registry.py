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
import fcntl, hashlib, json, os, re, subprocess, sys, time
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


_NUM = re.compile(r"(?<![A-Za-z_0-9.])-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def _blank(o, key=None):
    if isinstance(o, str) and key in ("expr", "when"):
        return _NUM.sub("#", o)                         # numbers inside formulas are tunable values too
    if isinstance(o, dict):
        return {k: _blank(v, k) for k, v in o.items() if k != "name"}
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


class GovernanceError(RuntimeError):
    pass


def gov_root(runs: str) -> str:
    """Where the registry, the frozen specs and the vault live. With BT_GOVERNANCE set they are shared by every runs
    folder, so pointing at a new, empty runs folder does not reset trial counts, prior results or the holdout vault."""
    return os.path.abspath(os.environ.get("BT_GOVERNANCE") or runs)


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Registry:
    """Append-only run registry. Every line carries the hash of the line before it, and a head file holds the line
    count and the last line's hash, so an edited, reordered, deleted or truncated line is detected the next time the
    registry is read (GovernanceError). A person who rewrites the whole chain by hand is not stopped by this: keep the
    governance folder writable only by the account that runs bt."""
    _cache: dict = {}

    def __init__(self, root: str):
        self.root = os.path.abspath(root); os.makedirs(self.root, exist_ok=True)
        self.gov = gov_root(root); os.makedirs(self.gov, exist_ok=True)
        self.path = os.path.join(self.gov, "registry.jsonl"); self.head = self.path + ".head"

    def lines(self) -> list[dict]:
        head = json.load(open(self.head)) if os.path.exists(self.head) else None
        if not os.path.exists(self.path):
            if head and head["n"] > 0:
                raise GovernanceError(f"{self.path} is missing but its head file records {head['n']} lines: the registry was removed")
            return []
        st = os.stat(self.path); key = (self.path, st.st_mtime_ns, st.st_size, json.dumps(head, sort_keys=True))
        if key in Registry._cache:
            return Registry._cache[key]
        raw = [x.rstrip("\n") for x in open(self.path) if x.strip()]; out = []; chained = False
        for i, x in enumerate(raw):
            r = json.loads(x)
            if "prev" in r:
                chained = True
                if r["prev"] != (_h(raw[i - 1]) if i else ""):
                    raise GovernanceError(f"{self.path}: line {i + 1} does not follow the line before it: the registry was edited")
            elif chained:
                raise GovernanceError(f"{self.path}: line {i + 1} has no link to the line before it: the registry was edited")
            out.append(r)
        if head and (len(raw) != head["n"] or (raw and _h(raw[-1]) != head["last"])):
            raise GovernanceError(f"{self.path} holds {len(raw)} lines but its head file records {head['n']}: lines were removed or changed")
        Registry._cache = {key: out}
        return out

    def reseal(self, note: str) -> dict:
        """After a deliberate manual repair: rebuild the chain and the head from the file as it stands, and record
        that this was done and why. The record stays in the registry."""
        if not note.strip():
            raise ValueError("a reseal needs a note saying what was changed by hand and why")
        raw = [json.loads(x) for x in open(self.path) if x.strip()] if os.path.exists(self.path) else []
        out = []
        for r in raw:
            r["prev"] = _h(out[-1]) if out else ""; out.append(json.dumps(r, sort_keys=True, default=float))
        with open(self.path, "w") as f:
            f.write("".join(x + "\n" for x in out))
        with open(self.head, "w") as h:
            h.write(json.dumps({"n": len(out), "last": _h(out[-1]) if out else ""}))
        Registry._cache = {}
        vault = os.path.join(self.gov, "vault.json"); specs = os.path.join(self.gov, "specs.jsonl")
        row = {"run_id": None, "family": None, "kind": "reseal", "status": "event", "trial": False, "note": note, "lines": len(out)}
        self.append(row)
        if os.path.exists(vault):
            self.append({"run_id": None, "family": None, "kind": "vault", "status": "event", "trial": False, "vault_hash": hashlib.sha256(open(vault, "rb").read()).hexdigest()[:16]})
        have = {json.loads(x)["spec_id"] for x in open(specs)} if os.path.exists(specs) else set()
        for sid in sorted({r["spec_id"] for r in raw if r.get("kind") == "spec"} - have - {r["spec_id"] for r in raw if r.get("kind") == "spec_void"}):
            self.append({"run_id": None, "family": None, "kind": "spec_void", "status": "event", "trial": False, "spec_id": sid})
        return {"resealed_lines": len(out), "note": note}

    def trials(self, family: str | None = None) -> dict:
        """Distinct configurations tried per family (lines with trial=true; older lines without a config count by run_id)."""
        seen = {}
        for r in self.lines():
            if r.get("trial"):
                seen.setdefault(r["family"], set()).add(r.get("config") or r["run_id"])
        total = sum(len(v) for v in seen.values())
        return {"this_strategy_family": len(seen.get(family, ())) if family else None, "registry_total": total}

    def trials_union(self, families, campaign: str | None = None) -> dict:
        """Distinct configurations tried: across several family ids (a validation's family and its candidates' own),
        in the campaign (every family tried under that name: a search over many formulas), and in the registry."""
        fs, seen, camp, total = set(families), set(), set(), set()
        for r in self.lines():
            if r.get("trial"):
                c = r.get("config") or r["run_id"]
                total.add((r["family"], c))
                if r["family"] in fs:
                    seen.add(c)
                if campaign is not None and r.get("campaign", "default") == campaign:
                    camp.add((r["family"], c))
        return {"this_strategy_family": len(seen), "campaign": len(camp) if campaign is not None else None, "registry_total": len(total)}

    def campaign_sharpes(self, campaign: str | None) -> list[float]:
        """Daily Sharpe of each configuration tried in the campaign (None: in the whole registry)."""
        out = {}
        for r in self.lines():
            if r.get("trial") and (campaign is None or r.get("campaign", "default") == campaign) and r.get("sharpe_daily") is not None:
                out[(r["family"], r.get("config") or r["run_id"])] = float(r["sharpe_daily"])
        return list(out.values())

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
            f.seek(0); prev = [x.rstrip("\n") for x in f if x.strip()]; n = len(prev)
            line = json.dumps(dict(row, prev=_h(prev[-1]) if prev else ""), sort_keys=True, default=float)
            f.write(line + "\n"); f.flush()
            with open(self.head + ".tmp", "w") as h:
                h.write(json.dumps({"n": n + 1, "last": _h(line)}))
            os.replace(self.head + ".tmp", self.head)
            fcntl.flock(f, fcntl.LOCK_UN)
        return n

    def run_dir(self, rid: str) -> str:
        return os.path.join(self.root, rid)


def import_trials(reg: "Registry", count: int, campaign: str, family: str, note: str) -> dict:
    """Record trials made outside the module (e.g. the research before it existed) so luck adjustments count them.
    Their Sharpes are unknown: they raise the trial count, not the variance estimate."""
    if count < 1 or not note.strip():
        raise ValueError("import-trials needs a positive --count and a --note saying where the trials come from")
    tag = hash_obj({"campaign": campaign, "family": family, "note": note, "count": count})[:10]
    if any(r.get("kind") == "prior_trial" and r.get("import_id") == tag for r in reg.lines()):
        raise ValueError("these trials were already imported")
    for i in range(count):
        reg.append({"run_id": None, "family": family, "config": f"prior:{tag}:{i}", "kind": "prior_trial", "status": "prior", "trial": True,
                    "campaign": campaign, "import_id": tag, "note": note if i == 0 else None})
    return {"imported": count, "campaign": campaign, "family": family, "import_id": tag, "trials": reg.trials_union({family}, campaign)}


def _parquet(df: pd.DataFrame, path: str) -> None:
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None), path,
                   compression="zstd", compression_level=3, write_statistics=False)


def write_run(reg: Registry, rid: str, manifest: dict, result: dict, ledger, events=None) -> str:
    d = reg.run_dir(rid); os.makedirs(os.path.join(d, "ledger"), exist_ok=True)
    for name, obj in (("manifest.json", manifest), ("result.json", result)):
        with open(os.path.join(d, name), "w") as f:
            f.write(json.dumps(obj, sort_keys=True, indent=1, default=float) + "\n")
    for name in ("bars", "positions", "fills", "by_instrument"):
        _parquet(getattr(ledger, name), os.path.join(d, "ledger", f"{name}.parquet"))
    if events is not None:                                        # event engine: stops, liquidation, kill switch
        _parquet(events, os.path.join(d, "ledger", "events.parquet"))
    return d
