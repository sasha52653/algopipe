"""Run directories and the run registry.

<runs>/<run_id>/manifest.json   inputs (full copies), their hashes, snapshot, code commit, package versions
<runs>/<run_id>/result.json     window, metrics, alarms, trial counts (no wall-clock times: reruns are byte-identical)
<runs>/<run_id>/ledger/*.parquet
<runs>/registry.jsonl           append-only, one line per run attempt, including invalid ones (those are not trials)

run_id    = first 16 hex of sha256 over the canonical JSON of strategy, data spec, execution spec, scheme, window,
            snapshot content hash and code commit.
family_id = hash of the strategy in a canonical form: name dropped, every numeric value dropped (an explicit number and an
            omitted default are the same family), string defaults filled in, formulas re-spelled from their tokens with
            every number (and a sign written on it) replaced by '#', so spacing, '.5' against '0.5' or '-0.5' against
            '0.5' do not make a new family. Strategies that differ only in numbers share a family. Trials of a family =
            distinct configurations recorded for it. Lines written before this form (family id v1) are matched through
            family_ids(), which returns both ids; a line may also list further families it belongs to ("families").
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


def family_id_v1(strategy: dict) -> str:
    """The family id used before canonical forms (still matched against older registry lines)."""
    return hash_obj(_blank(strategy))[:16]


_UNARY_BEFORE = {"(", ",", "+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!=", "="}


def canonical_formula(f: str, empty_calls: bool = False) -> str:
    """A formula re-spelled from its tokens with numbers (and a sign written on a number) replaced by '#', and a feature
    called with empty brackets written as its bare name (sigma() and sigma are the same feature). empty_calls=True keeps
    the brackets: the spelling older registry lines used (family_ids matches both)."""
    from .strategy.expr import tokenize, ExprError
    try:
        toks = tokenize(f)
    except ExprError:
        return _NUM.sub("#", " ".join(f.split()))
    out, kinds = [], []
    for k, v in toks:
        if k == "num":
            if out and out[-1] == "-" and (len(out) == 1 or out[-2] in _UNARY_BEFORE):
                out[-1] = "#"; kinds[-1] = "num"
            else:
                out.append("#"); kinds.append("num")
        elif k == "str":
            out.append("'" + v + "'"); kinds.append(k)
        elif not empty_calls and v == ")" and len(out) >= 2 and out[-1] == "(" and kinds[-2] not in ("num", "str", "op") and out[-2] not in _UNARY_BEFORE and out[-2] != ")":
            out.pop(); kinds.pop()                                          # name() -> name
        else:
            out.append(v); kinds.append(k)
    return " ".join(out)


def _defaults(s: dict) -> dict:
    """String values the code assumes when a key is left out, written in, so leaving them out is not a new family."""
    import copy
    s = copy.deepcopy(s); pf = s.get("portfolio") if isinstance(s.get("portfolio"), dict) else {}
    w = {"top_bottom": "equal", "basket": "equal", "bucket_neutral": "inverse_vol"}.get(pf.get("type"))
    if w:
        pf.setdefault("weight", w)
    if pf.get("type") == "basket":
        pf.setdefault("side", "short")
    if isinstance(pf.get("hedge"), dict):
        pf["hedge"].setdefault("instrument", "factor")
    for r in s.get("risk") or []:
        if isinstance(r, dict) and r.get("rule") in ("stop", "take_profit", "trailing_stop"):
            r.setdefault("side", "both"); r.setdefault("check", "close")
    return s


_DROP = object()


def _blank2(o, key=None, empty_calls=False):
    if isinstance(o, str) and key in ("expr", "when"):
        return canonical_formula(o, empty_calls)
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if k == "name":
                continue
            b = _blank2(v, k, empty_calls)
            if b is not _DROP:
                out[k] = b
        return out
    if isinstance(o, list):
        return [None if (b := _blank2(v, None, empty_calls)) is _DROP else b for v in o]
    if isinstance(o, bool) or not isinstance(o, (int, float)):
        return o
    return _DROP


def family_id(strategy: dict) -> str:
    return hash_obj({"family": 2, "s": _blank2(_defaults(strategy))})[:16]


def family_ids(strategy: dict) -> set:
    """Every id this strategy's family has had (current and v1), for matching registry lines of any age."""
    return {family_id(strategy), family_id_v1(strategy),
            hash_obj({"family": 2, "s": _blank2(_defaults(strategy), None, True)})[:16]}   # before name() == name


def line_families(r: dict) -> set:
    return {r.get("family")} | set(r.get("families") or ())


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _window_match(x: dict, y: dict, share: float = 0.9) -> bool:
    if x.get("venue") != y.get("venue") or x.get("t0") is None or y.get("t0") is None:
        return False
    now = time.time_ns()
    a0, a1, b0, b1 = x["t0"], x.get("t1") or now, y["t0"], y.get("t1") or now
    ov = min(a1, b1) - max(a0, b0)
    return ov > 0 and ov >= share * max(a1 - a0, b1 - b0)


def same_windows(a: list[dict], b: list[dict]) -> bool:
    """True when every window of a matches one of b and every window of b one of a (same venue, overlap of at least 90%
    of the longer window). A run's line records its measured bars and a validation's line its split, which differ by
    a bar at the ends."""
    return bool(a) and bool(b) and all(any(_window_match(x, y) for y in b) for x in a) and all(any(_window_match(y, x) for x in a) for y in b)


def safe_id(x: str, what: str = "id") -> str:
    """An identifier used in a file path: letters, digits, '_', '-', '.', no path separators, not '..'."""
    if not isinstance(x, str) or not _ID.fullmatch(x) or ".." in x:
        raise ValueError(f"{what} {x!r} is not a valid identifier (letters, digits, '_', '-', '.')")
    return x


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
        """Read under a shared lock, so a line being appended (and its head) is never seen half written."""
        if not os.path.exists(self.path):
            head = json.load(open(self.head)) if os.path.exists(self.head) else None
            if head and head["n"] > 0:
                raise GovernanceError(f"{self.path} is missing but its head file records {head['n']} lines: the registry was removed")
            return []
        with open(self.path) as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                return self._read_locked(f)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _read_locked(self, f) -> list[dict]:
        head = json.load(open(self.head)) if os.path.exists(self.head) else None
        st = os.fstat(f.fileno()); key = (self.path, st.st_mtime_ns, st.st_size, json.dumps(head, sort_keys=True))
        if key in Registry._cache:
            return Registry._cache[key]
        raw = [x.rstrip("\n") for x in f if x.strip()]; out = []; chained = False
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
        with open(self.path, "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            lk.seek(0); raw = [json.loads(x) for x in lk if x.strip()]
            out = []
            for r in raw:
                r["prev"] = _h(out[-1]) if out else ""; out.append(json.dumps(r, sort_keys=True, default=float))
            lk.seek(0); lk.truncate(); lk.write("".join(x + "\n" for x in out)); lk.flush()
            with open(self.head + ".tmp", "w") as h:
                h.write(json.dumps({"n": len(out), "last": _h(out[-1]) if out else ""}))
            os.replace(self.head + ".tmp", self.head)
            fcntl.flock(lk, fcntl.LOCK_UN)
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

    def trials(self, family=None) -> dict:
        """Distinct configurations tried in a family (an id or a set of ids of the same family: family_ids()) and in
        the whole registry (lines with trial=true; older lines without a config count by run_id)."""
        fs = {family} if isinstance(family, str) else set(family or ())
        mine, total = set(), set()
        for r in self.lines():
            if r.get("trial"):
                c = r.get("config") or r["run_id"]
                total.add((r["family"], c))
                if fs and line_families(r) & fs:
                    mine.add(c)
        return {"this_strategy_family": len(mine) if fs else None, "registry_total": len(total)}

    def trials_union(self, families, campaign: str | None = None) -> dict:
        """Distinct configurations tried: across several family ids (a validation's family and its candidates' own),
        in the campaign (every family tried under that name: a search over many formulas), and in the registry."""
        fs, seen, camp, total = set(families), set(), set(), set()
        for r in self.lines():
            if r.get("trial"):
                c = r.get("config") or r["run_id"]
                total.add((r["family"], c))
                if line_families(r) & fs:
                    seen.add(c)
                if campaign is not None and r.get("campaign", "default") == campaign:
                    camp.add((r["family"], c))
        return {"this_strategy_family": len(seen), "campaign": len(camp) if campaign is not None else None, "registry_total": len(total)}

    def test_runs(self) -> set:
        """Run ids declared test runs (bt registry mark-test). They still count as trials; their Sharpes are never used
        for the spread of Sharpes across trials (a planted edge or a verification run is not a research result)."""
        out = set()
        for r in self.lines():
            if r.get("kind") == "mark_test":
                out |= set(r.get("run_ids") or [])
        return out

    def mark_test(self, run_ids, note: str) -> dict:
        ids = sorted(set(run_ids or []))
        if not ids or not (note or "").strip():
            raise ValueError("mark-test needs at least one run id and a --note saying why these are test runs")
        have = {r.get("run_id") for r in self.lines()}
        missing = [x for x in ids if x not in have]
        if missing:
            raise ValueError(f"not in the registry: {', '.join(missing[:5])}")
        self.append({"run_id": None, "family": None, "kind": "mark_test", "status": "event", "trial": False, "run_ids": ids, "note": note})
        return {"marked": len(ids), "note": note}

    def trial_sharpes(self, ref_windows: list[dict], campaign: str | None = None, families=None, include_tests: bool = False) -> list[float]:
        """Daily Sharpe (annualized) of each configuration tried on the same windows as ref_windows (same venues, each
        window overlapping by at least 90%), in the campaign when one is given, else in the families; test runs are
        left out. Last value per configuration."""
        tests, fs, out = (set() if include_tests else self.test_runs()), set(families or ()), {}
        for r in self.lines():
            if not r.get("trial") or r.get("sharpe_daily") is None or r.get("run_id") in tests:
                continue
            if campaign is not None and r.get("campaign", "default") != campaign:
                continue
            if campaign is None and not (line_families(r) & fs):
                continue
            if not same_windows(r.get("windows") or [], ref_windows):
                continue
            out[(r["family"], r.get("config") or r["run_id"])] = float(r["sharpe_daily"])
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
        return os.path.join(self.root, safe_id(rid, "run id"))


def import_trials(reg: "Registry", count: int, campaign: str, family: str, note: str) -> dict:
    """Record trials made outside the module (e.g. the research before it existed) so luck adjustments count them.
    Their Sharpes are unknown: they raise the trial count, not the variance estimate."""
    if not isinstance(count, int) or count < 1 or not (note or "").strip():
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
