"""Governance: frozen specs and the holdout vault. Enforced, not advisory.

Frozen specs (<runs>/specs.jsonl): a strategy, its execution spec, data specs and validation scheme are registered
together the first time they are validated, with the registry line count at that moment. A pass rule can only hold on
windows where the strategy's family had no recorded results before that registration (development windows, used by the
search, are free). Otherwise the result is 'unfrozen' (exit code 3).

Vault (<runs>/vault.json): reserved windows (venue, from, to). Any run or validation touching one is refused (exit 3)
unless an unused release is recorded for it; a release is consumed by the first run that uses it. A data spec touches
the window on its own venue and on every venue it joins (extra).
"""
from __future__ import annotations
import fcntl, json, os, time
import hashlib
from ..util import hash_obj, to_ns
from ..registry import GovernanceError, Registry, gov_root, line_families

VENUES = ("hyperliquid", "binance")


def _overlap(a0, a1, b0, b1) -> bool:
    """Windows as [first measured bar, end), the end not included; None = open end. A window that ends where another
    begins does not touch it."""
    a1 = a1 if a1 is not None else 2**62; b1 = b1 if b1 is not None else 2**62
    return a0 < b1 and b0 < a1


def _file_hash(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


class _Locked:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path + ".lock", "a"); fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close()


def _hits(w: dict, r: dict) -> bool:
    """A window touches a reservation: same venue, overlapping time, and a timeframe the reservation holds out (a window
    without a bar, or a reservation without bars, always counts)."""
    if r["t1"] is not None and r["t1"] <= r["t0"]:
        return False                                          # retired (ended where it started)
    return w["venue"] == r["venue"] and _overlap(w["t0"], w["t1"], r["t0"], r["t1"]) and (
        not r.get("bars") or w.get("bar") is None or w["bar"] in r["bars"])


class Vault:
    """Every change of vault.json is recorded in the registry with the file's hash; a vault file that does not match
    its last recorded hash (edited by hand, or deleted) is refused."""
    def __init__(self, runs: str):
        self.runs = runs; self.path = os.path.join(gov_root(runs), "vault.json")

    def _load(self) -> dict:
        last = next((r for r in reversed(Registry(self.runs).lines()) if r.get("kind") == "vault"), None)
        if last is not None:
            if not os.path.exists(self.path):
                raise GovernanceError(f"{self.path} is missing but the registry records a holdout vault: it was removed")
            if _file_hash(self.path) != last["vault_hash"]:
                raise GovernanceError(f"{self.path} does not match the registry's record of it: the vault file was edited")
        return json.load(open(self.path)) if os.path.exists(self.path) else {"reserved": [], "releases": []}

    def _save(self, v: dict) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(v, sort_keys=True, indent=1))
        os.replace(tmp, self.path)
        Registry(self.runs).append({"run_id": None, "family": None, "kind": "vault", "status": "event", "trial": False, "vault_hash": _file_hash(self.path)})

    def touches(self, windows: list[dict]) -> list[dict]:
        """Reserved windows that any of the given windows overlaps (nothing is consumed)."""
        with _Locked(self.path):                              # a writer replaces the file before recording its hash
            v = self._load()
        return [r for r in v["reserved"] if any(_hits(w, r) for w in windows)]

    def reserve(self, venue: str, frm: str, to: str | None, note: str = "", bars: list | None = None) -> dict:
        """A reserved holdout window on one venue; bars: the timeframes it holds out (a run on another timeframe reads
        that period freely, e.g. as its validation), or every timeframe when not given."""
        if venue not in VENUES:
            raise ValueError(f"vault reserve needs --venue, one of {', '.join(VENUES)} (got {venue!r})")
        if not frm:
            raise ValueError("vault reserve needs --from")
        t0, t1 = to_ns(frm), (to_ns(to) if to else None)
        if t1 is not None and t1 <= t0:
            raise ValueError(f"vault window ends ({to}) before it starts ({frm})")
        with _Locked(self.path):
            v = self._load()
            row = {"venue": venue, "from": frm, "to": to, "t0": t0, "t1": t1, "note": note,
                   "reserved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if bars:
                row["bars"] = sorted(bars)
            row["id"] = hash_obj({k: row[k] for k in ("venue", "t0", "t1", "bars") if k in row})[:12]
            if any(r["id"] == row["id"] for r in v["reserved"]):
                raise ValueError(f"vault window {row['id']} is already reserved")
            v["reserved"].append(row); self._save(v)
            return row

    def end(self, vault_id: str, at: str, note: str) -> dict:
        """Ends an open-ended reservation at `at` (recorded with why; the reservation and its releases stay in the
        record): the data after `at` is no longer held out by it, e.g. when a new scheme judges that period differently."""
        if not note.strip():
            raise ValueError("ending a reservation needs a note saying why")
        with _Locked(self.path):
            v = self._load()
            r = next((r for r in v["reserved"] if r["id"] == vault_id), None)
            if r is None:
                raise ValueError(f"no reserved vault window {vault_id!r}")
            if r["t1"] is not None:
                raise ValueError(f"vault window {vault_id} already ends at {r['to']}")
            t = to_ns(at)
            if t < r["t0"]:
                raise ValueError(f"vault window {vault_id} starts at {r['from']}: end it there (retired) or later")
            r["t1"], r["to"] = t, at
            r["ended"] = {"at": at, "note": note, "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self._save(v)
            return r

    def release(self, vault_id: str, note: str) -> dict:
        if not note.strip():
            raise ValueError("a release needs a note saying why the holdout is being opened")
        with _Locked(self.path):
            v = self._load()
            if not any(r["id"] == vault_id for r in v["reserved"]):
                raise ValueError(f"no reserved vault window {vault_id!r}")
            rel = {"vault_id": vault_id, "note": note, "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "used_by": None}
            rel["id"] = hash_obj(rel)[:12]
            v["releases"].append(rel); self._save(v)
            return rel

    def list(self) -> dict:
        with _Locked(self.path):
            return self._load()

    def check(self, windows: list[dict], consume_for: str | None) -> list[str]:
        """windows: [{venue, t0, t1}]. Raises GovernanceError when one touches a reserved window without an unused
        release; otherwise consumes the releases it needs (recording consume_for) and returns their ids.
        consume_for=None only checks (a run checks before it starts and consumes once it has a result)."""
        with _Locked(self.path):
            v = self._load(); used = []
            for r in v["reserved"]:
                hit = any(_hits(w, r) for w in windows)
                if not hit:
                    continue
                rel = next((x for x in v["releases"] if x["vault_id"] == r["id"] and x["used_by"] is None), None)
                if rel is None:
                    raise GovernanceError(f"window touches the holdout vault {r['id']} ({r['venue']} {r['from']} .. {r['to']}) and no release is recorded "
                                          f"(bt vault release {r['id']} --note ...)")
                used.append(rel["id"])
                if consume_for is not None:
                    rel["used_by"] = consume_for
            if used and consume_for is not None:
                self._save(v)
            return used


class FrozenSpecs:
    """Each registration is also a registry line; a registration the registry records but specs.jsonl no longer
    holds means the file was edited or removed."""
    def __init__(self, runs: str):
        self.runs = runs; self.path = os.path.join(gov_root(runs), "specs.jsonl")

    def lines(self) -> list[dict]:
        with _Locked(self.path):
            return self._lines()

    def _lines(self) -> list[dict]:
        """Each registration's registry line carries the hash of the row as written (spec_hash), so a row whose
        registry_line or hashes were edited is refused, as is a row that was removed."""
        out = [json.loads(x) for x in open(self.path) if x.strip()] if os.path.exists(self.path) else []
        have = {r["spec_id"] for r in out}
        reg = Registry(self.runs).lines(); void = {r["spec_id"] for r in reg if r.get("kind") == "spec_void"}
        gone = [r["spec_id"] for r in reg if r.get("kind") == "spec" and r["spec_id"] not in have and r["spec_id"] not in void]
        if gone:
            raise GovernanceError(f"{self.path} no longer holds {len(gone)} frozen spec(s) the registry records: the file was edited or removed")
        rec = {r["spec_id"]: r.get("spec_hash") for r in reg if r.get("kind") == "spec"}
        out = [r for r in out if r["spec_id"] in rec]         # a row the registry never recorded (written by hand, or a crash
                                                            # before the registry line) is not a registration: ignored
        bad = [r["spec_id"] for r in out if rec.get(r["spec_id"]) and rec[r["spec_id"]] != hash_obj(r)[:16]]
        if bad:
            raise GovernanceError(f"{self.path}: frozen spec(s) {', '.join(bad)} differ from what the registry recorded: the file was edited")
        return out

    def register(self, spec_id: str, family: str, hashes: dict) -> dict:
        """Register once; later calls return the first registration unchanged. The registry line count is taken
        inside the lock, so no run recorded before the registration can be left out of the prior-results check."""
        with _Locked(self.path):
            for r in self._lines():
                if r["spec_id"] == spec_id:
                    return r
            row = {"spec_id": spec_id, "family": family, "hashes": hashes, "registry_line": len(Registry(self.runs).lines()),
                   "registered": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(self.path, "a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            Registry(self.runs).append({"run_id": None, "family": family, "kind": "spec", "status": "event", "trial": False, "spec_id": spec_id,
                                        "spec_hash": hash_obj(row)[:16]})
            return row


def prior_results(registry_lines: list[dict], families, before_line: int, windows: list[dict]) -> list[dict]:
    """Windows (of those given) where the family (an id or a set of ids: family_ids() of the strategy and of each
    candidate) had recorded results before line `before_line`. A line counts for every family it lists."""
    fs = {families} if isinstance(families, str) else set(families)
    hits = []
    for w in windows:
        for i, r in enumerate(registry_lines[:before_line]):
            if not (line_families(r) & fs) or r.get("status") not in ("ok", None) or r.get("kind") == "prior_trial":
                continue
            if any(x.get("venue") == w["venue"] and _overlap(w["t0"], w["t1"], x["t0"], x["t1"]) for x in r.get("windows", [])):
                hits.append({"window": w.get("name"), "registry_line": i, "run_id": r.get("run_id")}); break
    return hits
