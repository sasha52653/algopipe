"""Governance: frozen specs and the holdout vault. Enforced, not advisory.

Frozen specs (<runs>/specs.jsonl): a strategy, its execution spec, data specs and validation scheme are registered
together the first time they are validated, with the registry line count at that moment. A pass rule can only hold on
windows where the strategy's family had no recorded results before that registration (development windows, used by the
search, are free). Otherwise the result is 'unfrozen' (exit code 3).

Vault (<runs>/vault.json): reserved windows (venue, from, to). Any run or validation touching one is refused (exit 3)
unless an unused release is recorded for it; a release is consumed by the first run that uses it.
"""
from __future__ import annotations
import fcntl, json, os, time
import hashlib
from ..util import hash_obj, to_ns
from ..registry import GovernanceError, Registry, gov_root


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
        v = self._load()
        return [r for r in v["reserved"] if any(w["venue"] == r["venue"] and _overlap(w["t0"], w["t1"], r["t0"], r["t1"]) for w in windows)]

    def reserve(self, venue: str, frm: str, to: str | None, note: str = "") -> dict:
        with _Locked(self.path):
            v = self._load()
            row = {"venue": venue, "from": frm, "to": to, "t0": to_ns(frm), "t1": to_ns(to) if to else None, "note": note,
                   "reserved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            row["id"] = hash_obj({k: row[k] for k in ("venue", "t0", "t1")})[:12]
            if any(r["id"] == row["id"] for r in v["reserved"]):
                raise ValueError(f"vault window {row['id']} is already reserved")
            v["reserved"].append(row); self._save(v)
            return row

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
        return self._load()

    def check(self, windows: list[dict], consume_for: str) -> list[str]:
        """windows: [{venue, t0, t1}]. Raises GovernanceError when one touches a reserved window without an unused
        release; otherwise consumes the releases it needs (recording consume_for) and returns their ids."""
        with _Locked(self.path):
            v = self._load(); used = []
            for r in v["reserved"]:
                hit = any(w["venue"] == r["venue"] and _overlap(w["t0"], w["t1"], r["t0"], r["t1"]) for w in windows)
                if not hit:
                    continue
                rel = next((x for x in v["releases"] if x["vault_id"] == r["id"] and x["used_by"] is None), None)
                if rel is None:
                    raise GovernanceError(f"window touches the holdout vault {r['id']} ({r['venue']} {r['from']} .. {r['to']}) and no release is recorded "
                                          f"(bt vault release {r['id']} --note ...)")
                rel["used_by"] = consume_for; used.append(rel["id"])
            if used:
                self._save(v)
            return used


class FrozenSpecs:
    """Each registration is also a registry line; a registration the registry records but specs.jsonl no longer
    holds means the file was edited or removed."""
    def __init__(self, runs: str):
        self.runs = runs; self.path = os.path.join(gov_root(runs), "specs.jsonl")

    def lines(self) -> list[dict]:
        out = [json.loads(x) for x in open(self.path)] if os.path.exists(self.path) else []
        have = {r["spec_id"] for r in out}
        reg = Registry(self.runs).lines(); void = {r["spec_id"] for r in reg if r.get("kind") == "spec_void"}
        gone = [r["spec_id"] for r in reg if r.get("kind") == "spec" and r["spec_id"] not in have and r["spec_id"] not in void]
        if gone:
            raise GovernanceError(f"{self.path} no longer holds {len(gone)} frozen spec(s) the registry records: the file was edited or removed")
        return out

    def register(self, spec_id: str, family: str, hashes: dict, registry_line: int) -> dict:
        """Register once; later calls return the first registration unchanged."""
        with _Locked(self.path):
            for r in self.lines():
                if r["spec_id"] == spec_id:
                    return r
            row = {"spec_id": spec_id, "family": family, "hashes": hashes, "registry_line": registry_line,
                   "registered": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(self.path, "a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            Registry(self.runs).append({"run_id": None, "family": family, "kind": "spec", "status": "event", "trial": False, "spec_id": spec_id})
            return row


def prior_results(registry_lines: list[dict], family: str, before_line: int, windows: list[dict]) -> list[dict]:
    """Windows (of those given) where the family had recorded results before line `before_line`."""
    hits = []
    for w in windows:
        for i, r in enumerate(registry_lines[:before_line]):
            if r.get("family") != family or r.get("status") not in ("ok", None) or r.get("kind") == "prior_trial":
                continue
            if any(x.get("venue") == w["venue"] and _overlap(w["t0"], w["t1"], x["t0"], x["t1"]) for x in r.get("windows", [])):
                hits.append({"window": w.get("name"), "registry_line": i, "run_id": r.get("run_id")}); break
    return hits
