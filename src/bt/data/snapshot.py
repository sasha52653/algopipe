"""Snapshots: a manifest of store files with checksums. A run names its snapshot; that is what makes it reproducible."""
from __future__ import annotations
import json, os
import pyarrow.parquet as pq
from ..util import canonical_json, sha256_bytes, sha256_file
from .store import Store


def create(store: Store, snapshot_id: str | None = None, note: str = "") -> dict:
    files = {}
    for rel in store.files():
        p = os.path.join(store.root, rel)
        files[rel] = {"sha256": sha256_file(p), "rows": pq.ParquetFile(p).metadata.num_rows}
    content_hash = sha256_bytes(canonical_json(files).encode())
    sid = snapshot_id or content_hash[:12]
    man = {"schema": "snapshot/1", "id": sid, "content_hash": content_hash, "note": note, "n_files": len(files),
           "n_rows": sum(f["rows"] for f in files.values()), "files": files}
    d = os.path.join(store.root, "snapshots"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{sid}.json")
    if os.path.exists(path) and json.load(open(path))["content_hash"] != content_hash:
        raise ValueError(f"snapshot id {sid!r} already exists with different content")
    with open(path, "w") as f:
        f.write(json.dumps(man, sort_keys=True, indent=1))
    return man


def load(store: Store, snapshot_id: str) -> dict:
    path = os.path.join(store.root, "snapshots", f"{snapshot_id}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"snapshot {snapshot_id!r} not found in {store.root}")
    return json.load(open(path))


def select(man: dict, source: str, table: str, bar: str | None, months: set[str] | None = None) -> list[str]:
    """Files of a snapshot for one source/table/bar, optionally limited to months. Sorted."""
    pre = f"raw/{source}/{table}/{bar or '-'}/"
    return sorted(r for r in man["files"] if r.startswith(pre) and (months is None or r.split("/")[4][:7] in months))


def verify(store: Store, man: dict, rels: list[str]) -> None:
    """Raise if any listed file is missing or differs from the manifest."""
    for r in rels:
        p = os.path.join(store.root, r)
        if not os.path.exists(p):
            raise FileNotFoundError(f"snapshot {man['id']}: missing file {r}")
        if sha256_file(p) != man["files"][r]["sha256"]:
            raise ValueError(f"snapshot {man['id']}: file changed since snapshot: {r}")
