"""Snapshots: a manifest of store files with checksums, plus a frozen copy of each file.

The store replaces a file whenever new rows arrive (write to a temporary file, then rename), so a snapshot keeps a hard
link to every file as it was: <store>/snapshots/<id>/<relative path>. A hard link costs no space and keeps the old
content after the store moves on. Where hard links are impossible (another file system) the file is copied.
A run names its snapshot; that is what makes it reproducible."""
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
    for rel in files:
        _freeze(store, sid, rel)
    meta = {}
    for name in ("symbols.csv",):                                     # reference tables travel with the snapshot
        src = os.path.join(store.root, "meta", name)
        if os.path.exists(src):
            import shutil
            dst = os.path.join(store.root, "snapshots", sid, "meta", name); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst) and sha256_file(dst) != sha256_file(src):
                raise ValueError(f"snapshot {sid!r}: meta/{name} differs from the frozen copy")
            shutil.copy2(src, dst); meta[name] = sha256_file(dst)
    man["meta"] = meta
    with open(path, "w") as f:
        f.write(json.dumps(man, sort_keys=True, indent=1))
    return man


def _freeze(store: Store, sid: str, rel: str) -> None:
    import shutil
    dst = os.path.join(store.root, "snapshots", sid, rel)
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(os.path.join(store.root, rel), dst)
    except OSError:
        shutil.copy2(os.path.join(store.root, rel), dst)


def meta_path(store: Store, man: dict, name: str) -> str | None:
    """Frozen copy of a reference table (e.g. symbols.csv) recorded in the snapshot, or None."""
    if name not in man.get("meta", {}):
        return None
    p = os.path.join(store.root, "snapshots", man["id"], "meta", name)
    if sha256_file(p) != man["meta"][name]:
        raise ValueError(f"snapshot {man['id']}: meta/{name} changed since snapshot")
    return p


def frozen(store: Store, man: dict, rel: str) -> str:
    """Path of the file as the snapshot saw it: the frozen copy, or the live file for snapshots made before freezing."""
    p = os.path.join(store.root, "snapshots", man["id"], rel)
    return p if os.path.exists(p) else os.path.join(store.root, rel)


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
        p = frozen(store, man, r)
        if not os.path.exists(p):
            raise FileNotFoundError(f"snapshot {man['id']}: missing file {r}")
        if sha256_file(p) != man["files"][r]["sha256"]:
            raise ValueError(f"snapshot {man['id']}: file changed since snapshot: {r}")
