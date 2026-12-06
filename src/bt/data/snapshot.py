"""Snapshots: a manifest of store files with checksums, plus a frozen copy of each file.

The store replaces a file whenever new rows arrive (write to a temporary file, then rename), so a snapshot keeps a hard
link to every file as it was: <store>/snapshots/<id>/<relative path>. A hard link costs no space and keeps the old
content after the store moves on. Where hard links are impossible (another file system) the file is copied.
A run names its snapshot; that is what makes it reproducible."""
from __future__ import annotations
import re
import json, os
import pyarrow.parquet as pq
from ..util import canonical_json, sha256_bytes, sha256_file
from .store import Store


COLLECTOR_LOCKS = (".sync.lock", ".funding.lock")
META_FILES = ("symbols.csv", "relistings.csv", "repairs.jsonl")     # symbol map; relisted symbols; the log of data repairs


def create(store: Store, snapshot_id: str | None = None, note: str = "", lock_wait: float = 3600.0) -> dict:
    """Freeze every store file (hard link) and hash the frozen copies, so a file the collector replaces meanwhile
    cannot leave a manifest that disagrees with its frozen copy. While it runs it holds the collector's locks (when
    they exist), so a snapshot never captures half of a sync. The content hash covers the reference tables too."""
    import fcntl, shutil, time as _t
    from ..registry import safe_id
    if snapshot_id is not None:
        safe_id(snapshot_id, "snapshot id")
    held = []
    try:
        for name in COLLECTOR_LOCKS:
            lp = os.path.join(store.root, name)
            if not os.path.exists(lp):
                continue
            f = open(lp, "a"); t0 = _t.time()
            while True:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if _t.time() - t0 > lock_wait:
                        f.close(); raise TimeoutError(f"the collector holds {name} for more than {lock_wait:.0f} s; try again later")
                    _t.sleep(2)
            held.append(f)
        d = os.path.join(store.root, "snapshots"); os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f".tmp-{os.getpid()}"); shutil.rmtree(tmp, ignore_errors=True)
        files = {}
        for rel in store.files():
            dst = os.path.join(tmp, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(os.path.join(store.root, rel), dst)
            except OSError:
                shutil.copy2(os.path.join(store.root, rel), dst)
            files[rel] = {"sha256": sha256_file(dst), "rows": pq.ParquetFile(dst).metadata.num_rows}
        meta = {}
        ext = sorted(f for f in os.listdir(os.path.join(store.root, "meta")) if f.startswith("ext_") and f.endswith(".json")) \
            if os.path.isdir(os.path.join(store.root, "meta")) else []
        for name in list(META_FILES) + ext:                           # reference tables (and approved external tables' descriptions)
            src = os.path.join(store.root, "meta", name)
            if os.path.exists(src):
                dst = os.path.join(tmp, "meta", name); os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst); meta[name] = sha256_file(dst)
        content_hash = sha256_bytes(canonical_json({"files": files, "meta": meta} if meta else files).encode())
        sid = snapshot_id or content_hash[:12]
        path = os.path.join(d, f"{sid}.json")
        if os.path.exists(path):
            old = json.load(open(path))
            shutil.rmtree(tmp, ignore_errors=True)
            if old["content_hash"] != content_hash:
                raise ValueError(f"snapshot id {sid!r} already exists with different content")
            return old
        final = os.path.join(d, sid)
        if os.path.exists(final):                                     # frozen files without a manifest: an interrupted earlier attempt
            shutil.rmtree(final)
        os.replace(tmp, final)
        man = {"schema": "snapshot/1", "id": sid, "content_hash": content_hash, "note": note, "n_files": len(files),
               "n_rows": sum(f["rows"] for f in files.values()), "files": files, "meta": meta}
        with open(path + ".tmp", "w") as f:
            f.write(json.dumps(man, sort_keys=True, indent=1))
        os.replace(path + ".tmp", path)
        return man
    finally:
        for f in held:
            fcntl.flock(f, fcntl.LOCK_UN); f.close()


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
    from ..registry import safe_id
    path = os.path.join(store.root, "snapshots", f"{safe_id(snapshot_id, 'snapshot id')}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"snapshot {snapshot_id!r} not found in {store.root}")
    return json.load(open(path))


def select(man: dict, source: str, table: str, bar: str | None, months: set[str] | None = None, days: tuple | None = None) -> list[str]:
    """Files of a snapshot for one source/table/bar, optionally limited to months, and daily files (YYYY-MM-DD) to the
    days (first, last) as 'YYYY-MM-DD' strings. Sorted."""
    pre = f"raw/{source}/{table}/{bar or '-'}/"

    def ok(r):
        n = r.split("/")[4]
        if months is not None and n[:7] not in months:
            return False
        return days is None or not _DAILY.match(n) or days[0] <= n[:10] <= days[1]
    return sorted(r for r in man["files"] if r.startswith(pre) and ok(r))


_DAILY = re.compile(r"^\d{4}-\d{2}-\d{2}")
_VERIFIED: dict = {}


def verify(store: Store, man: dict, rels: list[str]) -> None:
    """Raise if any listed file is missing or differs from the manifest. A file already checked in this process is
    not hashed again while its inode, size and modification time are unchanged."""
    for r in rels:
        p = frozen(store, man, r)
        if not os.path.exists(p):
            raise FileNotFoundError(f"snapshot {man['id']}: missing file {r}")
        st = os.stat(p); key = (p, st.st_ino, st.st_size, st.st_mtime_ns, man["files"][r]["sha256"])
        if key in _VERIFIED:
            continue
        if sha256_file(p) != man["files"][r]["sha256"]:
            raise ValueError(f"snapshot {man['id']}: file changed since snapshot: {r}")
        _VERIFIED[key] = True
