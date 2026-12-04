"""Running walk-forward prediction jobs (bt.jobs) on the VPS and on a RunPod pod.

Backends:
  Local    the VPS: `python -m bt.jobs run` in a subprocess per job, up to `workers` at once
  SSH      any machine reachable by direct SSH: the code (src/) and the snapshot are copied there with rsync (only what
           changed), the job runs there, and the files it wrote (prediction cache entry, scores, fitted models) are
           copied back into this store
  RunPod   SSH to a pod that this backend starts through the RunPod API when work is waiting (creating it on first
           use, with the store on a network volume) and stops when the runner closes

Runner.ensure(jobs) runs the jobs that are not cached yet, in parallel across the backends: VPS slots first, then the
pod. A remote failure falls back to the VPS. Results land in the store's prediction cache, so the pilot's own
Session reads them as if it had trained the models itself; the registry, frozen specs and holdout stay on the VPS.
"""
from __future__ import annotations
import concurrent.futures as cf, json, os, re, shlex, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from bt import jobs as J
from bt.data.store import Store

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _sh(cmd: list[str], timeout: int = 3600, input_: str | None = None) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=input_)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])}... failed ({r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    return r.stdout


def _last_json(out: str) -> dict:
    for line in reversed(out.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"no result from the job: {out[-400:]}")


class Local:
    name = "vps"

    def __init__(self, store: Store, workers: int = 1, python: str | None = None, timeout: int = 7200):
        self.store, self.workers, self.python, self.timeout = store, int(workers), python or sys.executable, timeout

    def run(self, sp: dict, log) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(sp, f); path = f.name
        try:
            env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
            r = subprocess.run([self.python, "-m", "bt.jobs", "run", path, "--store", self.store.root], capture_output=True, text=True,
                               timeout=self.timeout, env=env)
            if r.returncode != 0:
                raise RuntimeError(f"job failed on the VPS: {r.stderr[-800:]}")
            return dict(_last_json(r.stdout), backend=self.name)
        finally:
            os.unlink(path)


class SSH:
    name = "ssh"

    def __init__(self, store: Store, host: str | None = None, port: int | None = None, user: str = "root", key_file: str | None = None,
                 remote_repo: str = "/workspace/algopipe", remote_store: str = "/workspace/btstore", python: str = "python3",
                 workers: int = 1, timeout: int = 7200, runner=_sh):
        self.store, self.host, self.port, self.user = store, host, port, user
        self.key = os.path.expanduser(key_file) if key_file else None
        self.repo, self.rstore, self.python, self.workers, self.timeout, self.sh = remote_repo, remote_store, python, int(workers), timeout, runner
        self.base_python = python
        self.ready = None; self.synced: set = set(); self._lock = threading.Lock()

    # ---- plumbing
    def opts(self) -> list[str]:
        o = ["-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes"]
        return o + (["-i", self.key] if self.key else [])

    def ssh(self, command: str, timeout: int = 600) -> str:
        return self.sh(["ssh", *self.opts(), "-p", str(self.port), f"{self.user}@{self.host}", command], timeout=timeout)

    def rsync(self, src: str, dst: str, extra=(), timeout: int = 3600) -> str:
        e = f"ssh {' '.join(shlex.quote(x) for x in self.opts())} -p {self.port}"
        # no --partial: rsync writes each file under a temporary name and renames it when complete, so an interrupted
        # copy never leaves a truncated file under its final name (which the store would then trust as written)
        return self.sh(["rsync", "-a", *extra, "-e", e, src, dst], timeout=timeout)

    def remote(self, path: str) -> str:
        return f"{self.user}@{self.host}:{path}"

    # ---- the remote machine: code, packages, data
    def prepare(self, sp: dict, log):
        """The remote machine: rsync, a virtual environment with exactly this machine's library versions (results
        must not depend on where a job ran), the code, and the snapshot."""
        with self._lock:
            libs = sp.get("libs") or {}
            want = " ".join(f"{k}=={v}" for k, v in sorted(libs.items()) if v) + " jsonschema"
            if self.ready != want:
                q = shlex.quote
                self.ssh(f"mkdir -p {q(self.repo)} {q(self.rstore)} && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null))")
                venv = f"{os.path.dirname(self.repo.rstrip('/'))}/algopipe-venv"
                bad = [x for x in want.split() if not re.fullmatch(r"[A-Za-z0-9_.\-]+(==[A-Za-z0-9_.+\-]+)?", x)]
                if bad:
                    raise RuntimeError(f"refusing library specs that are not plain name==version: {bad}")
                log(f"  {self.name}: preparing the Python environment ({want})")
                vp = q(f"{venv}/bin/python")
                self.ssh(f"(test -x {vp} || {q(self.base_python)} -m venv {q(venv)}) && "
                         f"{vp} -m pip install -q --upgrade pip >/dev/null && {vp} -m pip install -q {want}", timeout=1800)
                self.python = f"{venv}/bin/python"; self.ready = want
            self.rsync(os.path.join(REPO, "src") + "/", self.remote(f"{self.repo}/src/"), extra=("--delete", "--exclude", "__pycache__"))
            for rel in J.snapshot_files(self.store, sp):
                if rel in self.synced:
                    continue
                local = os.path.join(self.store.root, rel)
                log(f"  {self.name}: copying {rel} to the remote store")
                self.ssh(f"mkdir -p {shlex.quote(os.path.dirname(os.path.join(self.rstore, rel)))}")
                self.rsync(local + ("/" if os.path.isdir(local) else ""), self.remote(os.path.join(self.rstore, rel) + ("/" if os.path.isdir(local) else "")))
                self.synced.add(rel)

    def run(self, sp: dict, log) -> dict:
        self.prepare(sp, log)
        name = f"job-{abs(hash(json.dumps(sp, sort_keys=True))) % 10**12}.json"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(sp, f); local = f.name
        try:
            self.rsync(local, self.remote(f"/tmp/{name}"))
        finally:
            os.unlink(local)
        q = shlex.quote
        out = self.ssh(f"cd {q(self.repo)} && PYTHONPATH=src {q(self.python)} -m bt.jobs run {q('/tmp/' + name)} --store {q(self.rstore)}", timeout=self.timeout)
        res = _last_json(out)
        root = os.path.realpath(self.store.root)
        for rel in res.get("files") or []:                                    # what a remote reports may only land inside the store
            if not isinstance(rel, str) or os.path.isabs(rel) or ".." in rel.split("/") or \
                    not os.path.realpath(os.path.join(root, rel)).startswith(root + os.sep) or \
                    not rel.startswith(("cache" + os.sep, "models" + os.sep, "scores" + os.sep)):      # what bt.jobs.files() lists
                raise RuntimeError(f"the remote job reported a file outside the store's caches: {rel!r}")
        for rel in res["files"]:                                              # the cache entry last, so it never points at missing files
            if rel.startswith(os.path.join("cache", "predictions")):
                continue
            src = os.path.join(self.rstore, rel); dst = os.path.join(self.store.root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            isdir = rel.startswith(os.path.join("models", "fits"))
            self.rsync(self.remote(src + ("/" if isdir else "")), dst + ("/" if isdir else ""))
        for rel in res["files"]:
            if rel.startswith(os.path.join("cache", "predictions")):
                dst = os.path.join(self.store.root, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
                self.rsync(self.remote(os.path.join(self.rstore, rel)), dst + ".part")
                os.replace(dst + ".part", dst)
        return dict(res, backend=self.name)


class RunPod(SSH):
    """A CPU pod with the store on a network volume, started through the RunPod API (key in a file only its owner can
    read) when work is waiting, and stopped by close()."""
    name = "runpod"
    API = "https://api.runpod.io/v2"

    def __init__(self, store: Store, cfg: dict, **kw):
        base = "/workspace" if cfg.get("network_volume") else "/root"            # without a volume the container disk holds the store
        super().__init__(store, key_file=cfg.get("ssh_key", "~/.ssh/algopipe_runpod"), remote_store=cfg.get("remote_store", f"{base}/btstore"),
                         remote_repo=cfg.get("remote_repo", f"{base}/algopipe"), workers=cfg.get("workers", 1), **kw)
        self.cfg = cfg; self.pod_id = None; self.started_here = False
        kf = os.path.expanduser(cfg.get("api_key_file", "~/.config/algopipe/runpod.key"))
        if not os.environ.get("RUNPOD_API_KEY") and os.path.exists(kf) and os.stat(kf).st_mode & 0o077:
            raise RuntimeError(f"{kf} is readable by others: chmod 600 {kf}")
        self.api_key = os.environ.get("RUNPOD_API_KEY") or (open(kf).read().strip() if os.path.exists(kf) else None)

    def available(self) -> bool:
        return bool(self.api_key) and bool(self.key) and os.path.exists(self.key)

    def api(self, method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(self.API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        try:
            raw = urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"RunPod API {method} {path}: HTTP {e.code} {e.read().decode(errors='replace')[:300]}")
        return json.loads(raw) if raw else {}

    def ensure_pod(self, log):
        with self._lock:
            if self.host:
                return
            name = self.cfg.get("pod_name", "algopipe-worker")
            pods = self.api("GET", "/pods").get("pods", [])
            pod = next((p for p in pods if p.get("name") == name and p.get("status") != "TERMINATED"), None)
            if pod is not None and pod.get("status") != "RUNNING":
                try:
                    log(f"  runpod: starting pod {name}")
                    pod = self.api("POST", f"/pods/{pod['id']}/action", {"action": "start"}) or pod; self.started_here = True
                except RuntimeError as e:                                     # its host is busy: a new pod instead
                    log(f"  runpod: could not start pod {pod['id']} ({str(e)[:120]}); creating a new one")
                    self.api("POST", f"/pods/{pod['id']}/action", {"action": "terminate"}); pod = None
            if pod is None:
                pod = self.create(name, log); self.started_here = True
            self.pod_id = pod["id"]
            for _ in range(90):                                               # up to 15 minutes for RUNNING and a direct SSH mapping
                p = self.api("GET", f"/pods/{self.pod_id}")
                d = (p.get("ssh") or {}).get("direct")
                if p.get("status") == "RUNNING" and d:
                    self.host, self.port, self.user = d["host"], int(d["port"]), d.get("username", "root"); break
                if p.get("status") in ("ERROR", "TERMINATED"):
                    raise RuntimeError(f"pod {self.pod_id} is {p.get('status')}")
                time.sleep(10)
            else:
                raise RuntimeError(f"pod {self.pod_id} did not come up with direct SSH in 15 minutes")
            for _ in range(18):                                               # sshd answers
                try:
                    self.ssh("true", timeout=30); break
                except Exception:                                             # noqa: BLE001
                    time.sleep(10)
            else:
                self.host = None
                raise RuntimeError(f"pod {self.pod_id} is running but its sshd did not answer in 3 minutes")
            log(f"  runpod: pod {self.pod_id} ready at {self.host}:{self.port}")

    def create(self, name: str, log) -> dict:
        """A CPU pod with direct SSH, trying each (CPU flavor, vCPUs) in turn: machines with a public port are often
        short of the larger sizes."""
        err = None
        for cpu_id, vcpus in self.cfg.get("candidates", [["cpu3g", 8], ["cpu3c", 8], ["cpu3g", 4], ["cpu3c", 4]]):
            body = {"name": name, "image": self.cfg.get("image", "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"), "cloud": "SECURE",
                    "cpu": {"id": cpu_id, "vcpuCount": int(vcpus)}, "disk": int(self.cfg.get("disk", 10)), "ports": ["22/tcp"],
                    "env": {"PUBLIC_KEY": open(self.key + ".pub").read().strip()}}
            if self.cfg.get("network_volume"):
                body["mounts"] = {"network": [{"volumeId": self.cfg["network_volume"], "path": "/workspace"}]}
            if self.cfg.get("data_center"):
                body["dataCenterIds"] = [self.cfg["data_center"]]
            try:
                pod = self.api("POST", "/pods", body)
                log(f"  runpod: created pod {pod['id']} ({cpu_id}, {vcpus} vCPU, ${pod.get('cost')}/h)")
                return pod
            except RuntimeError as e:
                err = e
        raise RuntimeError(f"no RunPod CPU pod could be created: {err}")

    def run(self, sp: dict, log) -> dict:
        self.ensure_pod(log)
        return super().run(sp, log)

    def close(self, log):
        if self.pod_id and self.started_here and self.cfg.get("stop_when_done", True):
            # without a network volume nothing on the pod outlives a stop, so it is terminated (recreated next time)
            act = self.cfg.get("on_close") or ("stop" if self.cfg.get("network_volume") else "terminate")
            try:
                self.api("POST", f"/pods/{self.pod_id}/action", {"action": act}); log(f"  runpod: pod {self.pod_id} {act}d" if act == "terminate" else f"  runpod: pod {self.pod_id} stopped")
                if act == "terminate":
                    self.pod_id = None
                self.started_here = False
            except Exception as e:                                            # noqa: BLE001
                log(f"  runpod: could not stop pod {self.pod_id}: {e}")
        self.host = None; self.ready = None; self.synced.clear()


class Runner:
    def __init__(self, store: Store, datas: dict, backends: list, log=print):
        self.store, self.datas, self.backends, self.log = store, datas, backends, log
        self.history: list[dict] = []

    @classmethod
    def from_config(cls, store: Store, datas: dict, compute: dict, log=print) -> "Runner":
        bs = [Local(store, workers=compute.get("vps_workers", 1))]
        rp = compute.get("runpod")
        if rp:
            b = RunPod(store, rp)
            if b.available():
                bs.append(b)
            else:
                log("  runpod: no API key or SSH key on this machine; training jobs run on the VPS only")
        return cls(store, datas, bs, log)

    def ensure(self, jobs: list[tuple]) -> list[dict]:
        """jobs: (strategy, data key, refit). Runs those not in the cache yet, in parallel across the backends."""
        specs, seen = [], set()
        for s, key, refit in jobs:
            sp = J.spec(self.datas, s, key, refit); p = J.path(self.store, sp)
            if p not in seen and not os.path.exists(p):
                seen.add(p); specs.append(sp)
        if not specs:
            return []
        for sp in specs:
            J.vault_check(sp)                                                 # before anything is sent to a machine without the vault
        local = self.backends[0]; vps = threading.BoundedSemaphore(max(1, local.workers))
        remote = [b for b in self.backends[1:] if getattr(b, "failures", 0) < 2 for _ in range(max(1, b.workers))]
        lock = threading.Lock(); out = []

        def on_vps(sp):
            with vps:                                                         # never more VPS jobs at once than its workers
                return local.run(sp, self.log)

        def work(sp):
            t = time.time()
            if vps.acquire(blocking=False):
                try:
                    r = local.run(sp, self.log)
                finally:
                    vps.release()
            else:
                with lock:
                    b = remote.pop(0) if remote else None
                if b is None:
                    r = on_vps(sp)
                else:
                    try:
                        r = b.run(sp, self.log)
                    except Exception as e:                                    # noqa: BLE001
                        with lock:
                            b.failures = getattr(b, "failures", 0) + 1; dropped = b.failures >= 2
                            if not dropped:
                                remote.append(b)
                        self.log(f"  {b.name} failed ({str(e)[:200]}); running the job on the VPS" + ("; not using it again in this campaign" if dropped else ""))
                        if dropped and hasattr(b, "close"):
                            b.close(self.log)                                 # a dropped pod is stopped now, not at the end
                        r = on_vps(sp)
                    else:
                        with lock:
                            remote.append(b)
            r = dict(r, key=sp["key"], seconds=round(time.time() - t, 1)); self.history.append(r)
            self.log(f"  predictions for {sp['key']} on {r['backend']} in {r['seconds']} s")
            return r

        with cf.ThreadPoolExecutor(max_workers=max(1, local.workers) + len(remote)) as ex:
            for r in ex.map(work, specs):
                out.append(r)
        return out

    def close(self):
        for b in self.backends:
            if hasattr(b, "close"):
                b.close(self.log)
