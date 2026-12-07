"""New data sources drafted by a model, admitted only with a person's approval.

  queue      the steward asks for a source no vetted connector covers (drafts/D<n>/meta.json, status queued)
  draft      the data engineer model writes a manifest (one https domain, the URLs to download, a size cap, what each
             value means and when it was known) and a parser: parse(paths) -> rows (time, instrument or asset, field,
             value, avail_time); static checks run on both (status: awaiting approval, or rejected by the checks)
  approve    a person reads the manifest and the parser and runs `python -m pilot data approve D<n>` (or reject)
  run        after approval only: a fixed downloader (not the model's code) fetches the listed URLs from the declared
             domain within the size cap; the parser runs in a separate Python process with an empty environment (no
             keys), its own working folder and memory and CPU limits; its rows are checked (types, times, avail_time not
             before time, coverage) and imported as the external table ext:<name> (status: imported, or failed)

This is not a full sandbox (no container: the VPS user cannot run docker without being added to its group): a parser
could still misbehave in ways the static checks miss, which is why a person reads it before it runs. The checks and the
runner's limits (empty environment, reads only inside its folder, no URLs, allowed imports only) are a backstop."""
from __future__ import annotations
import ast, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np, pandas as pd

MAX_MB, MAX_URLS = 3000, 20000
ALLOWED_IMPORTS = {"pandas", "numpy", "json", "csv", "gzip", "zipfile", "io", "datetime", "math", "re", "collections", "itertools", "lz4"}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr", "input",
                   "breakpoint", "memoryview", "exit", "quit"}
NAME = re.compile(r"^[a-z][a-z0-9_]{1,30}$")

ENGINEER = """You are the research council's data engineer. Write a connector for the requested data from ONE public source.
Answer with one JSON object:
{"name": "<lowercase_name>", "description": "<what the table holds, one or two sentences>",
 "domain": "<the single https host the files come from, e.g. data.example.org>",
 "urls": ["https://<domain>/...", ...] (a few) or {"pattern": "https://<domain>/...{date}...", "from": "YYYY-MM-DD", "to": "YYYY-MM-DD", "step_days": 1, "date_format": "%Y-%m-%d"}
         or {"pattern": "https://<domain>/...{page}...", "pages": [1, 40]} for paged listings - never a long list,
 "max_mb": <total download cap>,
 "kind": "snapshot" | "interval",     <- a value as of a moment (read the newest known), or a total over the hour/day ending at time (summed into bars)
 "key": "instrument" | "asset",      <- rows carry instrument ids like binance:perp:BTCUSDT / hl:perp:BTC, or asset symbols like BTC
 "venue": "binance" | "hyperliquid" | "any",
 "fields": ["<field>", ...],
 "max_age_hours": <for snapshots: how long a value stays valid>,
 "point_in_time": "<when each value became known to the market, and how avail_time is set from it>",
 "license": "<terms of use, as stated by the source>",
 "parser": "<Python source defining parse(paths) -> pandas.DataFrame with columns time (int64 ns UTC), instrument (str), field (str), value (float), avail_time (int64 ns UTC)>"}
Rules: name and fields are lowercase letters, digits and _ (at most 31 characters). Values are numbers: a category
becomes one field per category (value 1 when it applies), a date becomes its own row time or a number of days. Keep the
whole answer compact (the URL list as a pattern, a parser of tens of lines, no comments): an answer cut off is lost.
The parser reads only the downloaded files it is given (paths: a list of local file paths, in the order of the URLs);
it may import only pandas, numpy, json, csv, gzip, zipfile, io, datetime, math, re, collections, itertools, lz4; no
network, no os/sys/subprocess, no eval. avail_time is when the value could have been known (publication time; never
before time). Keep the download small: the date range the council's periods need (2021 to today at most)."""


def _dir(desk, did):
    return os.path.join(desk.root, "drafts", did)


def _meta(desk, did) -> dict:
    return json.load(open(os.path.join(_dir(desk, did), "meta.json")))


def _save(desk, did, m):
    p = os.path.join(_dir(desk, did), "meta.json"); json.dump(m, open(p + ".tmp", "w"), indent=1, default=str); os.replace(p + ".tmp", p)


def drafts(desk) -> list[dict]:
    d = os.path.join(desk.root, "drafts")
    return [json.load(open(os.path.join(d, x, "meta.json"))) for x in sorted(os.listdir(d), key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
            if os.path.exists(os.path.join(d, x, "meta.json"))] if os.path.isdir(d) else []


def queue(desk, requests: list, source: str, campaign: str) -> str:
    did = f"D{len(drafts(desk)) + 1}"; os.makedirs(_dir(desk, did), exist_ok=True)
    reqs = [r for r in desk.requests() if r["id"] in requests]
    _save(desk, did, {"id": did, "status": "queued", "campaign": campaign, "requests": requests, "source": source,
                      "asks": [r["what"] for r in reqs], "created": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
    return did


# ------------------------------------------------------------------------------------------------- checks
def urls_of(m: dict) -> list[str]:
    u = m.get("urls")
    if isinstance(u, list):
        return [str(x) for x in u]
    if isinstance(u, dict) and "pages" in u:                                     # paged listings: {page} from pages[0] to pages[1]
        a, b = int(u["pages"][0]), int(u["pages"][1])
        return [str(u["pattern"]).replace("{page}", str(k)) for k in range(a, min(b, a + MAX_URLS) + 1)]
    if isinstance(u, dict):
        d0, d1 = pd.Timestamp(u["from"]), pd.Timestamp(u["to"]); step = int(u.get("step_days", 1)); fmt = u.get("date_format", "%Y-%m-%d")
        out, d = [], d0
        while d <= d1 and len(out) <= MAX_URLS:
            out.append(str(u["pattern"]).replace("{date}", d.strftime(fmt))); d += pd.Timedelta(days=step)
        return out
    return []


def check_parser(src: str) -> list[str]:
    """Static checks on the parser's source: allowed imports only, no dunder access, no dangerous builtins, a parse()."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"the parser does not compile: {e}"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"import {a.name}" for a in n.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED_IMPORTS or n.level:
                bad.append(f"from {n.module} import")
        elif isinstance(n, ast.Name) and n.id in FORBIDDEN_NAMES:
            bad.append(f"uses {n.id}")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            bad.append(f"uses .{n.attr}")
        elif isinstance(n, ast.Name) and n.id.startswith("__"):
            bad.append(f"uses {n.id}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and re.match(r"^\s*(/|~|\.\.)", n.value):
            bad.append(f"a path outside its files: {n.value[:40]!r}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and "://" in n.value:
            bad.append(f"a URL in the parser (it reads only downloaded files): {n.value[:40]!r}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "parse" for n in tree.body):
        bad.append("no top-level parse(paths) function")
    return sorted(set(bad))


def check_manifest(m: dict) -> list[str]:
    bad = []
    if not NAME.match(str(m.get("name") or "")):
        bad.append("name must be lowercase letters, digits and _ (2-31 characters)")
    dom = str(m.get("domain") or "").lower()
    if not re.match(r"^[a-z0-9.-]+\.[a-z]{2,}$", dom):
        bad.append("domain must be a host name")
    us = urls_of(m)
    if not us:
        bad.append("no URLs")
    if len(us) > MAX_URLS:
        bad.append(f"more than {MAX_URLS} URLs")
    off = [u for u in us if urllib.parse.urlparse(u).scheme != "https" or urllib.parse.urlparse(u).hostname != dom]
    if off:
        bad.append(f"{len(off)} URLs are not https on {dom} (e.g. {off[0][:100]})")
    try:
        if not 0 < float(m.get("max_mb")) <= MAX_MB:
            bad.append(f"max_mb must be between 0 and {MAX_MB}")
    except (TypeError, ValueError):
        bad.append("max_mb must be a number")
    if m.get("kind") not in ("snapshot", "interval"):
        bad.append("kind must be snapshot or interval")
    if m.get("key") not in ("instrument", "asset"):
        bad.append("key must be instrument or asset")
    if m.get("venue") not in ("binance", "hyperliquid", "any"):
        bad.append("venue must be binance, hyperliquid or any")
    fl = m.get("fields")
    if not isinstance(fl, list) or not fl or not all(NAME.match(str(f)) for f in fl):
        bad.append("fields: a list of lowercase names")
    return bad + check_parser(str(m.get("parser") or ""))


def draft(desk, did: str, chat, attempts: int = 2) -> dict:
    """Ask the data engineer (chat(system, user) -> text) for the connector, with the static checks' errors sent back
    for one more attempt when the first fails; awaiting approval, or rejected by checks."""
    from .proposers import _json
    m = _meta(desk, did)
    base = (f"REQUESTED DATA\n" + "\n".join(f"- {a}" for a in m["asks"]) + f"\n\nTHE STEWARD'S SUGGESTED SOURCE\n{m['source']}\n\n"
            "Existing instrument ids look like binance:perp:BTCUSDT and hl:perp:BTC; the council's periods run from 2021 to today.")
    user, m["attempts"] = base, 0
    for k in range(attempts):
        text = chat(ENGINEER, user); m["attempts"] = k + 1; spec = {}
        try:
            spec = _json(text)
            m["errors"] = check_manifest(spec)
        except Exception as e:                                                  # noqa: BLE001
            m["errors"] = [f"the answer is not a complete JSON object ({e}); it may have been cut off: keep it shorter"]
        if spec:
            m["spec"] = {k2: v for k2, v in spec.items() if k2 != "parser"}
            open(os.path.join(_dir(desk, did), "parser.py"), "w").write(str(spec.get("parser") or ""))
            m["n_urls"] = len(urls_of(spec))
        if not m["errors"]:
            break
        user = (base + "\n\nYOUR PREVIOUS ANSWER FAILED THESE CHECKS - fix each and answer again with the whole JSON object:\n"
                + "\n".join(f"- {e}" for e in m["errors"]) + f"\n\nYOUR PREVIOUS ANSWER (start):\n{(text or '')[:6000]}")
    m["status"] = "awaiting approval" if not m["errors"] else "rejected by checks"
    m["drafted"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    _save(desk, did, m)
    return m


def source_key(text: str) -> str:
    """The host a draft's source names (e.g. binance.com), to stop re-drafting a source that keeps failing."""
    hs = re.findall(r"(?:[a-z0-9-]+\.)+(?:com|org|io|net|fi|xyz|co|finance|gov|info)\b", (text or "").lower())
    return re.sub(r"^www\.", "", hs[0]) if hs else (text or "").lower()[:40]


def failed_twice(desk, source: str) -> list[str]:
    """Drafts (made with error feedback) for the same source that failed: two of them block a third."""
    key = source_key(source)
    bad = [m["id"] for m in drafts(desk) if m.get("attempts") and m["status"] in ("rejected by checks", "failed")
           and source_key(m.get("source", "") + " " + (m.get("spec") or {}).get("domain", "")) == key]
    return bad if len(bad) >= 2 else []


def drafts_text(desk) -> str:
    ds = drafts(desk)[-10:]
    return "\n".join(f"- {m['id']} [{m['status']}] {(m.get('spec') or {}).get('name', '')}: {m['source'][:90]}"
                     + (f" | errors: {'; '.join(m.get('errors', []))[:160]}" if m.get("errors") else "") for m in ds) or "(none)"


def show(desk, did: str) -> str:
    m = _meta(desk, did); p = os.path.join(_dir(desk, did), "parser.py")
    return (json.dumps(m, indent=1, default=str) + "\n\n--- parser.py ---\n" + (open(p).read() if os.path.exists(p) else "(none)"))


def decide(desk, did: str, approve: bool, who: str = "") -> dict:
    m = _meta(desk, did)
    if m["status"] != "awaiting approval":
        raise ValueError(f"{did} is {m['status']}, not awaiting approval")
    m["status"] = "approved" if approve else "rejected"; m["decided"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime()); m["decided_by"] = who
    _save(desk, did, m)
    for rid in m["requests"]:
        desk.update_request(rid, status="drafting" if approve else "declined", resolution=f"draft {did} {m['status']}")
    return m


# ------------------------------------------------------------------------------------------------- run (approved only)
def download(m: dict, raw: str, log=print) -> list[str]:
    """The fixed downloader: the manifest's URLs, https on its domain only, within max_mb; missing files are skipped."""
    os.makedirs(raw, exist_ok=True); cap = float(m["max_mb"]) * 1e6; got, paths = 0, []
    dom = m["domain"].lower()
    for k, u in enumerate(urls_of(m)):
        pu = urllib.parse.urlparse(u)
        if pu.scheme != "https" or pu.hostname != dom:
            raise ValueError(f"URL off the approved domain: {u}")
        f = os.path.join(raw, f"{k:06d}")
        if not os.path.exists(f):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "algopipe-data"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if urllib.parse.urlparse(r.geturl()).hostname != dom:
                        raise ValueError(f"redirected off the domain: {r.geturl()}")
                    data = r.read(int(cap - got) + 1)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise
            if got + len(data) > cap:
                raise ValueError(f"download exceeds max_mb ({m['max_mb']})")
            open(f, "wb").write(data)
        got += os.path.getsize(f); paths.append(f)
    log(f"downloaded {len(paths)} files, {got / 1e6:.1f} MB")
    return paths


RUNNER = """
import builtins, json, os, resource, sys
_open, _root = builtins.open, os.path.realpath(".")
def _guarded(f, *a, **k):
    if isinstance(f, (str, bytes, os.PathLike)) and not os.path.realpath(f).startswith(_root + os.sep):
        raise PermissionError(f"the parser may read only its own files, not {f}")
    return _open(f, *a, **k)
builtins.open = _guarded
resource.setrlimit(resource.RLIMIT_AS, (6 * 2**30, 6 * 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
ns = {}
exec(compile(open("parser.py").read(), "parser.py", "exec"), ns)
df = ns["parse"](json.load(open("paths.json")))
df.to_parquet("out.parquet")
"""


def parse_isolated(ddir: str, paths: list[str], timeout: int = 3900) -> pd.DataFrame:
    """The parser in its own Python process: empty environment (no keys, no proxy), its draft folder as working folder,
    memory and CPU limits."""
    json.dump(paths, open(os.path.join(ddir, "paths.json"), "w"))
    open(os.path.join(ddir, "runner.py"), "w").write(RUNNER)
    r = subprocess.run([sys.executable, "-I", "runner.py"], cwd=ddir, env={"PATH": "/usr/bin:/bin", "HOME": ddir}, capture_output=True,
                       text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"the parser failed: {r.stderr[-800:]}")
    return pd.read_parquet(os.path.join(ddir, "out.parquet"))


def check_rows(df: pd.DataFrame, m: dict, now_ns: int) -> tuple[pd.DataFrame, list[str]]:
    bad = []
    need = ["time", "instrument", "field", "value", "avail_time"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return df, [f"missing columns {miss}"]
    df = df[need].copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce"); df["avail_time"] = pd.to_numeric(df["avail_time"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce"); df = df.dropna(subset=["time", "avail_time"])
    df["time"] = df["time"].astype("int64"); df["avail_time"] = df["avail_time"].astype("int64")
    df["instrument"] = df["instrument"].astype(str); df["field"] = df["field"].astype(str)
    lo, hi = 1420070400 * 10**9, now_ns + 86400 * 10**9
    if not len(df):
        bad.append("no rows")
    if ((df["time"] < lo) | (df["time"] > hi)).any():
        bad.append("times outside 2015..today (wrong unit?)")
    if (df["avail_time"] < df["time"]).any():
        bad.append(f"{int((df['avail_time'] < df['time']).sum())} rows known before their time (avail_time < time)")
    if (df["avail_time"] > hi).any():
        bad.append("avail_time in the future")
    unk = sorted(set(df["field"]) - set(m["spec"]["fields"]))
    if unk:
        bad.append(f"fields not in the manifest: {unk[:5]}")
    if df["value"].notna().mean() < 0.5 if len(df) else True:
        bad.append("most values are missing")
    if m["spec"]["key"] == "instrument" and len(df) and not df["instrument"].str.match(r"^(binance|hl):[a-z0-9]+:").all():
        bad.append("instrument ids must look like binance:perp:BTCUSDT or hl:perp:BTC")
    return df, bad


def run_approved(desk, did: str, store, log=print) -> dict:
    """Download, parse in isolation, check and import an approved draft as ext:<name>."""
    m = _meta(desk, did)
    if m["status"] != "approved":
        raise ValueError(f"{did} is {m['status']}: only an approved draft runs")
    ddir = _dir(desk, did); spec = dict(m["spec"], parser=open(os.path.join(ddir, "parser.py")).read())
    errs = check_manifest(spec)                                                  # the files may have been edited since approval
    if errs:
        m.update(status="failed", errors=errs); _save(desk, did, m); return m
    try:
        paths = download(spec, os.path.join(ddir, "raw"), log)
        df = parse_isolated(ddir, paths)
        df, bad = check_rows(df, m, time.time_ns())
    except Exception as e:                                                      # noqa: BLE001
        df, bad = None, [f"{type(e).__name__}: {str(e)[-500:]}"]
    if bad:
        m.update(status="failed", errors=bad); _save(desk, did, m); return m
    name = spec["name"]
    os.makedirs(os.path.join(store.root, "meta"), exist_ok=True)
    meta = {k: spec[k] for k in ("description", "kind", "key", "venue", "fields", "point_in_time", "license") if k in spec}
    meta["max_age_hours"] = float(spec.get("max_age_hours") or 48); meta["draft"] = did
    json.dump(meta, open(os.path.join(store.root, "meta", f"ext_{name}.json"), "w"), indent=1)
    r = store.write(f"ext_{name}", "ext", None, df)
    m.update(status="imported", table=f"ext:{name}", rows=len(df), coverage=[str(pd.Timestamp(df["time"].min(), unit="ns")), str(pd.Timestamp(df["time"].max(), unit="ns"))],
             instruments=int(df["instrument"].nunique()), write=r, imported=time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
    _save(desk, did, m)
    for rid in m["requests"]:
        desk.update_request(rid, status="available", resolution=f"external table ext:{name}: ext(name='{name}', field=...) with fields {', '.join(spec['fields'])}")
    return m
