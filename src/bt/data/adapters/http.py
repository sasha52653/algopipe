from __future__ import annotations
import json, time, urllib.error, urllib.request

UA = {"User-Agent": "Mozilla/5.0 (bt data adapter)"}
STATS = {"requests": 0, "retries": 0, "rate_limited": 0}


def get_bytes(url: str, tries: int = 5, timeout: int = 60, none_on: tuple = (404,)) -> bytes | None:
    """GET; None on the HTTP codes in none_on (404: no such file); raises after `tries` other failures."""
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in none_on:
                return None
            err = e
        except Exception as e:                                   # noqa: BLE001  (network errors vary)
            err = e
        time.sleep(1 + 2 * k)
    raise RuntimeError(f"GET {url} failed: {err}")


def post_json(url: str, body: dict, tries: int = 5, timeout: int = 30):
    err = None
    for k in range(tries):
        try:
            STATS["requests"] += 1
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:                                   # noqa: BLE001
            err = e; STATS["retries"] += 1
            limited = isinstance(e, urllib.error.HTTPError) and e.code == 429
            STATS["rate_limited"] += int(limited)
            time.sleep(15 + 15 * k if limited else 1 + 2 * k)       # a rate limit needs a real pause, not a quick retry
    raise RuntimeError(f"POST {url} failed: {err}")
