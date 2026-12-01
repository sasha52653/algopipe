"""Chat client for OpenRouter (any model it serves). The key comes from OPENROUTER_API_KEY or a key file readable only
by its owner; it is never logged. Every call returns its text, token counts, cost in USD and seconds."""
from __future__ import annotations
import json, os, stat, time, urllib.error, urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"


def load_key(key_file: str | None) -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    if not key_file:
        raise RuntimeError("no OpenRouter key: set OPENROUTER_API_KEY or model.key_file")
    p = os.path.expanduser(key_file)
    if not os.path.exists(p):
        raise RuntimeError(f"no OpenRouter key at {p}: put the key there (chmod 600) or set OPENROUTER_API_KEY")
    if os.stat(p).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise RuntimeError(f"{p} is readable by others: chmod 600 {p}")
    return open(p).read().strip()


class Client:
    def __init__(self, model: dict):
        self.m = model; self.key = load_key(model.get("key_file"))

    def chat(self, system: str, user: str, json_mode: bool = True) -> dict:
        body = {"model": self.m["id"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": int(self.m.get("max_tokens", 16000)), "usage": {"include": True}}
        if self.m.get("temperature") is not None:                            # some providers drop reasoning when a temperature is set
            body["temperature"] = float(self.m["temperature"])
        if self.m.get("reasoning"):                                          # OpenRouter's reasoning block, e.g. {"enabled": true, "effort": "medium"}
            body["reasoning"] = self.m["reasoning"]
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        err = None
        for k in range(4):
            t = time.time()
            try:
                req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                                                                                     "X-Title": "algopipe pilot"})
                r = json.loads(urllib.request.urlopen(req, timeout=int(self.m.get("timeout", 600))).read())
                if "error" in r:
                    raise RuntimeError(json.dumps(r["error"])[:300])
                ch = r["choices"][0]; u = r.get("usage") or {}
                return {"text": ch["message"].get("content") or "", "reasoning": ch["message"].get("reasoning"), "finish": ch.get("finish_reason"), "model": r.get("model"),
                        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cost": float(u.get("cost") or 0.0), "seconds": round(time.time() - t, 1)}
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
                if e.code in (400, 401, 402, 403):
                    break                                                    # a bad request or key does not get better by retrying
            except Exception as e:                                           # noqa: BLE001
                err = str(e)[:300]
            time.sleep(5 + 10 * k)
        raise RuntimeError(f"model call failed: {err}")
