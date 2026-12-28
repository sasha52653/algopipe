"""ko_protocol.json: Upbit's Korean notices translated to English, stored as raw files of their own. Usage: ko.py OUT_DIR"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
O = os.path.expanduser(sys.argv[1]); os.makedirs(f"{O}/raw", exist_ok=True); R = os.path.expanduser("~/algopipe-research/text/raw"); KEY = open(os.path.expanduser("~/.config/algopipe/openrouter.key")).read().strip(); CF = f"{O}/translations.json"; cache = json.load(open(CF)) if os.path.exists(CF) else {}
SYS = "You translate Korean exchange notices into English. Translate literally and completely. Keep every ticker, every name in brackets, every number, date and time exactly as written. Add nothing, explain nothing, leave nothing out. You get a JSON list of notices; answer with a JSON list of the same length, the translations in the same order, and nothing else."
items = {}
for f in ("upbit__trade", "tg__upbit_news"):
    for l in open(f"{R}/{f}.jsonl"): x = json.loads(l); x["_ko"] = ((x.get("title") or "") + "\n" + (x.get("text") or "")).strip(); items[(f, x["id"])] = x
todo = sorted({x["_ko"] for x in items.values() if x["_ko"] and x["_ko"] not in cache}); print("notices", len(items), "to translate", len(todo), flush=True)
def ask(b):
    for _ in range(4):
        try:
            r = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps({"model": "anthropic/claude-haiku-5.5", "temperature": 0, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": json.dumps(b, ensure_ascii=False)}]}).encode(), {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}); o = json.load(urllib.request.urlopen(r, timeout=120)); t = o["choices"][0]["message"]["content"].strip(); t = t[t.index("["):t.rindex("]") + 1]; v = json.loads(t)
            if len(v) == len(b) and all(isinstance(q, str) for q in v): return dict(zip(b, v)), o.get("usage", {})
        except Exception as e: err = repr(e)[:120]; time.sleep(3)
    return {}, {"error": err if "err" in dir() else "length"}
B = [todo[k:k + 15] for k in range(0, len(todo), 15)]; cost = [0, 0]; bad = 0
with ThreadPoolExecutor(4) as ex:
    for n, (d, u) in enumerate(ex.map(ask, B)):
        cache.update(d); bad += not d; cost[0] += u.get("prompt_tokens", 0); cost[1] += u.get("completion_tokens", 0)
        if n % 20 == 19: json.dump(cache, open(CF, "w"), ensure_ascii=False); print(n + 1, "of", len(B), "batches | failed", bad, flush=True)
json.dump(cache, open(CF, "w"), ensure_ascii=False); print("translated", len(cache), "| failed batches", bad, "| tokens in, out", cost)
for f in ("upbit__trade", "tg__upbit_news"):
    with open(f"{O}/raw/{f}.jsonl", "w") as w:
        k = 0
        for (g, _), x in items.items():
            if g == f and x["_ko"] in cache: y = {q: v for q, v in x.items() if q != "_ko"}; y["title"] = ""; y["text"] = cache[x["_ko"]]; y.setdefault("extra", {}); y["extra"] = dict(y["extra"] or {}, korean=x["_ko"][:300]); w.write(json.dumps(y, ensure_ascii=False) + "\n"); k += 1
    print(f, "written", k)
import random; random.seed(0); [print("  ", a[:110].replace("\n", " / "), "=>", cache[a][:130].replace("\n", " / ")) for a in random.sample(sorted(cache), 30)]; print("KO DONE")
