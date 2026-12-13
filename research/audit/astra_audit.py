"""Send the audit handoff (docs/AUDIT_HANDOFF.md) with the source files it refers to to an outside model through
OpenRouter and save the answer. No secrets are sent: only the document and repository source.
Usage: astra_audit.py OUT_DIR [model=openai/gpt-6.3-astra] [max_tokens=40000] [dry]"""
import json, os, sys, time, urllib.request

FILES = ["src/pilot/mech.py", "src/pilot/mech_council.py", "src/pilot/observe.py", "src/pilot/loop.py", "src/pilot/tune.py", "src/pilot/enumerate.py",
         "src/bt/strategy/expr.py", "src/bt/strategy/portfolio.py", "src/bt/features/core.py", "src/bt/features/library.py", "src/bt/labels.py", "src/bt/train.py", "src/bt/models.py",
         "src/bt/validation/__init__.py", "src/bt/validation/splits.py", "src/bt/validation/stats.py", "src/bt/engine/vector.py", "src/bt/engine/event.py", "src/bt/metrics.py",
         "src/bt/data/panel.py", "src/bt/data/universe.py", "specs/exec/hl_measured.json", "specs/strategies/ref_modelC_top5_council.json",
         "research/library/build.py", "research/modelc/features.py", "research/modelc/overlays.py", "research/hl_paper/paper.py"]


def main(out, *rest):
    kv = dict(x.split("=", 1) for x in rest if "=" in x); model = kv.get("model", "openai/gpt-6.3-astra"); os.makedirs(out, exist_ok=True)
    doc = open("docs/AUDIT_HANDOFF.md").read(); parts = [doc, "\n\n# APPENDIX: SOURCE FILES\n"]
    for f in FILES:
        if os.path.exists(f):
            parts.append(f"\n\n===== FILE: {f} =====\n" + open(f).read())
    prompt = "".join(parts); open(os.path.join(out, "prompt.md"), "w").write(prompt)
    print(len(prompt), "characters, about", len(prompt) // 4, "tokens;", sum(os.path.exists(f) for f in FILES), "files", flush=True)
    if "dry" in rest:
        return
    key = open(os.path.expanduser("~/.config/algopipe/openrouter.key")).read().strip()
    body = {"model": model, "max_tokens": int(kv.get("max_tokens", 40000)), "reasoning": {"effort": "high"},
            "messages": [{"role": "system", "content": "You are an independent auditor of a quantitative research pipeline: an experienced, sceptical practitioner. "
                                                       "Read the document and every source file before answering. Be specific: cite file and function for each finding."},
                         {"role": "user", "content": prompt}]}
    t0 = time.time()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "X-Title": "algopipe audit"})
    j = json.load(urllib.request.urlopen(req, timeout=3000))
    json.dump({k: v for k, v in j.items() if k != "choices"} | {"seconds": round(time.time() - t0)}, open(os.path.join(out, "usage.json"), "w"), indent=1)
    if j.get("error") or not j.get("choices"):
        print("ERROR", json.dumps(j)[:600], flush=True); return
    ch = j["choices"][0]; text = ch["message"].get("content") or ""
    open(os.path.join(out, "audit.md"), "w").write(f"# Audit by {j.get('model', model)}\n\n" + text + "\n")
    print("DONE", len(text), "characters; finish:", ch.get("finish_reason"), "| usage", json.dumps(j.get("usage"))[:300], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
