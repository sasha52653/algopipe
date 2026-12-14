"""Do the council's formulas say what its stories say? An audit of a random sample of claims that did not pass.

40 claims drawn at random (seed 15) from the refuted and abandoned claims of the three trees, in proportion to their
size. For each, an outside reader (a strong model that did not write it) gets the formula language's reference, the
claim's mechanism, and the main prediction's text, formula, grid and holding periods or exit, and answers:
  faithful   yes | partly | no : does the formula test what the text says?
  issues     what differs (wrong sign, wrong threshold units or range, a condition that is always or never true, the
             wrong input, a lookback in the wrong unit, a hold that does not fit the story, ...)
  tuning     would a reasonable author expect the effect at parameter values the grid does not cover?
The recorded coverage and trades of the measurement are shown to the reader where the tree has them. The verdicts are a
second opinion, not ground truth: the disputed ones are then read by hand.
Usage: a15_translation.py OUT.json [n=40] [model=anthropic/claude-opus-5.5]"""
import json, os, random, sys, time, urllib.request
from pilot import catalog as CT, mech as M

TREES = ("joint", "bn", "trade")
ASK = """You are checking a quantitative researcher's work. Below is the reference of a formula language, then one CLAIM: its economic mechanism and its MAIN PREDICTION (the text, and the formula that was actually measured). Decide whether the formula tests what the text says. Be concrete and sceptical; do not judge whether the idea is good, only whether the formula expresses it.

Notes on the tests: "cross" ranks all coins by the formula each bar, long the top fifth and short the bottom fifth, held `hold` bars. "timing" takes the SIGN of the formula as a position in each coin (0/0 or NaN = no position), held `hold` bars. "trade" enters on the sign at the next bar's open and exits by the "exit" rules. "expect": "low" means the opposite positions are predicted to earn. Lookbacks are in BARS of the stated timeframe. $NAME values come from the grid.

Answer with one JSON object and nothing else:
{"faithful": "yes|partly|no", "issues": ["<each concrete difference between text and formula, or empty>"], "severity": "none|minor|changes_the_test", "tuning": "<one sentence: are the grid's parameter values where the story says the effect should be, or does it miss the plausible range?>", "fix": "<the corrected formula if you would change it, else empty>"}"""


def main(out, *rest):
    kv = dict(x.split("=", 1) for x in rest); n = int(kv.get("n", 40)); model = kv.get("model", "anthropic/claude-opus-5.5")
    pool = []
    for tr in TREES:
        c = json.load(open(os.path.expanduser(f"~/algopipe-runs/tree/{tr}/claims.json")))["claims"]
        pool += [(tr, x) for x in c.values() if x["status"] in ("refuted", "abandoned")]
    random.Random(15).shuffle(pool); pick = pool[:n]
    ref = CT.reference(None) + "\n\nINPUTS (features):\n" + CT.features()
    key = open(os.path.expanduser("~/.config/algopipe/openrouter.key")).read().strip()
    res = json.load(open(out)) if os.path.exists(out) else {"model": model, "pool": len(pool), "claims": [], "cost": 0.0}
    done = {(r["tree"], r["id"]) for r in res["claims"]}
    for tr, x in pick:
        if (tr, x["id"]) in done:
            continue
        m = next(p for p in x["predictions"].values() if p["kind"] == "main"); r = m.get("result") or {}
        mech = x.get("mechanism"); mech = json.dumps(mech) if not isinstance(mech, str) else mech
        body = (f"THE FORMULA LANGUAGE\n{ref}\n\nTHE CLAIM: {x['name']}\nMECHANISM: {mech[:2500]}\n\nMAIN PREDICTION ({m['test']} test on {m['bar']} bars, expect {m['expect']})\n"
                f"TEXT: {m.get('text', '')}\nFORMULA: {m['expr']}\nGRID: {json.dumps(m.get('grid') or {})}\n" + (f"EXIT: {json.dumps(m['exit'])}\n" if m.get("exit") else f"HOLD (bars): {m['hold']}\n")
                + (f"COINS: {m['coins']}\n" if m.get("coins") else "") + f"MEASURED: median t {r.get('med_t')}, median net {r.get('med_net')} {r.get('unit', '')}, trades {r.get('n')}\n")
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "X-Title": "algopipe translation audit"},
                                     data=json.dumps({"model": model, "max_tokens": 4000, "reasoning": {"effort": "medium"}, "usage": {"include": True},
                                                      "messages": [{"role": "system", "content": ASK}, {"role": "user", "content": body}]}).encode())
        try:
            j = json.load(urllib.request.urlopen(req, timeout=600)); txt = j["choices"][0]["message"].get("content") or ""
            a = json.loads(txt[txt.index("{"):txt.rindex("}") + 1]); cost = float((j.get("usage") or {}).get("cost") or 0)
        except Exception as e:                                                # noqa: BLE001
            a = {"error": f"{type(e).__name__}: {str(e)[:200]}"}; cost = 0.0
        res["cost"] = round(res["cost"] + cost, 4)
        res["claims"].append({"tree": tr, "id": x["id"], "name": x["name"], "status": x["status"], "test": m["test"], "bar": m["bar"], "expect": m["expect"], "text": m.get("text", ""), "expr": m["expr"],
                              "grid": m.get("grid") or {}, "hold": m.get("hold"), "exit": m.get("exit"), "med_t": r.get("med_t"), "n": r.get("n"), "rank_range": bool(M.rank_range_error(m["expr"], m.get("grid") or {})), **a})
        json.dump(res, open(out, "w"), indent=1)
        print(tr, x["id"], a.get("faithful"), a.get("severity"), "|", "; ".join(a.get("issues") or [])[:200] or a.get("error", ""), flush=True); time.sleep(0.5)
    ok = [r for r in res["claims"] if r.get("faithful")]
    res["summary"] = {"audited": len(ok), "faithful": {k: sum(r["faithful"] == k for r in ok) for k in ("yes", "partly", "no")},
                      "severity": {k: sum(r.get("severity") == k for r in ok) for k in ("none", "minor", "changes_the_test")}, "rank_range_in_sample": sum(r["rank_range"] for r in ok)}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res["summary"]), "cost", res["cost"], flush=True); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
