"""Explain a screen's passing inputs (protocol_month.json: "after"). One council member (Claude Opus 5.5) writes, for each
distinct passing input at its strongest horizon, the mechanism, the likeliest non-economic explanation, and a verdict.
It sees the input's numbers, nothing else; no further test is run here (the backtest is the user's next step).
Usage: SCREEN_PROTOCOL=... explain.py pilots/council_tf_11.json SCREEN_DIR [MAX_INPUTS]  -> SCREEN_DIR/explain.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import screen as S
import propose as PR
from pilot import catalog as C, llm
from pilot.loop import load_config

BRIEF = """You explain statistical regularities found in crypto data, and you say honestly when an explanation is weak.

THE DATA. Hyperliquid perpetuals, 4-hour bars, the 100 most traded coins at each bar. Each input below is a formula over this data (the language and fields are listed at the end). It was screened over ONE MONTH, {main}: at each bar, its rank correlation across coins (IC) with the coin's next return over the horizon shown (4 hours, 1 day or 3 days), where the return is measured after the coin's BTC and alt-index betas, net of funding, divided by its volatility and demeaned within 5 volatility buckets. The inputs shown cleared a bar that accounts for all {tests} tests run on this month (|t| >= {bar}), and their IC had the same sign in both halves of the month. One month holds about 30 independent days, so luck, one market episode or one cluster of coins can produce a pass.

For each input you get: its IC (mean, t) over the month, in each half, and in the month before (context, not used to select); its PARTIAL IC t (after removing what an existing ranking model on price, volume and taker flow already predicts: near 0 means the model already has it); and the break-even cost per side of a quintile book on it (trading costs about 6.5 bps a side).

FOR EACH INPUT write:
- "mechanism": who is forced or biased into the trade, who takes the other side, and why the effect lasts for this horizon (two or three sentences);
- "other_explanation": the likeliest NON-economic explanation (a known effect such as bid-ask bounce or short-term reversal, a single episode in this month, a few coins, a data or construction artifact), in one or two sentences;
- "verdict": one of "economic" (a plausible, specific mechanism that should persist), "known_effect" (a documented effect, e.g. short-term reversal or the low-volatility anomaly), "episode" (likely one event or regime of this month), "noise_or_artifact";
- "tradable": "yes" if a book on it should pay its costs (break-even well above 13 bps a side), "inside_model_only" if it can only help a combined model, "no".
Inputs that measure the same thing can share an explanation, but give every input its own entry.

ANSWER with one JSON object {{"inputs": [{{"name": "<as given>", "mechanism": "...", "other_explanation": "...", "verdict": "...", "tradable": "..."}}]}}.

THE INPUTS (name | horizon | formula | IC mean, t | half 1, half 2 | month before | partial IC t | break-even bps a side):
{inputs}

EXTERNAL TABLES (ext(name='<table>', field='<field>')):
{ext_tables}

{reference}"""


def main(cfg_path, sdir, max_inputs="40"):
    cfg = load_config(cfg_path); sdir = os.path.expanduser(sdir); j = json.load(open(os.path.join(sdir, "judge.json")))
    best = {}
    for r in j["passes"]:
        if r["name"] not in best or abs(r["ic"]["t"]) > abs(best[r["name"]]["ic"]["t"]):
            best[r["name"]] = r
    rows = sorted(best.values(), key=lambda r: -abs(r["ic"]["t"]))[:int(max_inputs)]
    hz = {1: "4h", 6: "1d", 18: "3d"}; f = lambda v: "n/a" if v is None else f"{v:+.4f}"
    lines = "\n".join(f"{r['name']} | {hz[r['h']]} | {r['expr']} | {f(r['ic']['main'])}, t {r['ic']['t']:+.2f} | {f(r['ic']['half1'])}, {f(r['ic']['half2'])} | "
                      f"{f(r['ic']['before'])} | {r['pic']['t']} | {(r.get('book') or {}).get('breakeven_bps')}" for r in rows)
    ref = C.reference(None); ref = ref[ref.find("Formula language"):ref.find("\n\nPortfolio (")]
    W = S.PROT["windows"]["main"]
    system = BRIEF.format(main=f"{W[0][:10]} to {W[1][:10]}", tests=j["tests"], bar=j["bar"], inputs=lines,
                          ext_tables=PR.ext_text(os.path.expanduser(cfg["store"])), reference=ref)
    open(os.path.join(sdir, "explain_prompt.txt"), "w").write(system)
    cl = llm.Client(dict(PR.MEMBERS[2], key_file=cfg["model"]["key_file"]))
    r = cl.chat(system, "Explain every input.")
    open(os.path.join(sdir, "explain_answer.txt"), "w").write(r["text"])
    got = {a["name"]: a for a in PR.parse_answer(r["text"]) if isinstance(a, dict) and a.get("name")}
    out = [{"name": x["name"], "h": x["h"], "expr": x["expr"], "ic": x["ic"], "pic_t": x["pic"]["t"], "book": x.get("book"), **{k: (got.get(x["name"]) or {}).get(k) for k in
            ("mechanism", "other_explanation", "verdict", "tradable")}} for x in rows]
    json.dump({"cost": round(r["cost"], 2), "inputs": out}, open(os.path.join(sdir, "explain.json"), "w"), indent=1)
    print(f"EXPLAINED {len(out)} inputs, ${r['cost']:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
