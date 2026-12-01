"""An analyst model reads what a View shows and writes notes for the proposers: what the evidence supports, what is
exhausted, what is untested. The notes are stored with the View's windows as their scope, so a later reader sees them
only if it may see those windows."""
from __future__ import annotations
import json
from pilot.llm import Client
from pilot.proposers import _json
from .view import View

SYSTEM = """You are a quantitative research analyst. You review a knowledge base of systematic strategies on crypto
perpetual futures (4-hour bars) that earlier researchers tried on a development period, with their development results.
Your notes go to the researchers who will propose the next strategies; they are judged later on periods and an exchange
nobody sees, so what matters is what is likely to persist, not what fitted the development period best.

Say what the evidence supports and how strongly (several independent ideas agreeing is stronger than one strategy;
one coin or one year making the result is weak), which directions are exhausted, and which are untested or
under-explored and why they might work. Refer to ideas by their number. Do not invent results.

Answer with one JSON object:
{"findings": [{"claim": "...", "evidence": "...", "confidence": "low|medium|high"}],
 "dead_ends": ["..."], "directions": ["..."]}"""


def render(ans: dict) -> str:
    L = [f"- {f.get('claim')} ({f.get('confidence', '?')} confidence: {f.get('evidence', '')})" for f in ans.get("findings") or []]
    if ans.get("dead_ends"):
        L.append("- exhausted: " + "; ".join(map(str, ans["dead_ends"])))
    if ans.get("directions"):
        L.append("- untested directions: " + "; ".join(map(str, ans["directions"])))
    return "\n".join(L)


def analyze(view: View, model: dict, campaign: str | None = None, chars: int = 30000) -> dict:
    text = view.digest(chars=chars, top=30, worst=15, insights=3)
    c = Client(model).chat(SYSTEM, text)
    ans = _json(c["text"])
    notes = render(ans)
    iid = view.kb.add_insight(model["id"], campaign, view.scope(), notes, {"digest_chars": len(text), "cost": c.get("cost")})
    return {"insight": iid, "notes": notes, "cost": c.get("cost"), "tokens_in": c.get("prompt_tokens"), "tokens_out": c.get("completion_tokens")}
