"""What a pilot run tells us: one summary per run folder (arm), and a side-by-side comparison of arms (the model
against the random baseline) as JSON and Markdown."""
from __future__ import annotations
import json, os, re
from collections import Counter
import numpy as np, pandas as pd
from bt.features import FEATURES


def _jl(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


from kb.describe import features_of                                         # one definition for reports and the knowledge base


def _seconds(rows) -> float:
    """Wall-clock time: a council round's rows each carry the whole round's time, so a round counts once."""
    per, alone = {}, 0.0
    for r in rows:
        if r.get("round") is not None:
            per[r["round"]] = max(per.get(r["round"], 0.0), r.get("seconds") or 0.0)
        else:
            alone += r.get("seconds") or 0.0
    return alone + sum(per.values())


def _q(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 3)


def ideas(daily: pd.DataFrame, threshold: float) -> list[list[int]]:
    """Proposals grouped into ideas, in order: each starts a new idea unless its development daily returns correlate at
    least `threshold` with the first proposal of an existing idea (no chaining through intermediate proposals)."""
    groups: list[list[int]] = []
    for k in daily.columns:
        x = daily[k]
        for g in groups:
            with np.errstate(invalid="ignore", divide="ignore"):
                c = x.corr(daily[str(g[0])], min_periods=30)
            if np.isfinite(c) and c >= threshold:
                g.append(int(k)); break
        else:
            groups.append([int(k)])
    return groups


def arm_daily(out: str, first: int | None = None) -> pd.DataFrame:
    """Development daily returns of an arm's valid proposals (columns = proposal numbers as strings), from
    dev_daily.parquet, or rebuilt from the recorded development runs for runs made before that file existed."""
    p = os.path.join(out, "dev_daily.parquet")
    if os.path.exists(p):
        d = pd.read_parquet(p)
    else:
        from bt.validation import daily
        cfg = json.load(open(os.path.join(out, "config.json"))) if os.path.exists(os.path.join(out, "config.json")) else {}
        cols = {}
        for r in _jl(os.path.join(out, "proposals.jsonl")):
            f = os.path.join(cfg.get("runs", ""), str(r.get("dev_run")), "ledger", "bars.parquet")
            if r.get("status") == "ok" and os.path.exists(f):
                cols[str(r["n"])] = daily(pd.read_parquet(f))
        d = pd.DataFrame(cols)
    return d[[c for c in d.columns if first is None or int(c) <= first]] if len(d.columns) else d


def summarize(out: str, first: int | None = None) -> dict:
    """first: only the first N proposals (to compare arms of different lengths)."""
    rows = _jl(os.path.join(out, "proposals.jsonl")); calls = _jl(os.path.join(out, "calls.jsonl"))
    audit = {a["n"]: a for a in _jl(os.path.join(out, "audit.jsonl"))}
    if first:
        rows = rows[:first]; calls = [c for c in calls if c.get("n") is None or c["n"] <= first]; audit = {k: v for k, v in audit.items() if k <= first}
    cfg = json.load(open(os.path.join(out, "config.json"))) if os.path.exists(os.path.join(out, "config.json")) else {}
    for r in rows:                                                            # the holdout judgement (campaigns before Dec 2026 called it confirmation)
        if r.get("holdout") and not r.get("confirm"):
            r["confirm"] = r["holdout"]
    n = len(rows); ok = [r for r in rows if r["status"] == "ok"]
    s = {"out": out, "name": cfg.get("name"), "campaign": cfg.get("campaign"), "proposer": rows[0]["proposer"] if rows else None,
         "model": (cfg.get("model") or {}).get("id") if rows and rows[0]["proposer"] == "llm" else None, "proposals": n}
    if not n:
        return s
    errs = [e for r in rows for e in (r.get("errors") or ([r["error"]] if r.get("error") else []))]
    s["validity"] = {"valid_first_try": sum(1 for r in ok if not r.get("repaired")), "valid_after_repair": sum(1 for r in ok if r.get("repaired")),
                     "invalid": n - len(ok), "rate": _q(len(ok) / n),
                     "duplicate_answers": sum("identical to strategy" in str(e) for e in errs), "errors_by_kind": dict(Counter(str(e).split(":")[0][:60] for e in errs).most_common(8))}
    cost = sum(c.get("cost") or 0 for c in calls)
    s["cost"] = {"usd": _q(cost), "per_proposal": _q(cost / n), "per_valid": _q(cost / len(ok)) if ok else None,
                 "calls": len(calls), "tokens_in": sum(c.get("prompt_tokens") or 0 for c in calls), "tokens_out": sum(c.get("completion_tokens") or 0 for c in calls),
                 "minutes": _q(_seconds(rows) / 60)}
    if not ok:
        return s
    dv = pd.DataFrame([r["dev"] for r in ok]); gate = [r for r in ok if r.get("gate")]
    s["dev"] = {"valid": len(ok), "net_positive": _q((dv["net"] > 0).mean()), "sharpe_median": _q(dv["sharpe"].median()), "sharpe_p90": _q(dv["sharpe"].quantile(0.9)),
                "sharpe_max": _q(dv["sharpe"].max()), "gate_passed": len(gate), "gate_rate": _q(len(gate) / len(ok)),
                "cost_median": _q(dv["cost"].median()), "turnover_median": _q(dv["turn_day"].median())}
    two = [r for r in ok if r.get("dev_second")]
    if two:                                                                   # dev.split: the first part shown, the second only as passed or not
        f1 = [r for r in two if r.get("gate_first")]
        sh = pd.DataFrame([{"a": r["dev"]["sharpe"], "b": r["dev_second"]["sharpe"]} for r in two])
        s["dev"]["second_part"] = {"strategies": len(two), "passed_first": len(f1), "passed_second_of_those": sum(bool(r.get("gate_second")) for r in f1),
                                   "passed_second_all": _q(np.mean([bool(r.get("gate_second")) for r in two])),
                                   "sharpe_median_first": _q(sh["a"].median()), "sharpe_median_second": _q(sh["b"].median()),
                                   "rank_corr_first_second": _q(sh["a"].corr(sh["b"], method="spearman")) if len(sh) >= 5 else None}
    val = [r for r in ok if r.get("validation")]
    if val:                                                                   # validation (the proposers saw only passed / not passed)
        vp = [r for r in val if r["validation"] == "passed"]
        vs = pd.DataFrame([{"dev": r["dev"]["sharpe"], **{w: m.get("sharpe") for w, m in (r.get("validation_metrics") or {}).items()}} for r in val])
        s["validation"] = {"validated": len(val), "passed": len(vp), "judged_on_holdout": sum(bool(r.get("holdout")) for r in val),
                           "successes": [r["n"] for r in val if r.get("success")],
                           "sharpe_mean": {c: _q(vs[c].mean()) for c in vs.columns if c != "dev"},
                           "rank_corr_dev_validation": {c: (_q(vs["dev"].corr(vs[c], method="spearman")) if vs[c].notna().sum() >= 5 else None)
                                                        for c in vs.columns if c != "dev"}}   # each window needs 5 strategies of its own
    bars = sorted({(r.get("strategy") or {}).get("bar") for r in ok} - {None})
    if len(bars) > 1:                                                         # a campaign over several timeframes
        s["by_timeframe"] = {b: {"proposals": len(x), "passed_gate": sum(bool(r.get("gate")) for r in x), "validated": sum(bool(r.get("validation")) for r in x),
                                 "passed_validation": sum(r.get("validation") == "passed" for r in x), "successes": [r["n"] for r in x if r.get("success")],
                                 "dev_sharpe_median": _q(pd.Series([r["dev"]["sharpe"] for r in x]).median())}
                             for b in bars for x in [[r for r in ok if r["strategy"].get("bar") == b]]}
    conf = [r for r in ok if r.get("confirm")]
    s["confirmation"] = {"sent": len(conf), "verdicts": dict(Counter(r["confirm"]["verdict"] for r in conf))}
    parts = []
    for r in conf:
        c = r["confirm"]; ws = c.get("windows") or {}
        if not ws:
            continue
        rob = {k: float(np.min([x["net"] for x in v])) if v and all(x.get("net") is not None for x in v) else None
               for k, v in (c.get("robustness") or {}).items()}                    # each venue must stay positive (a missing one fails), as the pass rule asks
        parts.append({"n": r["n"], "name": r["strategy"].get("name"), "verdict": c["verdict"], "dev_sharpe": r["dev"]["sharpe"], "dev_net": r["dev"]["net"],
                      **{f"{w}_net": m.get("net") for w, m in ws.items() if w != "dev"}, **{f"{w}_sharpe": m.get("sharpe") for w, m in ws.items() if w != "dev"},
                      "confirm_ok": all((m.get("net") or -1) > 0 and (m.get("sharpe") or 0) >= 1 for w, m in ws.items() if w != "dev"),
                      "top_instrument_share": max([(m.get("top_instrument_share") or 0) for w, m in ws.items() if w != "dev"] or [0]),
                      "top_month_share": max([(m.get("top_month_share") or 0) for w, m in ws.items() if w != "dev"] or [0]),
                      "robust_ok": all(v is not None and v > 0 for v in rob.values()) if rob else None,
                      "dsr": (c.get("dsr") or {}).get("dsr"), "trials": (c.get("dsr") or {}).get("trials")})
    s["confirmation"]["strategies"] = parts
    s["confirmation"]["confirm_ok"] = sum(bool(p["confirm_ok"]) for p in parts)
    s["confirmation"]["confirm_and_robust_ok"] = sum(bool(p["confirm_ok"] and p["robust_ok"]) for p in parts)
    s["confirmation"]["passed"] = sum(p["verdict"] == "pass" for p in parts)
    # development -> confirmation, on every valid strategy with confirmation results (the gated ones and the audit)
    pairs = []
    for r in ok:
        ws = (r.get("confirm") or {}).get("windows") or (audit.get(r["n"]) or {}).get("windows") or {}
        for w, m in ws.items():
            if w != "dev" and m.get("sharpe") is not None:
                pairs.append({"n": r["n"], "window": w, "dev": r["dev"]["sharpe"], "confirm": m["sharpe"], "confirm_net": m.get("net"), "gate": bool(r.get("gate")),
                              "second": (r.get("dev_second") or {}).get("sharpe"), "critic": (r.get("critique") or {}).get("score")})
    if pairs:
        p = pd.DataFrame(pairs); d = {}
        for w, g in p.groupby("window"):
            d[w] = {"strategies": len(g), "dev_sharpe_mean": _q(g["dev"].mean()), "confirm_sharpe_mean": _q(g["confirm"].mean()),
                    "confirm_net_positive": _q((g["confirm_net"] > 0).mean()),
                    "rank_corr_dev_confirm": _q(g["dev"].corr(g["confirm"], method="spearman")) if len(g) >= 5 else None,
                    "gated_confirm_sharpe_mean": _q(g.loc[g["gate"], "confirm"].mean()) if g["gate"].any() else None,
                    "not_gated_confirm_sharpe_mean": _q(g.loc[~g["gate"], "confirm"].mean()) if (~g["gate"]).any() else None}
            for k in ("second", "critic"):                                    # does the second part, or the critic's score, rank the hidden results?
                h = g.dropna(subset=[k])
                d[w][f"rank_corr_{k}_confirm"] = _q(h[k].astype(float).corr(h["confirm"], method="spearman")) if len(h) >= 5 else None
        s["decay"] = d
    # diversity
    feats = Counter(f for r in ok for f in features_of(r["strategy"]))
    dd = arm_daily(out, first)
    groups = ideas(dd, float(cfg.get("same_idea_corr", 0.7))) if len(dd.columns) else None
    s["diversity"] = {"families": len({r["family"] for r in ok}), "families_per_valid": _q(len({r["family"] for r in ok}) / len(ok)),
                      "features_used": dict(feats.most_common()), "distinct_features": len(feats),
                      "portfolios": dict(Counter(r["strategy"]["portfolio"]["type"] for r in ok)),
                      "hold_bars": dict(sorted(Counter(int(r["strategy"]["portfolio"].get("hold_bars", 1)) for r in ok).items())),
                      "with_risk_rules": sum(bool(r["strategy"].get("risk")) for r in ok),
                      "ideas": len(groups) if groups is not None else None, "ideas_per_valid": _q(len(groups) / len(ok)) if groups else None,
                      "largest_ideas": sorted(groups, key=len, reverse=True)[:5] if groups else None}
    # council runs: each member, and what the research lead did with eligible strategies
    if any(r.get("member") for r in rows):
        bm = {}
        for m in sorted({r["member"] for r in rows if r.get("member")}):
            rs = [r for r in rows if r.get("member") == m]; om = [r for r in rs if r["status"] == "ok"]
            bm[m] = {"model": next((r.get("model") for r in rs if r.get("model")), None), "proposals": len(rs), "valid": _q(len(om) / len(rs)),
                     "repaired": sum(bool(r.get("repaired")) for r in rs),
                     "dev_sharpe_median": _q(np.median([r["dev"]["sharpe"] for r in om])) if om else None,
                     "new_at_proposal": _q(np.mean([not r.get("nearest") or r["nearest"][1] < float(cfg.get("same_idea_corr", 0.7)) for r in om])) if om else None,
                     "gate": sum(bool(r.get("gate")) for r in om), "sent": sum(bool(r.get("confirm")) for r in om), "held": sum(bool(r.get("held")) for r in om),
                     "critic_score_median": _q(np.median(sc)) if (sc := [r["critique"]["score"] for r in om if (r.get("critique") or {}).get("score") is not None]) else None}
        s["by_member"] = bm
        s["cost"]["by_purpose"] = {k: _q(v) for k, v in pd.DataFrame(calls).groupby("purpose")["cost"].sum().items()} if calls and "purpose" in pd.DataFrame(calls) else None
    # learning curve: quarters of the run, in order
    q = np.array_split(np.arange(n), min(4, n))
    s["learning"] = [{"proposals": f"{int(ix[0]) + 1}-{int(ix[-1]) + 1}",
                      "valid": _q(np.mean([rows[i]["status"] == "ok" for i in ix])),
                      "dev_sharpe_median": _q(np.median([rows[i]["dev"]["sharpe"] for i in ix if rows[i]["status"] == "ok"])) if any(rows[i]["status"] == "ok" for i in ix) else None,
                      "gate_rate": _q(np.mean([bool(rows[i].get("gate")) for i in ix]))} for ix in q if len(ix)]
    return s


def overlap(dailies: dict, sharpe: dict, threshold: float = 0.7) -> dict:
    """How much each arm's ideas overlap with the other arms'. dailies: arm -> development daily returns (columns =
    proposals); sharpe: arm -> {proposal: development Sharpe}. Per arm: the share of its strategies whose returns
    correlate below the threshold with every strategy of the other arms, and the ideas only it found when all arms'
    strategies are grouped together (best strategies lead their idea)."""
    allc = pd.concat({a: d for a, d in dailies.items() if len(d.columns)}, axis=1)
    if allc.empty:
        return {}
    allc.columns = [f"{a}|{c}" for a, c in allc.columns]
    with np.errstate(invalid="ignore", divide="ignore"):
        C = allc.corr(min_periods=30)
    arm = lambda c: c.split("|")[0]
    out = {}
    for a in dailies:
        mine = [c for c in C.columns if arm(c) == a]; other = [c for c in C.columns if arm(c) != a]
        if not mine:
            continue
        mx = C.loc[mine, other].max(axis=1) if other else pd.Series(0.0, index=mine)
        out[a] = {"strategies": len(mine), "new_vs_others": _q((mx.fillna(0) < threshold).mean()), "median_max_corr": _q(mx.median())}
    order = sorted(C.columns, key=lambda c: -(sharpe.get(arm(c), {}).get(c.split("|")[1], -9)))
    groups: list[list[str]] = []
    for c in order:
        for gp in groups:
            v = C.loc[c, gp[0]]
            if np.isfinite(v) and v >= threshold:
                gp.append(c); break
        else:
            groups.append([c])
    for a in out:
        out[a]["ideas_found"] = sum(any(arm(c) == a for c in gp) for gp in groups)
        out[a]["ideas_only_this_arm"] = sum(all(arm(c) == a for c in gp) for gp in groups)
    out["_all"] = {"ideas": len(groups), "strategies": len(order)}
    return out


def markdown(arms: list[dict], overlap_table: dict | None = None) -> str:
    L = ["# Pilot report", ""]
    g = lambda a, *ks: (lambda v: "" if v is None else (f"{v:g}" if isinstance(v, (int, float)) else str(v)))(_dig(a, ks))
    cols = [a.get("label") or a.get("campaign") or a.get("name") or os.path.basename(a["out"]) for a in arms]
    rows = [("proposer", ("proposer",)), ("model", ("model",)), ("proposals", ("proposals",)), ("valid share", ("validity", "rate")),
            ("valid after a repair", ("validity", "valid_after_repair")), ("duplicate answers", ("validity", "duplicate_answers")),
            ("cost, $", ("cost", "usd")), ("$ per proposal", ("cost", "per_proposal")), ("minutes", ("cost", "minutes")),
            ("dev: share net > 0", ("dev", "net_positive")), ("dev: median Sharpe", ("dev", "sharpe_median")), ("dev: 90th pct Sharpe", ("dev", "sharpe_p90")),
            ("passed the gate", ("dev", "gate_passed")), ("gate rate", ("dev", "gate_rate")), ("validated", ("validation", "validated")),
            ("passed validation", ("validation", "passed")), ("judged on the holdout", ("confirmation", "sent")),
            ("holdout windows all OK", ("confirmation", "confirm_ok")), ("... and robust", ("confirmation", "confirm_and_robust_ok")),
            ("SUCCESS: passed the holdout (full rule incl. DSR)", ("confirmation", "passed")), ("families per valid", ("diversity", "families_per_valid")),
            ("ideas (by returns) per valid", ("diversity", "ideas_per_valid")),
            ("distinct features", ("diversity", "distinct_features"))]
    L += ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {lab} | " + " | ".join(g(a, *ks) for a in arms) + " |" for lab, ks in rows]
    if overlap_table:
        al = overlap_table.get("_all", {})
        L += ["", f"## Overlap between arms ({al.get('strategies')} strategies, {al.get('ideas')} ideas in all; same idea = development daily returns correlated 0.7 or more)", "",
              "| | strategies | new vs the other arms | median of max correlation with them | ideas it found | ideas only it found |", "|---|---|---|---|---|---|"]
        L += [f"| {c} | {o['strategies']} | {o['new_vs_others']} | {o['median_max_corr']} | {o['ideas_found']} | {o['ideas_only_this_arm']} |"
              for c, o in ((c, overlap_table.get(a.get("_key"))) for a, c in zip(arms, cols)) if o]
    for a, c in zip(arms, cols):
        L += ["", f"## {c}", ""]
        if a.get("by_member"):
            L += ["| member | model | proposals | valid | repaired | median dev Sharpe | new when proposed | passed gate | sent | held by the lead | median critic score |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            L += [f"| {m} | {x['model']} | {x['proposals']} | {x['valid']} | {x['repaired']} | {x['dev_sharpe_median']} | {x['new_at_proposal']} | {x['gate']} | "
                  f"{x['sent']} | {x['held']} | {x.get('critic_score_median')} |" for m, x in a["by_member"].items()]
            if (a.get("cost") or {}).get("by_purpose"):
                L.append("- cost by purpose: " + ", ".join(f"{k} ${v}" for k, v in a["cost"]["by_purpose"].items()))
            L.append("")
        if a.get("by_timeframe"):
            L += ["| timeframe | valid proposals | median dev Sharpe | passed the gate | validated | passed validation | successes |", "|---|---|---|---|---|---|---|"]
            L += [f"| {b} | {x['proposals']} | {x['dev_sharpe_median']} | {x['passed_gate']} | {x['validated']} | {x['passed_validation']} | {x['successes'] or ''} |"
                  for b, x in a["by_timeframe"].items()]
            L.append("")
        sp = (a.get("dev") or {}).get("second_part")
        if sp:
            L.append(f"- second part of development: {sp['passed_first']} passed the gate on the first part, {sp['passed_second_of_those']} of them on the second too; "
                     f"median Sharpe first {sp['sharpe_median_first']} -> second {sp['sharpe_median_second']}, rank correlation {sp['rank_corr_first_second']}")
        for w, d in (a.get("decay") or {}).items():
            L.append(f"- {w}: {d['strategies']} strategies, mean Sharpe dev {d['dev_sharpe_mean']} -> confirm {d['confirm_sharpe_mean']}, "
                     f"rank correlation {d['rank_corr_dev_confirm']}, gated {d['gated_confirm_sharpe_mean']} vs not gated {d['not_gated_confirm_sharpe_mean']}"
                     + (f"; rank correlation with the hidden Sharpe: second part {d['rank_corr_second_confirm']}" if d.get("rank_corr_second_confirm") is not None else "")
                     + (f", critic score {d['rank_corr_critic_confirm']}" if d.get("rank_corr_critic_confirm") is not None else ""))
        for p in (a.get("confirmation") or {}).get("strategies", []):
            nets = ", ".join(f"{k[:-4]} {v:.1f}%" for k, v in p.items() if k.endswith("_net") and k != "dev_net" and v is not None)
            L.append(f"- #{p['n']} {p['name']}: {p['verdict']}; dev Sharpe {p['dev_sharpe']:.2f}; confirm {nets}; DSR {p['dsr']} at {p['trials']} trials; "
                     f"largest share of profit: one coin {p['top_instrument_share']:.0%}, one month {p['top_month_share']:.0%}")
        if a.get("learning"):
            L.append("- learning: " + "; ".join(f"{x['proposals']}: valid {x['valid']}, dev Sharpe {x['dev_sharpe_median']}, gate {x['gate_rate']}" for x in a["learning"]))
        if (a.get("diversity") or {}).get("features_used"):
            L.append("- features: " + ", ".join(f"{k} {v}" for k, v in a["diversity"]["features_used"].items()))
    return "\n".join(L) + "\n"


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d
