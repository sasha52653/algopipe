"""python -m pilot run --config pilots/... [--proposer random --seed 0] [--runs DIR --out DIR --campaign NAME]
python -m pilot council --config pilots/... [--rounds N]
python -m pilot mech --config pilots/... [--rounds N]     the council on the mechanism tree (claims, predictions, moves)
python -m pilot anomalies --config pilots/... [--bar 1h]  the machine screen: the tree's anomaly feed (no model calls)
python -m pilot theses --config pilots/... [--rounds N]
python -m pilot data list|show D1|approve D1|reject D1 --config pilots/...   the data desk: requests, jobs, drafts awaiting approval   the thesis council (mechanism first; the config's "theses" section)
python -m pilot backfill --config pilots/... earlier strategies run on the config's whole development window (no new trials)
python -m pilot fingerprint                  the backtester's code fingerprint (what a config pins as bt_fingerprint)
python -m pilot report OUT [OUT ...] [--md report.md]
python -m pilot prompt --config ...          the prompts the model gets (no key needed)"""
from __future__ import annotations
import argparse, json, os, sys, time


def _cfg(a):
    from .loop import load_config
    cfg = load_config(a.config)
    for k in ("runs", "out", "campaign"):
        if getattr(a, k, None):
            cfg[k] = os.path.abspath(os.path.expanduser(getattr(a, k))) if k != "campaign" else a.campaign
    if getattr(a, "proposals", None):
        cfg["budget"]["proposals"] = a.proposals
    if getattr(a, "usd", None) is not None:
        cfg["budget"]["usd"] = a.usd
    if getattr(a, "proposer", None) == "random":
        cfg["model"] = None
    elif getattr(a, "model", None):
        cfg["model"] = dict(cfg["model"], id=a.model)
    if getattr(a, "no_kb", False):
        cfg.pop("kb", None)
    return cfg


def _proposer(cfg, a):
    from . import proposers as PR
    from .loop import system_for
    if a.proposer == "random":
        from .loop import tf_configs
        return PR.RandomProposer(a.seed, bar=next(iter(tf_configs(cfg))))      # the config's (first) timeframe
    p = PR.LLMProposer(cfg["model"], cfg["brief"].format(n_max=cfg["budget"]["proposals"]), cfg["budget"]["proposals"])
    p.system = system_for(cfg)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pilot"); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fingerprint")
    for name in ("run", "prompt", "council", "backfill", "theses", "mech", "anomalies", "cohorts"):
        p = sub.add_parser(name); p.add_argument("--config", required=True)
        p.add_argument("--proposer", choices=["llm", "random"], default="llm"); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--runs"); p.add_argument("--out"); p.add_argument("--campaign"); p.add_argument("--proposals", type=int); p.add_argument("--usd", type=float)
        p.add_argument("--model", help="OpenRouter model id in place of the config's"); p.add_argument("--no-kb", action="store_true", help="without the knowledge base")
        if name in ("council", "theses", "mech"):
            p.add_argument("--rounds", type=int, help="stop after this many rounds")
        if name == "anomalies":
            p.add_argument("--bar", help="one timeframe (default: all)")
        if name == "cohorts":
            p.add_argument("--directory", required=True, help="the account directory (research/hl_accounts/cohorts.py --directory)")
            p.add_argument("--cohorts", required=True, help="where to write the proposed cohorts")
            p.add_argument("--n", type=int, default=12, help="cohorts per member")
            p.add_argument("--tried", help="a text file: what earlier cohorts showed")
            p.add_argument("--taken", help="a cohorts file whose names are already used")
    p = sub.add_parser("data"); p.add_argument("action", choices=["list", "show", "approve", "reject"]); p.add_argument("draft", nargs="?")
    p.add_argument("--config", required=True)
    p = sub.add_parser("report"); p.add_argument("outs", nargs="+"); p.add_argument("--md"); p.add_argument("--json")
    p.add_argument("--first", type=int, help="only the first N proposals of each arm")
    a = ap.parse_args(argv)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.cmd == "fingerprint":
        from .loop import bt_fingerprint
        print(bt_fingerprint()); return 0
    if a.cmd == "data":
        from .loop import load_config
        from .data_requests import DataDesk
        from . import data_drafts as DR
        from bt.data.store import Store
        c = load_config(a.config); dd = c["theses"]["data_desk"]
        desk = DataDesk(dd["dir"], Store(c["store"]), c["campaign"], dd.get("usd_max", 200.0))
        if a.action == "list":
            print("REQUESTS\n" + desk.requests_text(100))
            print("\nJOBS\n" + "\n".join(f"- {j['id']} {j['connector']} {desk.job_state(j)['status']} {j.get('usd', j.get('estimate', {}).get('usd', ''))} USD" for j in desk.jobs()))
            print("\nDRAFTS\n" + "\n".join(f"- {m['id']} [{m['status']}] {(m.get('spec') or {}).get('name', '')}: {m['source'][:100]}" for m in DR.drafts(desk)))
            print("\n" + desk.budget_text())
        elif a.action == "show":
            print(DR.show(desk, a.draft))
        else:
            m = DR.decide(desk, a.draft, a.action == "approve", os.environ.get("USER", ""))
            print(f"{a.draft}: {m['status']} (an approved draft is downloaded, parsed and imported at the council's next round)")
        return 0
    if a.cmd == "report":
        from . import report as RP
        outs = [os.path.expanduser(o) for o in a.outs]
        arms = [dict(RP.summarize(o, a.first), _key=o) for o in outs]
        ov = None
        if len(outs) > 1:
            dl = {o: RP.arm_daily(o, a.first) for o in outs}
            sh = {o: {str(r["n"]): r["dev"]["sharpe"] for r in RP._jl(os.path.join(o, "proposals.jsonl")) if r.get("status") == "ok"} for o in outs}
            ov = RP.overlap(dl, sh)
            for x in arms:
                x["overlap"] = ov.get(x["_key"])
        md = RP.markdown(arms, ov)
        if a.md:
            open(a.md, "w").write(md)
        if a.json:
            json.dump(arms, open(a.json, "w"), indent=1, default=str)
        print(md)
        return 0
    cfg = _cfg(a)
    if a.cmd == "prompt":
        from . import proposers as PR
        from .loop import system_for
        p = PR.LLMProposer.__new__(PR.LLMProposer)
        p.brief = cfg["brief"].format(n_max=cfg["budget"]["proposals"]); p.n_max = cfg["budget"]["proposals"]
        p.system = system_for(cfg)
        print(p.system, "\n\n=====\n\n", p.user_prompt([]))
        return 0
    from .loop import Pilot
    if a.cmd == "backfill":
        Pilot(cfg, None, log).backfill(); return 0
    if a.cmd == "theses":
        from .thesis_council import ThesisCouncil
        pl = Pilot(cfg, None, log)
        th = dict(cfg["theses"])
        if th.get("prior_notes") and not os.path.isabs(os.path.expanduser(th["prior_notes"])):     # relative to the config file
            th["prior_notes"] = os.path.join(os.path.dirname(os.path.abspath(a.config)), th["prior_notes"])
        co = ThesisCouncil(pl, th, cfg["brief"].format(n_max=cfg["budget"]["proposals"]), (cfg.get("model") or {}).get("key_file"))
        log(json.dumps(co.run(max_rounds=a.rounds)))
        return 0
    if a.cmd == "cohorts":
        from . import cohort_rules as CR
        taken = [c["name"] for c in json.load(open(a.taken))["cohorts"]] if a.taken else []
        r = CR.propose(cfg, json.load(open(a.directory)), a.n, open(a.tried).read() if a.tried else "", taken, log=log)
        json.dump(r, open(a.cohorts, "w"), indent=1)
        log(f"cohorts: {len(r['cohorts'])} kept, {len(r['rejected'])} rejected, ${r['cost']:.2f} -> {a.cohorts}")
        return 0
    if a.cmd == "anomalies":
        from . import enumerate as EN
        pl = Pilot(cfg, None, log)
        for b in ([a.bar] if a.bar else pl.bars):
            EN.run(pl, b, cfg.get("anomalies") if isinstance(cfg.get("anomalies"), dict) else None, log)
        return 0
    if a.cmd == "mech":
        from .mech_council import MechCouncil
        pl = Pilot(cfg, None, log)
        co = MechCouncil(pl, cfg["council"], cfg["brief"].format(n_max=cfg["budget"]["proposals"]), (cfg.get("model") or {}).get("key_file"))
        log(json.dumps(co.run(max_rounds=a.rounds)))
        from . import report as RP
        arm = RP.summarize(cfg["out"]); open(os.path.join(cfg["out"], "report.md"), "w").write(RP.markdown([arm]))
        json.dump(arm, open(os.path.join(cfg["out"], "report.json"), "w"), indent=1, default=str)
        return 0
    if a.cmd == "council":
        from .council import Council
        pl = Pilot(cfg, None, log)
        co = Council(pl, cfg["council"], cfg["brief"].format(n_max=cfg["budget"]["proposals"]), (cfg.get("model") or {}).get("key_file"))
        log(json.dumps(co.run(max_rounds=a.rounds)))
        from . import report as RP
        arm = RP.summarize(cfg["out"]); open(os.path.join(cfg["out"], "report.md"), "w").write(RP.markdown([arm]))
        json.dump(arm, open(os.path.join(cfg["out"], "report.json"), "w"), indent=1, default=str)
        return 0
    pl = Pilot(cfg, _proposer(cfg, a), log)
    if a.cmd == "run":
        r = pl.run(); log(json.dumps(r))
    from . import report as RP
    arm = RP.summarize(cfg["out"]); open(os.path.join(cfg["out"], "report.md"), "w").write(RP.markdown([arm]))
    json.dump(arm, open(os.path.join(cfg["out"], "report.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
