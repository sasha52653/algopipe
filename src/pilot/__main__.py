"""python -m pilot run --config pilots/hl_pilot_1.json [--proposer random --seed 0] [--runs DIR --out DIR --campaign NAME] [--audit]
python -m pilot audit --config ...           every valid proposal on the confirmation windows (after the run)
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
    return cfg


def _proposer(cfg, a):
    from . import proposers as PR
    if a.proposer == "random":
        return PR.RandomProposer(a.seed)
    return PR.LLMProposer(cfg["model"], cfg["brief"].format(n_max=cfg["budget"]["proposals"]), cfg["budget"]["proposals"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pilot"); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "audit", "prompt"):
        p = sub.add_parser(name); p.add_argument("--config", required=True)
        p.add_argument("--proposer", choices=["llm", "random"], default="llm"); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--runs"); p.add_argument("--out"); p.add_argument("--campaign"); p.add_argument("--proposals", type=int); p.add_argument("--usd", type=float)
        if name == "run":
            p.add_argument("--audit", action="store_true", help="afterwards, run every valid proposal on the confirmation windows")
    p = sub.add_parser("report"); p.add_argument("outs", nargs="+"); p.add_argument("--md"); p.add_argument("--json")
    a = ap.parse_args(argv)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.cmd == "report":
        from . import report as RP
        arms = [RP.summarize(os.path.expanduser(o)) for o in a.outs]
        md = RP.markdown(arms)
        if a.md:
            open(a.md, "w").write(md)
        if a.json:
            json.dump(arms, open(a.json, "w"), indent=1, default=str)
        print(md)
        return 0
    cfg = _cfg(a)
    if a.cmd == "prompt":
        from . import proposers as PR
        p = PR.LLMProposer.__new__(PR.LLMProposer)
        p.brief = cfg["brief"].format(n_max=cfg["budget"]["proposals"]); p.n_max = cfg["budget"]["proposals"]
        p.system = PR.system_prompt()
        print(p.system, "\n\n=====\n\n", p.user_prompt([]))
        return 0
    from .loop import Pilot
    pl = Pilot(cfg, _proposer(cfg, a), log)
    if a.cmd == "run":
        r = pl.run(); log(json.dumps(r))
    if a.cmd == "audit" or getattr(a, "audit", False):
        pl.audit()
    from . import report as RP
    arm = RP.summarize(cfg["out"]); open(os.path.join(cfg["out"], "report.md"), "w").write(RP.markdown([arm]))
    json.dump(arm, open(os.path.join(cfg["out"], "report.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
