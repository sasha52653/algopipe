"""python -m kb sync    --config pilots/hl_pilot_1.json     ingest the registries and pilot logs named in the config's kb block
python -m kb stats   --config ...
python -m kb digest  --config ... [--chars 12000]         what a proposer under this config reads
python -m kb analyze --config ...                        an analyst model writes notes into the knowledge base"""
from __future__ import annotations
import argparse, json, sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kb"); ap.add_argument("cmd", choices=["sync", "stats", "digest", "analyze"])
    ap.add_argument("--config", required=True); ap.add_argument("--chars", type=int, default=12000)
    ap.add_argument("--bar", help="the timeframe to read, for a config with several (default: its first)")
    a = ap.parse_args(argv)
    from pilot.loop import load_config, tf_configs, check_periods
    from . import KB, View, windows_for
    cfg = load_config(a.config); k = cfg.get("kb") or {}
    if not k:
        sys.exit("the config has no kb block")
    kb = KB(k["path"])
    if a.cmd == "sync":
        print(json.dumps(kb.sync(k.get("sources", []), k.get("pilots", [])), indent=1)); return 0
    if a.cmd == "stats":
        print(json.dumps(kb.stats(), indent=1)); return 0
    check_periods(cfg)                                                  # as a campaign does
    tfs = tf_configs(cfg); bar = a.bar or next(iter(tfs))
    if bar not in tfs:
        sys.exit(f"--bar must be one of {', '.join(tfs)}")
    vis, judge = windows_for(tfs[bar], list(tfs.values()))
    view = View(kb, vis, judge, sources=k.get("read_sources", ["research"]), bar=bar)
    if a.cmd == "digest":
        print(view.digest(a.chars, float(cfg.get("same_idea_corr", 0.7)))); return 0
    from .analyst import analyze
    print(json.dumps(analyze(view, k.get("analyst_model") or cfg["model"], cfg.get("campaign")), indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
