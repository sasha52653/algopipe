"""python -m paper step --config papers/hl_research_books.json     one paper step (sync, snapshot, decide, replay, report)
python -m paper status --config ...                               the summary of the last step
python -m paper seed --config ... --from-store DIR [--collector DIR]   a new paper store: symbol map, relistings and the
                                                                    frozen models from DIR; Hyperliquid history from the collector"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m paper"); sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("step", "status", "seed"):
        p = sub.add_parser(n); p.add_argument("--config", required=True)
        if n == "step":
            p.add_argument("--no-sync", action="store_true")
        if n == "seed":
            p.add_argument("--from-store", required=True); p.add_argument("--collector")
    a = ap.parse_args(argv)
    from .step import Paper, load_config
    cfg = load_config(a.config)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.cmd == "step":
        r = Paper(cfg, log).step(sync=not a.no_sync)
        print(json.dumps({k: v for k, v in r.items() if k != "summary"}))
        return 1 if r.get("notes") else 0
    if a.cmd == "status":
        p = os.path.join(cfg["state"], "summary.json")
        print(open(p).read() if os.path.exists(p) else "no step has run yet")
        al = os.path.join(cfg["state"], "ALERT.json")
        if os.path.exists(al):
            print("ALERT:", open(al).read())
        return 0
    if a.cmd == "seed":
        src = os.path.expanduser(a.from_store); dst = cfg["store"]
        os.makedirs(os.path.join(dst, "meta"), exist_ok=True)
        for f in ("symbols.csv", "relistings.csv"):
            if os.path.exists(os.path.join(src, "meta", f)):
                shutil.copy2(os.path.join(src, "meta", f), os.path.join(dst, "meta", f))
        ids = sorted({b["strategy"]["signal"].get("model_id") for b in cfg["books"]} - {None})
        for m in ids:
            shutil.copytree(os.path.join(src, "models", m), os.path.join(dst, "models", m), dirs_exist_ok=True)
        n = 0
        if a.collector:                                                   # Hyperliquid history the collector already holds
            col = os.path.expanduser(a.collector)
            for rel in ("raw/hyperliquid_api/bars/" + cfg["data"]["bar"], "raw/hyperliquid_api/funding", "raw/hyperliquid_api/instruments"):
                s = os.path.join(col, rel)
                if os.path.isdir(s):
                    shutil.copytree(s, os.path.join(dst, rel), dirs_exist_ok=True); n += len(os.listdir(s))
        from bt import models
        from bt.data.store import Store
        for m in ids:
            models.load(Store(dst), m)                                    # the copied bundle checks against its id
        print(json.dumps({"store": dst, "models": ids, "hyperliquid_files": n}))
        return 0


if __name__ == "__main__":
    sys.exit(main())
