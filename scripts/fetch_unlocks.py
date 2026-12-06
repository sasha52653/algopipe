"""Download DefiLlama's token unlock data for bt.data.importers.import_unlocks:
python scripts/fetch_unlocks.py DIR [--refresh]

  DIR/index.json        https://defillama-datasets.llama.fi/emissionsIndex (every project's events)
  DIR/cglist.json       https://api.coingecko.com/api/v3/coins/list (gecko id -> symbol)
  DIR/sched_<slug>.json https://defillama-datasets.llama.fi/emissions/<slug> (the documented schedule), for every
                        project with scheduled cliffs; kept when present unless --refresh"""
import json, os, sys, time, urllib.request


def get(url, path, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "algopipe"})
            data = urllib.request.urlopen(req, timeout=120).read()
            json.loads(data)                                                    # a valid JSON answer, or retry
            tmp = path + ".tmp"; open(tmp, "wb").write(data); os.replace(tmp, path)
            return True
        except Exception as e:                                                  # noqa: BLE001
            err = e; time.sleep(3 + 5 * k)
    print(f"failed: {url}: {err}", file=sys.stderr)
    return False


def main(d, refresh=False):
    os.makedirs(d, exist_ok=True)
    get("https://defillama-datasets.llama.fi/emissionsIndex", os.path.join(d, "index.json"))
    if refresh or not os.path.exists(os.path.join(d, "cglist.json")):
        get("https://api.coingecko.com/api/v3/coins/list", os.path.join(d, "cglist.json"))
    idx = json.load(open(os.path.join(d, "index.json")))["data"]
    slugs = sorted({e["protocolSlug"] for e in idx if e.get("protocolSlug") and any(ev.get("unlockType") == "cliff" for ev in e.get("events") or [])})
    got = fail = 0
    for s in slugs:
        p = os.path.join(d, f"sched_{s}.json")
        if os.path.exists(p) and not refresh:
            continue
        ok = get(f"https://defillama-datasets.llama.fi/emissions/{s}", p); got += ok; fail += not ok
        time.sleep(0.3)
    print(f"{len(slugs)} projects with cliffs; downloaded {got}, failed {fail}")


if __name__ == "__main__":
    main(sys.argv[1], "--refresh" in sys.argv)
