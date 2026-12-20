"""Every Hyperliquid vault's list entry, and the whole-life history of each vault that reached a meaningful size
(research/vaults/protocol.json). Public API, no key. Resumable.
  pull.py OUT   -> OUT/list.json, OUT/details.jsonl"""
import json, os, sys, time, urllib.error, urllib.request

LIST, INFO = "https://stats-data.hyperliquid.xyz/Mainnet/vaults", "https://api.hyperliquid.xyz/info"
HLP = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def req(url, body=None, tries=10):
    for k in range(tries):
        try:
            r = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(15 * (k + 1)); continue
            raise
        except Exception:
            time.sleep(10)
    raise RuntimeError(f"no answer from {url} {body}")


def size(x):
    s = x["summary"]; pn = dict(x.get("pnls") or [])
    peak = max([abs(float(p)) for k in pn for p in pn[k]] or [0.0])
    return float(s.get("tvl") or 0.0), peak


def main(out):
    os.makedirs(out, exist_ok=True); path = os.path.join(out, "details.jsonl")
    v = req(LIST); json.dump(v, open(os.path.join(out, "list.json"), "w"))
    kids = set((req(INFO, {"type": "vaultDetails", "vaultAddress": HLP}).get("relationship") or {}).get("data", {}).get("childAddresses", []))
    skip = {HLP} | kids
    cand = [x for x in v if x["summary"]["vaultAddress"] not in skip and (size(x)[0] >= 1e4 or size(x)[1] >= 2e3)]
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["vaultAddress"] for l in open(path) if l.strip()}
    log(f"{len(v)} vaults listed, {len(kids)} HLP sub-vaults skipped, {len(cand)} reached a meaningful size, {len(done)} already pulled")
    with open(path, "a") as f:
        for i, x in enumerate(cand):
            a = x["summary"]["vaultAddress"]
            if a in done:
                continue
            d = req(INFO, {"type": "vaultDetails", "vaultAddress": a}); p = dict(d.get("portfolio") or [])
            keep = {k: d.get(k) for k in ("name", "vaultAddress", "leader", "leaderCommission", "leaderFraction", "isClosed", "allowDeposits", "relationship")}
            keep.update(followers_n=len(d.get("followers") or []), createTimeMillis=x["summary"].get("createTimeMillis"), tvl_now=size(x)[0],
                        allTime=p.get("allTime"), month=p.get("month"))
            f.write(json.dumps(keep) + "\n"); f.flush(); time.sleep(0.8)
            if i % 200 == 0:
                log(f"  {i}/{len(cand)}")
    log("PULL DONE")


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
