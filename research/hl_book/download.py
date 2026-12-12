"""Hyperliquid order-book depth from the requester-pays archive (s3://hyperliquid-archive/market_data/DATE/HOUR/l2Book/COIN.lz4:
about two snapshots a second of the best 20 price levels on each side), reduced to one row per coin and sampled hour.

Only four hours of each day are read (the ones that end on a 4h bar close: 03, 11, 19 and 23 UTC), and of each hour
one snapshot in 60 (about one every half minute), so the transfer is a sixth of the archive. Raw files are deleted as
soon as they are read. Per (coin, hour):
  spr     median bid-ask spread, bps of the mid
  dep_b, dep_a    median dollars resting in the 20 bid / ask levels
  span_b, span_a  median distance from the mid to the 20th level, bps
  den     median dollars per bp of price over those levels, both sides: (dep_b + dep_a) / (span_b + span_a)
  imb     mean (dep_b - dep_a) / (dep_b + dep_a)
  top_b, top_a    median dollars at the best bid / ask
  n       snapshots read
Usage: download.py OUT_DIR [FROM YYYYMMDD] [TO YYYYMMDD] [--workers 5] [--usd-max 30] [--every 60] [--estimate]"""
from __future__ import annotations
import concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd, lz4.frame

ROOT = "s3://hyperliquid-archive/market_data"; HOURS = (3, 11, 19, 23); EVERY = 60; USD_GB = 0.09
try:
    import orjson
    loads = orjson.loads
except ImportError:                                                           # pragma: no cover
    loads = json.loads


def reduce_file(path: str, every: int = EVERY):
    raw = lz4.frame.decompress(open(path, "rb").read()); lines = raw.split(b"\n")
    rows = []
    for line in lines[::every]:
        if not line:
            continue
        try:
            lv = loads(line)["raw"]["data"]["levels"]; b, a = lv[0], lv[1]
            if not b or not a:
                continue
            bp = np.array([float(x["px"]) for x in b]); bs = np.array([float(x["sz"]) for x in b])
            ap = np.array([float(x["px"]) for x in a]); az = np.array([float(x["sz"]) for x in a])
        except Exception:                                                     # noqa: BLE001 - a broken line is skipped
            continue
        mid = (bp[0] + ap[0]) / 2
        if not mid > 0 or ap[0] < bp[0]:
            continue
        db = float((bp * bs).sum()); da = float((ap * az).sum())
        sb = (mid - bp[-1]) / mid * 1e4; sa = (ap[-1] - mid) / mid * 1e4
        rows.append(((ap[0] - bp[0]) / mid * 1e4, db, da, sb, sa, (db + da) / max(sb + sa, 1e-9), (db - da) / max(db + da, 1e-9), bp[0] * bs[0], ap[0] * az[0]))
    if not rows:
        return None
    r = np.array(rows); m = np.median(r, 0)
    return [float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), float(r[:, 6].mean()), float(m[7]), float(m[8]), len(rows)]


COLS = ["spr", "dep_b", "dep_a", "span_b", "span_a", "den", "imb", "top_b", "top_a", "n"]


def one_hour(day: str, hour: int, tmp: str, every: int = EVERY):
    d = os.path.join(tmp, f"{day}_{hour}"); os.makedirs(d, exist_ok=True)
    r = subprocess.run(["aws", "s3", "cp", "--recursive", "--quiet", f"{ROOT}/{day}/{hour}/l2Book/", d, "--request-payer", "requester"], capture_output=True, text=True, timeout=1800)
    out, size = [], 0
    for f in glob.glob(os.path.join(d, "*.lz4")):
        size += os.path.getsize(f); coin = os.path.basename(f)[:-4]
        if coin.startswith("@") or ":" in coin or "/" in coin:               # spot pairs and builder-deployed markets
            continue
        try:
            v = reduce_file(f, every)
        except Exception:                                                     # noqa: BLE001 - a truncated file
            v = None
        if v:
            out.append([coin, hour] + v)
    shutil.rmtree(d, ignore_errors=True)
    return out, size, r.returncode


def main(argv):
    a = [x for x in argv if not x.startswith("--")]; opt = {argv[i][2:]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--") and not argv[i + 1].startswith("--")}
    out = a[0]; lo = a[1] if len(a) > 1 else "20230415"; hi = a[2] if len(a) > 2 else "29991231"
    every = int(opt.get("every", EVERY))                                      # from mid-June 2026 the archive keeps a tenth of the snapshots: read more of them
    workers = int(opt.get("workers", 5)); usd_max = float(opt.get("usd-max", 30)); os.makedirs(os.path.join(out, "days"), exist_ok=True)
    tmp = os.path.join(out, "tmp"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    ls = subprocess.run(["aws", "s3", "ls", ROOT + "/", "--request-payer", "requester"], capture_output=True, text=True, timeout=600).stdout
    days = sorted(x.split()[-1].strip("/") for x in ls.splitlines() if x.strip().startswith("PRE"))
    days = [d for d in days if lo <= d <= hi and not os.path.exists(os.path.join(out, "days", d + ".parquet"))]
    up = os.path.join(out, "usage.json"); use = json.load(open(up)) if os.path.exists(up) else {"bytes": 0, "days": 0}
    print(f"{len(days)} days to read; {use['bytes'] / 1e9:.1f} GB so far (${use['bytes'] / 1e9 * USD_GB:.2f})", flush=True)
    if "--estimate" in argv:
        return
    t0 = time.time()
    with cf.ProcessPoolExecutor(workers) as ex:
        for i, day in enumerate(reversed(days)):                              # newest first: the months that judge strategies come first
            if use["bytes"] / 1e9 * USD_GB >= usd_max:
                print(f"stopped at the cap: ${use['bytes'] / 1e9 * USD_GB:.2f}", flush=True); break
            res = list(ex.map(one_hour, [day] * len(HOURS), HOURS, [tmp] * len(HOURS), [every] * len(HOURS)))
            rows = [r for o, _, _ in res for r in o]; size = sum(s for _, s, _ in res)
            df = pd.DataFrame(rows, columns=["coin", "hour"] + COLS); df.insert(0, "day", day)
            df.to_parquet(os.path.join(out, "days", day + ".parquet.tmp")); os.replace(os.path.join(out, "days", day + ".parquet.tmp"), os.path.join(out, "days", day + ".parquet"))
            use["bytes"] += size; use["days"] += 1; json.dump(use, open(up, "w"))
            if i % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} {day}: {len(df)} rows, {size / 1e6:.0f} MB, hours ok {[rc == 0 for _, _, rc in res]}; total {use['bytes'] / 1e9:.1f} GB "
                      f"${use['bytes'] / 1e9 * USD_GB:.2f}, {(time.time() - t0) / (i + 1):.0f}s/day", flush=True)
    print("DONE", f"{use['bytes'] / 1e9:.1f} GB ${use['bytes'] / 1e9 * USD_GB:.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
