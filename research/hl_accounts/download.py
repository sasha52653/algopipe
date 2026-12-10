"""Account-level Hyperliquid fills: the requester-pays node archive streamed hour by hour and reduced to one row per
account, perp coin and hour, kept per day (the raw files are deleted as soon as they are read).

Each fill in the archive carries the account, its position in that coin before the fill (startPosition), the realised
profit (closedPnl), the fee, whether it took liquidity (crossed) and a liquidation record. Per (account, coin, hour):

  pos0, pos1      signed position before the hour's first fill and after its last (coins); pos1 = last start + signed size
  t0, t1          times of the first and last fill (ms), to merge an hour split over two files
  buy, sell       coins bought and sold;  notional  traded notional (USD);  taker  notional that took liquidity
  pnl, fee        realised profit and fees (USD);  n  fills
  liq             notional of the account's own position liquidated;  liq_by  notional it took over as a liquidator
  px              volume-weighted price of the hour's fills

Usage: download.py OUT_DIR [FROM YYYYMMDD] [TO YYYYMMDD] [--workers 6] [--usd-max 45] [--estimate]"""
from __future__ import annotations
import concurrent.futures as cf, json, os, re, subprocess, sys, time
import numpy as np, pandas as pd

BUCKET = "s3://hl-mainnet-node-data"
PARTS = (("node_fills/hourly", "20250525", "20250727"), ("node_fills_by_block/hourly", "20250727", "29991231"))
USD_GB = 0.09
HOUR_MS = 3600 * 1000
try:
    import orjson
    loads = orjson.loads
except ImportError:                                                           # pragma: no cover
    loads = json.loads
COLS = ("pos0", "pos1", "t0", "t1", "buy", "sell", "notional", "taker", "pnl", "fee", "n", "liq", "liq_by", "pxv")


def aws(*a):
    return subprocess.run(["aws", "s3", *a, "--request-payer", "requester"], capture_output=True, text=True, timeout=900)


def reduce_lines(lines) -> pd.DataFrame:
    """Fill lines (old format: one [user, fill] per line; by-block: {"events": [[user, fill], ...]}) -> account rows."""
    acc = {}
    for line in lines:
        if not line:
            continue
        o = loads(line)
        evs = o["events"] if isinstance(o, dict) else [o]
        for user, f in evs:
            c = f.get("coin", "")
            if c.startswith("@") or c.startswith("#") or "/" in c or ":" in c:                     # spot pairs, outcome markets and builder-deployed markets
                continue
            t = int(f["time"]); h = -(-t // HOUR_MS) * HOUR_MS              # the hour the fill ends in (ms)
            sz = float(f["sz"]); px = float(f["px"]); sgn = 1.0 if f.get("side") == "B" else -1.0
            start = float(f.get("startPosition") or 0.0); usd = sz * px
            k = (user, c, h); a = acc.get(k)
            if a is None:
                a = acc[k] = [start, start + sgn * sz, t, t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0]
            elif t >= a[3]:
                a[1] = start + sgn * sz; a[3] = t
            if t < a[2]:
                a[0] = start; a[2] = t
            if sgn > 0:
                a[4] += sz
            else:
                a[5] += sz
            a[6] += usd; a[13] += usd * px
            if f.get("crossed"):
                a[7] += usd
            a[8] += float(f.get("closedPnl") or 0.0); a[9] += float(f.get("fee") or 0.0); a[10] += 1
            lq = f.get("liquidation")
            if lq:
                if lq.get("liquidatedUser") == user:
                    a[11] += usd
                else:
                    a[12] += usd
    if not acc:
        return pd.DataFrame()
    keys = list(acc); vals = np.array([acc[k] for k in keys], float)
    d = pd.DataFrame(vals, columns=COLS)
    d.insert(0, "hour", np.array([k[2] for k in keys], np.int64)); d.insert(0, "coin", [k[1] for k in keys]); d.insert(0, "user", [k[0] for k in keys])
    return d


def merge(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of the same (user, coin, hour) from two files -> one: first start, last end, sums."""
    if not d.duplicated(["user", "coin", "hour"]).any():
        return d
    d = d.sort_values("t0")
    g = d.groupby(["user", "coin", "hour"], sort=False)
    first = g[["pos0", "t0"]].first(); last = d.sort_values("t1").groupby(["user", "coin", "hour"], sort=False)[["pos1", "t1"]].last()
    sums = g[["buy", "sell", "notional", "taker", "pnl", "fee", "n", "liq", "liq_by", "pxv"]].sum()
    return pd.concat([first, last, sums], axis=1).reset_index()[["user", "coin", "hour", *COLS]]


def one_hour(pre: str, day: str, hour: int, tmp: str) -> tuple[pd.DataFrame, int]:
    import lz4.frame
    f = os.path.join(tmp, f"{day}_{hour}.lz4")
    r = subprocess.run(["aws", "s3", "cp", "--quiet", f"{BUCKET}/{pre}/{day}/{hour}.lz4", f, "--request-payer", "requester"],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not os.path.exists(f):
        return pd.DataFrame(), -1
    n = os.path.getsize(f)
    try:
        with lz4.frame.open(f, "rb") as fh:
            return reduce_lines(x.rstrip(b"\n") for x in fh), n
    finally:
        os.remove(f)


def days(lo: str, hi: str) -> list[tuple[str, str]]:
    out = []
    for pre, a, b in PARTS:
        for d in re.findall(r"PRE (\d{8})/", aws("ls", f"{BUCKET}/{pre}/").stdout):
            if a <= d < b and lo <= d <= hi:
                out.append((pre, d))
    return out


def finish(d: pd.DataFrame) -> pd.DataFrame:
    d = merge(d)
    d["px"] = np.where(d["notional"] > 0, d["pxv"] / d["notional"], np.nan)
    d = d.drop(columns="pxv")
    for c in ("pos0", "pos1", "buy", "sell", "notional", "taker", "pnl", "fee", "liq", "liq_by", "px"):
        d[c] = d[c].astype(np.float32) if c not in ("pos0", "pos1", "buy", "sell") else d[c].astype(np.float64)
    d["n"] = d["n"].astype(np.int32); d["t0"] = d["t0"].astype(np.int64); d["t1"] = d["t1"].astype(np.int64)
    d["user"] = d["user"].astype("category"); d["coin"] = d["coin"].astype("category")
    return d


def main(out, lo="20250525", hi=None, workers=6, usd_max=45.0, estimate=False):
    hi = hi or time.strftime("%Y%m%d", time.gmtime(time.time() - 2 * 86400))
    out = os.path.expanduser(out); os.makedirs(os.path.join(out, "days"), exist_ok=True)
    tmp = os.path.join(out, "tmp"); os.makedirs(tmp, exist_ok=True)
    todo = days(lo, hi)
    if estimate:
        smp = todo[:: max(1, len(todo) // 12)]; gb = 0.0
        for pre, d in smp:
            m = re.search(r"Total Size: (\d+)", aws("ls", "--summarize", "--recursive", f"{BUCKET}/{pre}/{d}/").stdout)
            gb += int(m.group(1)) / 1e9 if m else 0.0
        gb = gb / max(1, len(smp)) * len(todo)
        print(json.dumps({"days": len(todo), "gb": round(gb, 1), "usd": round(gb * USD_GB, 2)})); return
    p_log = os.path.join(out, "progress.json")
    prog = json.load(open(p_log)) if os.path.exists(p_log) else {"days": {}, "bytes": 0}
    with cf.ProcessPoolExecutor(int(workers)) as pool:
        for pre, d in todo:
            if d in prog["days"]:
                continue
            if prog["bytes"] / 1e9 * USD_GB >= float(usd_max):
                print(time.strftime("%H:%M:%S"), f"budget reached: {prog['bytes'] / 1e9:.0f} GB", flush=True); break
            t0 = time.time()
            res = list(pool.map(one_hour, [pre] * 24, [d] * 24, range(24), [tmp] * 24))
            missing = [h for h, (_, n) in enumerate(res) if n < 0]
            parts = [x for x, _ in res if len(x)]
            nb = sum(max(0, n) for _, n in res)
            if parts:
                df = finish(pd.concat(parts, ignore_index=True))
                df.to_parquet(os.path.join(out, "days", f"{d}.parquet"), index=False, compression="zstd")
            else:
                df = pd.DataFrame()
            prog["days"][d] = {"rows": len(df), "bytes": nb, "missing_hours": missing, "users": int(df["user"].nunique()) if len(df) else 0}
            prog["bytes"] += nb
            json.dump(prog, open(p_log + ".tmp", "w")); os.replace(p_log + ".tmp", p_log)
            print(time.strftime("%H:%M:%S"), d, f"{len(df)} rows, {prog['days'][d]['users']} accounts, {nb / 1e6:.0f} MB, {time.time() - t0:.0f}s"
                  + (f", MISSING hours {missing}" if missing else "") + f" | total {prog['bytes'] / 1e9:.0f} GB = ${prog['bytes'] / 1e9 * USD_GB:.2f}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    for k in ("--workers", "--usd-max"):
        if k in a:
            i = a.index(k); kw[k[2:].replace("-", "_")] = float(a[i + 1]) if k == "--usd-max" else int(a[i + 1]); del a[i:i + 2]
    if "--estimate" in a:
        a.remove("--estimate"); kw["estimate"] = True
    main(*a, **kw)
