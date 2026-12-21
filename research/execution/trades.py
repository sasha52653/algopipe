"""Trades for the execution study (research/execution/protocol.json): Hyperliquid's node fill archive (requester pays), only
the hour after each 4h close at which the book trades, only fills that took liquidity (one per trade), only the coins the book
trades at that close. Each kept trade: time (ms), coin, price, size, whether the taker bought. Raw files are deleted as soon as
they are read; the download stops when its cost reaches USD_MAX.
Usage: trades.py OUT_DIR [--workers 4] [--usd-max 15]   (reads OUT_DIR/orders.parquet, writes OUT_DIR/trades/YYYYMMDD_HH.parquet)"""
from __future__ import annotations
import concurrent.futures as cf, json, os, subprocess, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hl_accounts"))
import download as DL                                                         # the archive's layout, prefixes and line formats

HOUR_MS = 3600 * 1000


def one_file(pre: str, day: str, hour: int, coins: frozenset, tmp: str, out: str) -> tuple[int, int]:
    """(bytes downloaded, trades kept); bytes -1 if the file is not in the archive."""
    import lz4.frame
    f = os.path.join(tmp, f"{day}_{hour:02d}.lz4")
    r = subprocess.run(["aws", "s3", "cp", "--quiet", f"{DL.BUCKET}/{pre}/{day}/{hour}.lz4", f, "--request-payer", "requester"],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not os.path.exists(f):
        return -1, 0
    n = os.path.getsize(f); h0 = int(pd.Timestamp(f"{day} {hour:02d}:00").value // 10**6); h1 = h0 + HOUR_MS
    t, c, px, sz, buy = [], [], [], [], []
    try:
        with lz4.frame.open(f, "rb") as fh:
            for line in fh:
                line = line.rstrip(b"\n")
                if not line:
                    continue
                o = DL.loads(line)
                for user, x in (o["events"] if isinstance(o, dict) else [o]):
                    if not x.get("crossed") or x.get("coin") not in coins:
                        continue
                    tt = int(x["time"])
                    if h0 <= tt < h1:
                        t.append(tt); c.append(x["coin"]); px.append(float(x["px"])); sz.append(float(x["sz"])); buy.append(x.get("side") == "B")
    finally:
        os.remove(f)
    d = pd.DataFrame({"t": np.array(t, np.int64), "coin": pd.Categorical(c), "px": np.array(px, float), "sz": np.array(sz, float), "buy": np.array(buy, bool)})
    d.sort_values(["coin", "t"], kind="stable").to_parquet(os.path.join(out, f"{day}_{hour:02d}.parquet"), index=False, compression="zstd")
    return n, len(d)


def main(out, workers=4, usd_max=15.0):
    out = os.path.expanduser(out); od = pd.read_parquet(os.path.join(out, "orders.parquet"))
    tdir = os.path.join(out, "trades"); tmp = os.path.join(out, "tmp"); os.makedirs(tdir, exist_ok=True); os.makedirs(tmp, exist_ok=True)
    closes = pd.to_datetime(od["T"].to_numpy(), unit="ns"); od = od.assign(day=closes.strftime("%Y%m%d"), hour=closes.hour)
    need = {(d, int(h)): frozenset(g["coin"]) for (d, h), g in od.groupby(["day", "hour"])}
    lo, hi = min(d for d, _ in need), max(d for d, _ in need)
    pre_of = {d: pre for pre, d in DL.days(lo, hi)}
    todo = sorted(k for k in need if k[0] in pre_of)
    p_log = os.path.join(out, "trades_progress.json")
    prog = json.load(open(p_log)) if os.path.exists(p_log) else {"files": {}, "bytes": 0}
    print(time.strftime("%H:%M:%S"), f"{len(need)} closes with orders, {len(todo)} in the archive listing, {len(prog['files'])} done", flush=True)
    todo = [k for k in todo if f"{k[0]}_{k[1]:02d}" not in prog["files"]]
    with cf.ProcessPoolExecutor(int(workers)) as pool:
        for i in range(0, len(todo), int(workers) * 6):
            if prog["bytes"] / 1e9 * DL.USD_GB >= float(usd_max):
                print(time.strftime("%H:%M:%S"), f"budget reached: {prog['bytes'] / 1e9:.1f} GB", flush=True); break
            batch = todo[i:i + int(workers) * 6]; t0 = time.time()
            res = list(pool.map(one_file, [pre_of[d] for d, _ in batch], [d for d, _ in batch], [h for _, h in batch], [need[k] for k in batch],
                                [tmp] * len(batch), [tdir] * len(batch)))
            for (d, h), (nb, nt) in zip(batch, res):
                prog["files"][f"{d}_{h:02d}"] = {"bytes": nb, "trades": nt}; prog["bytes"] += max(0, nb)
            json.dump(prog, open(p_log + ".tmp", "w")); os.replace(p_log + ".tmp", p_log)
            miss = [f"{d}_{h:02d}" for (d, h), (nb, _) in zip(batch, res) if nb < 0]
            print(time.strftime("%H:%M:%S"), batch[0][0], "..", batch[-1][0], f"{sum(max(0, nb) for nb, _ in res) / 1e6:.0f} MB, {sum(nt for _, nt in res)} trades, {time.time() - t0:.0f}s"
                  + (f", MISSING {miss}" if miss else "") + f" | total {prog['bytes'] / 1e9:.1f} GB = ${prog['bytes'] / 1e9 * DL.USD_GB:.2f}", flush=True)
    print("TRADES DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    for k in ("--workers", "--usd-max"):
        if k in a:
            i = a.index(k); kw[k[2:].replace("-", "_")] = float(a[i + 1]) if k == "--usd-max" else int(a[i + 1]); del a[i:i + 2]
    main(*a, **kw)
