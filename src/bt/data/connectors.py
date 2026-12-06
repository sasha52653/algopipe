"""Vetted data connectors: download a source, aggregate it into a store table, report what it cost. The research
council requests them by name (pilot.data_requests); each one is code reviewed by a person, not written by a model.

  binance_positioning  data.binance.vision daily metrics (free): open interest, long/short ratios, taker ratio
  hl_fills             s3://hl-mainnet-node-data node fills (requester pays, from 2025-05-25): taker flow by direction
                       and liquidations by side, per coin and hour

Each connector: describe() for prompts, estimate(args) -> {"usd", "gb", "note"}, run(store, args, log, stop) -> counts.
run() is resumable: it skips what the store already holds (a progress file per connector in the store's meta)."""
from __future__ import annotations
import concurrent.futures as cf, io, json, os, re, subprocess, time, urllib.parse, urllib.request, zipfile
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from .store import Store

DAY_NS, HOUR_NS = 86400 * 10**9, 3600 * 10**9
S3_EGRESS_USD_GB = 0.09


MIN_FREE_GB = 2.0


def disk_ok(path: str) -> bool:
    import shutil
    return shutil.disk_usage(path).free / 1e9 >= MIN_FREE_GB


def _progress(store: Store, name: str) -> tuple[str, dict]:
    p = os.path.join(store.root, "meta", f"connector_{name}.json"); os.makedirs(os.path.dirname(p), exist_ok=True)
    return p, (json.load(open(p)) if os.path.exists(p) else {})


def _save_progress(p: str, d: dict):
    json.dump(d, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)


# ------------------------------------------------------------------------------------------------- Binance positioning
class BinancePositioning:
    name, table, source, venue = "binance_positioning", "positioning", "binance_vision", "binance"
    BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    FILES = "https://data.binance.vision/"
    PREFIX = "data/futures/um/daily/metrics/"
    features = ("ls_ratio", "ls_chg", "taker_ls")
    coverage = "Binance USDT perps, from September 2020 (each coin from its listing), hourly"

    def describe(self) -> str:
        return ("binance_positioning: Binance USDT-perp positioning, one snapshot an hour from 5-minute data (free archive, "
                f"{self.coverage}): open interest, the long/short ratio of all accounts, of the top 20% of traders by accounts "
                "and by positions, and the taker buy/sell volume ratio. Features: ls_ratio(kind), ls_chg(bars, kind), taker_ls(bars). "
                "Binance data (1d and Binance 4h); not on Hyperliquid panels.")

    def _list(self, prefix: str, delimiter: bool = False) -> list:
        out, marker = [], ""
        while True:
            q = f"{self.BUCKET}?prefix={urllib.parse.quote(prefix)}" + ("&delimiter=/" if delimiter else "") + (f"&marker={urllib.parse.quote(marker)}" if marker else "")
            x = ET.fromstring(urllib.request.urlopen(q, timeout=60).read())
            ns = {"s": x.tag.split("}")[0].strip("{")}
            if delimiter:
                out += [e.text for e in x.findall("s:CommonPrefixes/s:Prefix", ns)]
            out += [(e.find("s:Key", ns).text, int(e.find("s:Size", ns).text)) for e in x.findall("s:Contents", ns)]
            if x.find("s:IsTruncated", ns).text != "true":
                return out
            nm = x.find("s:NextMarker", ns)
            marker = nm.text if nm is not None else (out[-1] if isinstance(out[-1], str) else out[-1][0])

    def symbols(self, args: dict) -> list[str]:
        syms = [p.rstrip("/").split("/")[-1] for p in self._list(self.PREFIX, delimiter=True) if isinstance(p, str)]
        want = args.get("symbols")
        return [s for s in syms if s.endswith("USDT") and (not want or s in want)]

    def files(self, sym: str, args: dict) -> list:
        lo, hi = args.get("from", "2020-09-01"), args.get("to", "2100-01-01")
        out = []
        for k, sz in self._list(f"{self.PREFIX}{sym}/"):
            m = re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", k)
            if m and lo <= m.group(1) < hi:
                out.append((k, sz, m.group(1)))
        return out

    def estimate(self, args: dict) -> dict:
        n = len(args.get("symbols") or []) or 400
        return {"usd": 0.0, "gb": round(n * 1800 * 12e3 / 1e9, 2), "note": f"free archive; about {n * 1800:,} daily files, a few hours"}

    @staticmethod
    def parse(raw: bytes, sym: str) -> pd.DataFrame:
        z = zipfile.ZipFile(io.BytesIO(raw)); d = pd.read_csv(z.open(z.namelist()[0]))
        if "create_time" not in d.columns or not len(d):
            return pd.DataFrame()
        t = pd.DatetimeIndex(pd.to_datetime(d["create_time"], utc=True)).as_unit("ns").asi8
        d = d.assign(time=t)[(t % HOUR_NS) == 55 * 60 * 10**9]                  # the snapshot at minute 55 of each hour
        return pd.DataFrame({"time": d["time"].to_numpy(np.int64), "instrument": f"binance:perp:{sym}",
                             "oi": pd.to_numeric(d["sum_open_interest"], errors="coerce"), "oi_usd": pd.to_numeric(d["sum_open_interest_value"], errors="coerce"),
                             "top_ls_accounts": pd.to_numeric(d["count_toptrader_long_short_ratio"], errors="coerce"),
                             "top_ls_positions": pd.to_numeric(d["sum_toptrader_long_short_ratio"], errors="coerce"),
                             "ls_accounts": pd.to_numeric(d["count_long_short_ratio"], errors="coerce"),
                             "taker_ls_ratio": pd.to_numeric(d["sum_taker_long_short_vol_ratio"], errors="coerce")})

    def get(self, key: str) -> bytes:
        for k in range(4):
            try:
                return urllib.request.urlopen(self.FILES + urllib.parse.quote(key), timeout=60).read()   # some symbols are not ASCII
            except Exception:                                                   # noqa: BLE001
                time.sleep(2 + 4 * k)
        raise RuntimeError(f"could not download {key}")

    def run(self, store: Store, args: dict, log=print, stop=lambda: False) -> dict:
        """Several coins at a time (listing a coin's files is the slow part), each coin's days downloaded in parallel;
        store writes and the progress file under one lock. A coin already done to within three days of `to` is skipped
        without listing."""
        import threading
        p, prog = _progress(store, self.name); done = prog.setdefault("done", {})
        tot = {"files": 0, "rows": 0, "bytes": 0, "symbols": 0}; lock = threading.Lock()
        streams = int(args.get("streams", 8)); per = max(2, int(args.get("threads", 32)) // streams)
        last = (pd.Timestamp(args.get("to", "2100-01-01")) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")

        def one(sym):
            if stop() or not disk_ok(store.root) or done.get(sym, "") >= last:
                return
            todo = [f for f in self.files(sym, args) if f[2] > done.get(sym, "")]
            if not todo:
                return
            with cf.ThreadPoolExecutor(per) as pool:
                parts = [self.parse(b, sym) for b in pool.map(lambda f: self.get(f[0]), todo)]
            df = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else pd.DataFrame()
            with lock:
                if len(df):
                    store.write(self.source, self.table, None, df)
                done[sym] = max(f[2] for f in todo); _save_progress(p, prog)
                tot["files"] += len(todo); tot["rows"] += len(df); tot["bytes"] += sum(f[1] for f in todo); tot["symbols"] += 1
                log(f"positioning {sym}: {len(todo)} days, {len(df)} rows")
        with cf.ThreadPoolExecutor(streams) as outer:
            list(outer.map(one, self.symbols(args)))
        if stop() or not disk_ok(store.root):
            tot["stopped"] = "stop requested" if stop() else f"less than {MIN_FREE_GB} GB of disk free"
        return dict(tot, usd=0.0)


# ------------------------------------------------------------------------------------------------- Hyperliquid fills
DIRS = {"Open Long": "tk_open_long", "Open Short": "tk_open_short", "Close Long": "tk_close_long", "Close Short": "tk_close_short"}


def aggregate_fills(lines, hour_end_ns: int | None = None) -> pd.DataFrame:
    """Fills (old format: one [user, fill] per line; by-block format: {"events": [[user, fill], ...]} per line) -> per
    perp coin and hour end: taker notional by direction and liquidated notional by the liquidated side. hour_end_ns: stamp
    every fill with the file's hour end (a file holds one hour of blocks; a fill a few ms before the hour stays in it)."""
    acc = {}
    for line in lines:
        if not line:
            continue
        o = json.loads(line)
        evs = o["events"] if isinstance(o, dict) else [o]
        for user, f in evs:
            c = f.get("coin", "")
            if c.startswith("@") or "/" in c or ":" in c:                     # spot pairs and builder-deployed markets
                continue
            h = hour_end_ns if hour_end_ns is not None else -(-int(f["time"]) * 10**6 // HOUR_NS) * HOUR_NS
            a = acc.get((c, h))
            if a is None:
                a = acc[(c, h)] = dict.fromkeys(("tk_open_long", "tk_open_short", "tk_close_long", "tk_close_short", "liq_long", "liq_short", "n_liq", "fills"), 0.0)
            a["fills"] += 1
            usd = float(f["px"]) * float(f["sz"]); d = f.get("dir")
            lq = f.get("liquidation")
            if lq and lq.get("liquidatedUser") == user:
                if d == "Close Long":
                    a["liq_long"] += usd; a["n_liq"] += 1
                elif d == "Close Short":
                    a["liq_short"] += usd; a["n_liq"] += 1
            if f.get("crossed") and d in DIRS:
                a[DIRS[d]] += usd
    if not acc:
        return pd.DataFrame()
    rows = [{"time": h, "instrument": f"hl:perp:{c}", **v} for (c, h), v in acc.items()]
    return pd.DataFrame(rows)


def _fills_hour(bucket: str, pre: str, day: str, hour: int, tmp: str) -> tuple[pd.DataFrame, int]:
    """One hour file: download, aggregate, delete (a worker process: JSON parsing needs its own core)."""
    import lz4.frame
    f = os.path.join(tmp, f"{day}_{hour}.lz4")
    r = subprocess.run(["aws", "s3", "cp", "--quiet", f"{bucket}/{pre}/{day}/{hour}.lz4", f, "--request-payer", "requester"],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not os.path.exists(f):
        return pd.DataFrame(), 0
    n = os.path.getsize(f)
    try:
        end = int(pd.Timestamp(day, tz="UTC").value) + (hour + 1) * HOUR_NS
        with lz4.frame.open(f, "rt") as fh:
            return aggregate_fills((x.rstrip("\n") for x in fh), end), n
    finally:
        os.remove(f)


class HyperliquidFills:
    name, table, source, venue = "hl_fills", "hl_flow", "hyperliquid_node", "hyperliquid"
    BUCKET = "s3://hl-mainnet-node-data"
    PARTS = (("node_fills/hourly", "20250525", "20250727"), ("node_fills_by_block/hourly", "20250727", "29991231"))
    features = ("liq", "open_flow", "close_flow")
    coverage = "Hyperliquid perps from 2025-05-25, hourly"

    def describe(self) -> str:
        return ("hl_fills: every Hyperliquid fill aggregated per coin and hour (requester-pays node archive, "
                f"{self.coverage}): taker notional opening and closing longs and shorts, and liquidated notional by the side "
                "liquidated. Features: liq(bars, side), open_flow(bars), close_flow(bars). Hyperliquid 4h only; starts mid-2025, so "
                "a thesis on it has about seven months of development data.")

    def _aws(self, *a, text=True):
        return subprocess.run(["aws", "s3", *a, "--request-payer", "requester"], capture_output=True, text=text, timeout=900)

    def hours(self, args: dict) -> list[tuple[str, str]]:
        """(s3 key prefix, 'YYYYMMDD') per day in range; each day holds files 0..23."""
        lo, hi = args.get("from", "20250525"), args.get("to", time.strftime("%Y%m%d", time.gmtime(time.time() - 2 * 86400)))
        out = []
        for pre, a, b in self.PARTS:
            r = self._aws("ls", f"{self.BUCKET}/{pre}/")
            for d in re.findall(r"PRE (\d{8})/", r.stdout):
                if a <= d < b and lo <= d <= hi:
                    out.append((pre, d))
        return out

    def estimate(self, args: dict) -> dict:
        days = self.hours(args); gb = 0.0
        sample = days[:: max(1, len(days) // 12)]
        for pre, d in sample:
            r = self._aws("ls", "--summarize", "--recursive", f"{self.BUCKET}/{pre}/{d}/")
            m = re.search(r"Total Size: (\d+)", r.stdout)
            gb += int(m.group(1)) / 1e9 if m else 0.0
        gb = gb / max(1, len(sample)) * len(days)
        return {"usd": round(gb * S3_EGRESS_USD_GB, 2), "gb": round(gb, 1),
                "note": f"{len(days)} days, streamed hour by hour (little disk); about {gb * S3_EGRESS_USD_GB:.0f} USD of S3 egress"}

    def one(self, pre: str, day: str, hour: int, tmp: str) -> tuple[pd.DataFrame, int]:
        return _fills_hour(self.BUCKET, pre, day, hour, tmp)

    def run(self, store: Store, args: dict, log=print, stop=lambda: False) -> dict:
        p, prog = _progress(store, self.name); done = set(prog.setdefault("days", []))
        tmp = os.path.expanduser(args.get("tmp", "~/hl-fills-tmp")); os.makedirs(tmp, exist_ok=True)
        tot = {"days": 0, "rows": 0, "bytes": 0}
        budget = float(args.get("usd_max", 1e9))
        with cf.ProcessPoolExecutor(int(args.get("workers", 4))) as pool:
            for pre, d in self.hours(args):
                if stop() or tot["bytes"] / 1e9 * S3_EGRESS_USD_GB >= budget or not disk_ok(store.root):
                    tot["stopped"] = ("stop requested" if stop() else "budget reached" if tot["bytes"] / 1e9 * S3_EGRESS_USD_GB >= budget
                                      else f"less than {MIN_FREE_GB} GB of disk free"); break
                if d in done:
                    continue
                res = list(pool.map(_fills_hour, [self.BUCKET] * 24, [pre] * 24, [d] * 24, range(24), [tmp] * 24))
                df = pd.concat([x for x, _ in res if len(x)], ignore_index=True) if any(len(x) for x, _ in res) else pd.DataFrame()
                if len(df):
                    df = df.groupby(["time", "instrument"], as_index=False).sum()  # an hour's fills split over two files
                    store.write(self.source, self.table, None, df)
                done.add(d); prog["days"] = sorted(done); _save_progress(p, prog)
                nb = sum(n for _, n in res); tot["days"] += 1; tot["rows"] += len(df); tot["bytes"] += nb
                log(f"hl fills {d}: {len(df)} rows, {nb / 1e6:.0f} MB")
        return dict(tot, usd=round(tot["bytes"] / 1e9 * S3_EGRESS_USD_GB, 2))


CONNECTORS = {c.name: c for c in (BinancePositioning(), HyperliquidFills())}


if __name__ == "__main__":                                                     # python -m bt.data.connectors STORE NAME '{"from": ...}'
    import sys
    st, name = Store(os.path.expanduser(sys.argv[1])), sys.argv[2]
    args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    c = CONNECTORS[name]
    if "--estimate" in sys.argv:
        print(json.dumps(c.estimate(args)))
    else:
        print(json.dumps(c.run(st, args, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))))
