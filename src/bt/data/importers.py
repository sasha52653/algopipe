"""One-off import of the research workspace's downloaded files into the store.

Hyperliquid's API keeps only its latest 5,000 bars per interval, so the history held by the research code is imported
rather than downloaded again. Files are the raw API / archive dumps; nothing is derived.
"""
from __future__ import annotations
import glob, json, os
import numpy as np, pandas as pd
from ..util import BAR_NS, norm_epoch_ns


def iso_ns(x) -> np.ndarray:
    """ISO strings -> int64 ns (pandas may parse to a coarser unit, so the unit is set explicitly)."""
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True, format="ISO8601")).as_unit("ns").asi8
from .store import Store


def hl_id(coin: str) -> str:
    return f"hl:hip3:{coin}" if ":" in coin else f"hl:perp:{coin}"


def import_hl_ctx_archive(store: Store, archive_dir: str, log=print, minute: int = 10, days: tuple | None = None) -> dict:
    """Hyperliquid S3 asset contexts (s3://hyperliquid-archive/asset_ctxs/<YYYYMMDD>.csv.lz4: 1-minute snapshots of every
    perp) into the asset_ctx table under source hyperliquid_s3: per coin and hour, the first snapshot at or after
    `minute` past the hour, the same hour's snapshot the live collector takes. days: (first, last) 'YYYYMMDD', inclusive."""
    import io, lz4.frame
    files = sorted(glob.glob(f"{archive_dir}/*.csv.lz4"))
    if days:
        files = [f for f in files if days[0] <= os.path.basename(f)[:8] <= days[1]]
    tot = {"files": 0, "added": 0, "conflicts": 0}; month, parts = None, []

    def flush():
        if parts:
            r = store.write("hyperliquid_s3", "asset_ctx", None, pd.concat(parts, ignore_index=True))
            tot["added"] += r["added"]; tot["conflicts"] += r["conflicts"]; log(f"hl asset contexts {month}: {r}")
        parts.clear()
    for f in files:
        m = os.path.basename(f)[:6]
        if m != month:
            flush(); month = m
        d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())))
        t = iso_ns(d["time"]); hour = t // 3600_000_000_000 * 3600_000_000_000
        d = d.assign(time=t, _h=hour)[t - hour >= minute * 60_000_000_000]
        d = d.sort_values("time", kind="stable").drop_duplicates(["_h", "coin"], keep="first")
        parts.append(pd.DataFrame({"time": d["time"].to_numpy(np.int64), "instrument": [hl_id(c) for c in d["coin"]],
                                   "mark": d["mark_px"], "oracle": d["oracle_px"], "mid": d["mid_px"], "premium": d["premium"],
                                   "funding": d["funding"], "open_interest": d["open_interest"], "day_volume_usd": d["day_ntl_vlm"],
                                   "impact_bid": d["impact_bid_px"], "impact_ask": d["impact_ask_px"]}))
        tot["files"] += 1
    flush()
    return tot


def import_hl_bars_archive(store: Store, archive_dir: str, bar: str = "4h", log=print, months: tuple | None = None,
                           min_share: float = 0.6, source: str = "hyperliquid_s3") -> dict:
    """Hyperliquid bars rebuilt from the S3 asset-context archive (1-minute snapshots of every perp, from May 2023),
    for the history before the API's candles. A bar labelled T covers snapshots in (T - bar, T]: open, high, low and
    close of the mark price (not traded prices, so ranges are a little narrower), and a volume proxy: the 24h traded
    dollar volume at the bar's last snapshot x bar / 24h, in coins (the archive has no per-bar volume, so this is the
    day's average pace). Bars with fewer than min_share of the snapshots the archive's cadence that day allows (one a
    minute; about every four minutes from late 2026) are left out. months: ('YYYYMM', 'YYYYMM')."""
    import io, lz4.frame
    from ..util import BAR_NS
    B = BAR_NS[bar]; per_day = 86400 * 10**9 / B; MIN = 60 * 10**9
    files = sorted(glob.glob(f"{archive_dir}/*.csv.lz4"))
    by_month: dict = {}
    for f in files:
        by_month.setdefault(os.path.basename(f)[:6], []).append(f)
    ms = sorted(m for m in by_month if not months or months[0] <= m <= months[1])
    tot = {"months": 0, "added": 0, "conflicts": 0}

    def load(f):
        d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())), usecols=["time", "coin", "mark_px", "day_ntl_vlm"])
        return d.assign(time=iso_ns(d["time"]))
    for m in ms:
        nxt = sorted(f for k, v in by_month.items() if k > m for f in v)[:1]    # the next day's first snapshots close the last bar
        d = pd.concat([load(f) for f in by_month[m]] + [load(f).pipe(lambda x: x[x["time"] <= x["time"].min()]) for f in nxt], ignore_index=True)
        d = d[np.isfinite(d["mark_px"]) & (d["mark_px"] > 0)]
        d["T"] = -(-d["time"].to_numpy(np.int64) // B) * B                      # (T - bar, T] -> T
        d = d.sort_values(["coin", "time"], kind="stable")
        g = d.groupby(["coin", "T"], sort=False)
        o = g.agg(open=("mark_px", "first"), high=("mark_px", "max"), low=("mark_px", "min"), close=("mark_px", "last"),
                  dvol=("day_ntl_vlm", "last"), n=("time", "size")).reset_index()
        ts = np.sort(d["time"].to_numpy(np.int64)); ts = ts[np.r_[True, np.diff(ts) > 0]]   # the archive's snapshot times
        ds = np.diff(ts)
        day_of = ts[1:] // (86400 * 10**9)                                 # its cadence per day (1 minute, later about 4): median step
        step = pd.Series(ds).groupby(day_of).median().reindex(o["T"].to_numpy(np.int64) // (86400 * 10**9), method="nearest").to_numpy() if len(ds) else MIN
        o = o[(o["n"] >= min_share * B / np.maximum(step, MIN)) & (o["dvol"] > 0)]   # (the archive keeps quoting delisted coins with no volume)
        if len(o):                                                          # a bar belongs to the month its span ends in: (T - 1 ns)
            o = o[pd.to_datetime(o["T"] - 1, utc=True).dt.strftime("%Y%m") == m]
        out = pd.DataFrame({"time": o["T"].to_numpy(np.int64), "instrument": [hl_id(c) for c in o["coin"]],
                            "open": o["open"], "high": o["high"], "low": o["low"], "close": o["close"],
                            "volume": (o["dvol"] / per_day / o["close"]).to_numpy(), "quote_volume": np.nan, "taker_buy_volume": np.nan,
                            "trades": np.nan, "avail_time": o["T"].to_numpy(np.int64)})
        if len(out):
            r = store.write(source, "bars", bar, out)
            tot["added"] += r["added"]; tot["conflicts"] += r["conflicts"]; log(f"hl rebuilt {bar} bars {m}: {r}")
        tot["months"] += 1
    return tot


def import_hl(store: Store, data_dir: str, log=print) -> dict:
    tot = {"bars": 0, "funding": 0}
    for bar in ("4h", "1h"):
        parts = []
        for p in sorted(glob.glob(f"{data_dir}/candles_{bar}/*.json")):
            coin = os.path.basename(p)[:-5].replace("__", ":"); c = json.load(open(p))
            if not c:
                continue
            df = pd.DataFrame(c)
            parts.append(pd.DataFrame({"time": df["t"].astype("int64").to_numpy() * 10**6 + BAR_NS[bar], "instrument": hl_id(coin),
                                       "open": df["o"].astype(float), "high": df["h"].astype(float), "low": df["l"].astype(float),
                                       "close": df["c"].astype(float), "volume": df["v"].astype(float), "trades": df["n"].astype(float)}))
        if parts:
            d = pd.concat(parts, ignore_index=True)
            d = d[d["time"] < d["time"].max()]          # the newest bar was still open when the files were downloaded
            r = store.write("hyperliquid_api", "bars", bar, d); tot["bars"] += r["added"]; log(f"hl bars {bar}: {r}")
    parts = []
    for p in sorted(glob.glob(f"{data_dir}/funding/*.json")):
        coin = os.path.basename(p)[:-5].replace("__", ":"); rows = json.load(open(p))
        if not rows:
            continue
        a = np.array(rows, dtype=float)
        t = (a[:, 0].astype(np.int64) // 3600000 * 3600000) * 10**6                 # HL settles on the hour; stamps are a few ms late
        parts.append(pd.DataFrame({"time": t, "instrument": hl_id(coin), "rate": a[:, 1]}))
    if parts:
        d = pd.concat(parts, ignore_index=True).groupby(["time", "instrument"], as_index=False)["rate"].sum()
        r = store.write("hyperliquid_api", "funding", None, d); tot["funding"] += r["added"]; log(f"hl funding: {r}")
    return tot


def import_binance(store: Store, bhist_dir: str, log=print, chunk: int = 60) -> dict:
    tot = {"bars": 0, "funding": 0, "spot": 0, "premium": 0}
    files = sorted(glob.glob(f"{bhist_dir}/klines/*.csv"))
    for i in range(0, len(files), chunk):
        parts = []
        for p in files[i:i + chunk]:
            s = os.path.basename(p)[:-4]; df = pd.read_csv(p)
            t = iso_ns(df["t"])
            parts.append(pd.DataFrame({"time": t, "instrument": f"binance:perp:{s}", "open": df["open"], "high": df["high"], "low": df["low"], "close": df["close"],
                                       "volume": df["volume"], "quote_volume": df["quote_volume"], "taker_buy_volume": df["taker_buy_volume"], "trades": df["count"]}))
        r = store.write("binance_archive", "bars", "4h", pd.concat(parts, ignore_index=True)); tot["bars"] += r["added"]; log(f"binance bars {i + len(parts)}/{len(files)}: {r}")
    parts = []
    syms = sorted({os.path.basename(p)[:-4] for d in ("funding", "funding_late") for p in glob.glob(f"{bhist_dir}/{d}/*.csv")})
    for s in syms:
        ps = [p for p in (f"{bhist_dir}/funding/{s}.csv", f"{bhist_dir}/funding_late/{s}.csv") if os.path.exists(p)]
        df = pd.concat([pd.read_csv(p) for p in ps]).drop_duplicates("calc_time")
        t = pd.to_numeric(df["calc_time"], errors="coerce").to_numpy(); r_ = pd.to_numeric(df["rate"], errors="coerce").to_numpy()
        ok = np.isfinite(t) & np.isfinite(r_)
        parts.append(pd.DataFrame({"time": norm_epoch_ns(t[ok]), "instrument": f"binance:perp:{s}", "rate": r_[ok]}))
    if parts:
        r = store.write("binance_archive", "funding", None, pd.concat(parts, ignore_index=True)); tot["funding"] += r["added"]; log(f"binance funding: {r}")
    for sub, table, cols in (("spot", "spot", {"s_c": "close", "s_qv": "quote_volume", "s_tbq": "taker_buy_quote"}), ("prem", "premium", {"p_o": "open", "p_h": "high", "p_l": "low", "p_c": "close"})):
        parts = []
        for p in sorted(glob.glob(f"{bhist_dir}/{sub}/*.csv")):
            if os.path.getsize(p) < 100:
                continue
            s = os.path.basename(p)[:-4]; df = pd.read_csv(p, index_col=0)
            t = iso_ns(df.index)
            if table == "spot":
                sym = str(df["spot_symbol"].iloc[0]) if "spot_symbol" in df else s
                d = pd.DataFrame({"time": t, "instrument": f"binance:spot:{sym}", "close": df["s_c"].to_numpy(), "quote_volume": df["s_qv"].to_numpy()})
                d["taker_buy_volume"] = df["s_tbq"].to_numpy() / df["s_c"].to_numpy()          # stored in base units like the other tables
                d["volume"] = df["s_qv"].to_numpy() / df["s_c"].to_numpy()
            else:
                d = pd.DataFrame({"time": t, "instrument": f"binance:perp:{s}", "open": df["p_o"].to_numpy(), "high": df["p_h"].to_numpy(), "low": df["p_l"].to_numpy(), "close": df["p_c"].to_numpy()})
            parts.append(d)
        if parts:
            r = store.write("binance_archive", table, "4h", pd.concat(parts, ignore_index=True)); tot[table] += r["added"]; log(f"binance {table}: {r}")
    return tot


def import_symbol_map(store: Store, map_json: str) -> int:
    """HL coin -> Binance perp symbol (research data/bnc/map.json) as the first rows of the symbols table."""
    m = json.load(open(map_json)); rows = []
    for coin, v in sorted(m.items()):
        sym = v["symbol"] if isinstance(v, dict) and v else (v if isinstance(v, str) else None)
        if not sym:
            continue
        mult = 1000.0 if coin.startswith("k") and sym.startswith("1000") else 1.0
        asset = coin[1:] if mult == 1000.0 else coin
        rows.append({"asset": asset, "instrument": hl_id(coin), "multiplier": mult})
        rows.append({"asset": asset, "instrument": f"binance:perp:{sym}", "multiplier": mult})
    d = os.path.join(store.root, "meta"); os.makedirs(d, exist_ok=True)
    pd.DataFrame(rows).drop_duplicates().sort_values(["asset", "instrument"]).to_csv(os.path.join(d, "symbols.csv"), index=False)
    return len(rows)


UNLOCK_INSIDER = {"insiders", "privateSale"}
UNLOCK_OTHER = {"ecosystem", "airdrop", "publicSale", "community", "farming", "staking", "liquidity", "noncirculating"}


def import_unlocks(store: Store, src_dir: str, log=print, source: str = "defillama") -> dict:
    """Scheduled token unlocks from DefiLlama's public datasets (downloaded by scripts/fetch_unlocks.sh into src_dir:
    emissionsIndex as index.json, CoinGecko's coin list as cglist.json, emissions/<slug> as sched_<slug>.json) into the
    unlocks table, by asset symbol: one row per asset, day and kind (insider: insiders and private sale; other: the rest),
    with tokens and their size against the supply unlocked by the day before. Only scheduled cliffs (not linear vesting).
    A symbol two listed projects share is left out (the coins could not be told apart).

    Caveat: the schedules are today's documentation of each project; a schedule revised later shows its final version,
    so history may hold unlocks that were announced, or resized, only after the fact."""
    import collections
    idx = json.load(open(os.path.join(src_dir, "index.json")))["data"]
    cg = {c["id"]: str(c["symbol"]).upper() for c in json.load(open(os.path.join(src_dir, "cglist.json")))}
    sym = lambda e: cg.get(e.get("gecko_id") or "") or str(((e.get("tokenPrice") or [{}])[0]).get("symbol") or "").upper() or None
    owners = collections.defaultdict(set)
    for e in idx:
        s = sym(e)
        if s:
            owners[s].add(e.get("protocolSlug"))
    rows, skip = [], collections.Counter()
    for e in idx:
        s = sym(e)
        if not s:
            skip["no symbol"] += 1; continue
        if not e.get("protocolSlug"):
            skip["no slug"] += 1; continue
        if len(owners[s]) > 1:
            skip["symbol shared"] += 1; continue
        evs = [ev for ev in e.get("events") or [] if ev.get("unlockType") == "cliff" and ev.get("kind", "scheduled") == "scheduled"
               and ev.get("category") in UNLOCK_INSIDER | UNLOCK_OTHER]
        if not evs:
            continue
        p = os.path.join(src_dir, f"sched_{e['protocolSlug']}.json")
        try:
            sd = json.load(open(p))["documentedData"]["data"]
        except Exception:                                                     # noqa: BLE001 - not downloaded or no schedule
            skip["no schedule"] += 1; continue
        cum = collections.defaultdict(float)
        for lab in sd:
            for r in lab.get("data") or []:
                cum[int(r["timestamp"]) // 86400] += float(r.get("unlocked") or 0)
        days = sorted(cum)
        by = collections.defaultdict(lambda: {"insider": 0.0, "other": 0.0})
        for ev in evs:
            by[int(ev["timestamp"]) // 86400]["insider" if ev["category"] in UNLOCK_INSIDER else "other"] += float(sum(ev.get("noOfTokens") or [0]))
        for d, v in by.items():
            prev = [x for x in days if x < d]
            before = cum[prev[-1]] if prev else 0.0
            if before <= 0:
                skip["no supply before"] += 1; continue
            for kind, n in v.items():
                if n > 0:
                    rows.append({"time": d * 86400 * 10**9, "instrument": s, "kind": kind, "tokens": n, "supply_before": before, "size": n / before})
    df = pd.DataFrame(rows)
    r = store.write(source, "unlocks", None, df) if len(df) else {"added": 0, "conflicts": 0, "files": 0}
    log(f"unlocks: {len(df)} rows for {df['instrument'].nunique() if len(df) else 0} assets; skipped {dict(skip)}; {r}")
    return dict(r, rows=len(df), skipped=dict(skip))
