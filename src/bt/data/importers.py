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
