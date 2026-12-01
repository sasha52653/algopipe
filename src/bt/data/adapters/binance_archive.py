"""Binance public archive (data.binance.vision): monthly files of perp and spot bars, funding and premium index."""
from __future__ import annotations
import concurrent.futures as cf, io, re, zipfile
import numpy as np, pandas as pd
from ...util import BAR_NS, norm_epoch_ns
from ..store import Store
from .http import get_bytes

SOURCE = "binance_archive"
BASE = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
ROOT = {"perp": "data/futures/um/monthly/klines", "spot": "data/spot/monthly/klines", "premium": "data/futures/um/monthly/premiumIndexKlines",
        "funding": "data/futures/um/monthly/fundingRate"}


def s3_list(prefix: str, delimiter: str = "/") -> tuple[list[str], list[str]]:
    """Keys and common prefixes under an archive prefix (paginated)."""
    keys, pres, marker = [], [], ""
    while True:
        x = get_bytes(f"{S3}?prefix={prefix}&delimiter={delimiter}" + (f"&marker={marker}" if marker else "")).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x); pres += re.findall(r"<Prefix>([^<]+)</Prefix>", x)[1:]
        if "<IsTruncated>true</IsTruncated>" not in x:
            return keys, pres
        marker = re.findall(r"<NextMarker>([^<]+)</NextMarker>", x)[-1] if "<NextMarker>" in x else keys[-1]


def list_symbols(kind: str = "perp", quote: str = "USDT") -> list[str]:
    _, pres = s3_list(ROOT[kind] + "/")
    return sorted(s for s in (p.rstrip("/").split("/")[-1] for p in pres) if s.endswith(quote))


def _csv(b: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(b)); df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
    return df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)        # older files have no header, newer ones do


def klines(kind: str, symbol: str, bar: str, month: str) -> pd.DataFrame:
    """kind: perp | spot | premium. Columns follow the store's bars table."""
    b = get_bytes(f"{BASE}/{ROOT[kind]}/{symbol}/{bar}/{symbol}-{bar}-{month}.zip")
    if b is None:
        return pd.DataFrame()
    d = _csv(b); t = norm_epoch_ns(d[0].to_numpy()) + BAR_NS[bar]              # bar close time
    inst = f"binance:{'spot' if kind == 'spot' else 'perp'}:{symbol}"
    out = pd.DataFrame({"time": t, "instrument": inst, "open": d[1].to_numpy(), "high": d[2].to_numpy(), "low": d[3].to_numpy(), "close": d[4].to_numpy()})
    if kind != "premium":
        out["volume"], out["quote_volume"], out["trades"], out["taker_buy_volume"] = d[5].to_numpy(), d[7].to_numpy(), d[8].to_numpy(), d[9].to_numpy()
    return out


def klines_daily(kind: str, symbol: str, bar: str, date: str) -> pd.DataFrame:
    """One day's file (published the next day, before the month's file): same columns as klines()."""
    sub = {"perp": "futures/um", "spot": "spot", "premium": "futures/um"}[kind]; what = "premiumIndexKlines" if kind == "premium" else "klines"
    b = get_bytes(f"{BASE}/data/{sub}/daily/{what}/{symbol}/{bar}/{symbol}-{bar}-{date}.zip")
    if b is None:
        return pd.DataFrame()
    d = _csv(b); t = norm_epoch_ns(d[0].to_numpy()) + BAR_NS[bar]
    out = pd.DataFrame({"time": t, "instrument": f"binance:{'spot' if kind == 'spot' else 'perp'}:{symbol}", "open": d[1].to_numpy(), "high": d[2].to_numpy(),
                        "low": d[3].to_numpy(), "close": d[4].to_numpy()})
    if kind != "premium":
        out["volume"], out["quote_volume"], out["trades"], out["taker_buy_volume"] = d[5].to_numpy(), d[7].to_numpy(), d[8].to_numpy(), d[9].to_numpy()
    return out


def minutes(symbol: str, date: str) -> pd.DataFrame:
    """A perp's 1-minute bars of one UTC day (empty if the archive has no file for that day)."""
    return klines_daily("perp", symbol, "1m", date)


def funding(symbol: str, month: str) -> pd.DataFrame:
    b = get_bytes(f"{BASE}/{ROOT['funding']}/{symbol}/{symbol}-fundingRate-{month}.zip")
    if b is None:
        return pd.DataFrame()
    d = _csv(b)
    return pd.DataFrame({"time": norm_epoch_ns(d[0].to_numpy()), "instrument": f"binance:perp:{symbol}", "rate": d[2].to_numpy()})


def sync(store: Store, tables: list[str], bar: str, symbols: list[str], months: list[str], workers: int = 16, log=print) -> dict:
    """tables: any of bars (perp), spot, premium, funding. Downloads symbols x months; the store ignores rows it already has."""
    res = {}
    jobs = {"bars": lambda s, m: klines("perp", s, bar, m), "spot": lambda s, m: klines("spot", s, bar, m),
            "premium": lambda s, m: klines("premium", s, bar, m), "funding": lambda s, m: funding(s, m)}
    for tb in tables:
        tot = {"added": 0, "conflicts": 0, "files": 0}
        for m in months:
            with cf.ThreadPoolExecutor(workers) as ex:
                parts = [d for d in ex.map(lambda s: jobs[tb](s, m), symbols) if len(d)]
            if parts:
                r = store.write(SOURCE, tb, None if tb == "funding" else bar, pd.concat(parts, ignore_index=True))
                tot = {k: tot[k] + r[k] for k in tot}
            log(f"binance {tb} {m}: {len(parts)} symbols")
        res[tb] = tot
    return res
