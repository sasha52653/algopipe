"""Hyperliquid's stock, index and commodity perps (the `xyz` builder-deployed venue) and their underlyings.

Public sources, no key: Hyperliquid's API for each perp's 1h candles and hourly funding since listing, and Yahoo's
chart API for the underlying's daily open/high/low/close over 20 years. Markets: those trading over $1M a day now.
OUT/perp/<name>.parquet (t, o, h, l, c, v), OUT/funding/<name>.parquet (t, rate, premium), OUT/cash/<name>.parquet
(date, open, high, low, close, volume), OUT/markets.json.
Usage: fetch.py OUT"""
import json, os, sys, time, urllib.parse, urllib.request
import pandas as pd

API = "https://api.hyperliquid.xyz/info"; H = 3600 * 1000
YH = {"XYZ100": "^NDX", "SP500": "^GSPC", "GOLD": "GC=F", "SILVER": "SI=F", "CL": "CL=F", "BRENTOIL": "BZ=F", "COPPER": "HG=F", "NATGAS": "NG=F", "PLATINUM": "PL=F",
      "PALLADIUM": "PA=F", "JP225": "^N225", "KR200": "^KS200", "DXY": "DX-Y.NYB", "EUR": "EURUSD=X", "JPY": "JPY=X", "RUSSELL2000": "^RUT", "US30": "^DJI", "XYZ": None}


def post(body, tries=6):
    for k in range(tries):
        try:
            r = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=30))
        except Exception:                                                     # noqa: BLE001
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"gave up: {body}")


def yahoo(sym):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range=20y&interval=1d"
    for k in range(4):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            d = pd.DataFrame({"t": j["timestamp"], "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"], "volume": q["volume"]}).dropna(subset=["open", "close"])
            d["date"] = pd.to_datetime(d["t"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
            return d, {"exchange": j["meta"].get("fullExchangeName"), "tz": j["meta"].get("exchangeTimezoneName"), "type": j["meta"].get("instrumentType")}
        except Exception:                                                     # noqa: BLE001
            time.sleep(2 * (k + 1))
    return None, None


def main(out):
    for s in ("perp", "funding", "cash"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    meta, ctx = post({"type": "metaAndAssetCtxs", "dex": "xyz"})
    mk = sorted([(float(c.get("dayNtlVlm") or 0), u["name"]) for u, c in zip(meta["universe"], ctx) if not u.get("isDelisted")], reverse=True)
    mk = [(v, n) for v, n in mk if v >= 1e6]; now = int(time.time() * 1000); info = {}
    for v, name in mk:
        short = name.split(":")[1]; rows, end = [], now
        while True:                                                           # 1h candles, newest page first (5000 a call)
            c = post({"type": "candleSnapshot", "req": {"coin": name, "interval": "1h", "startTime": end - 5000 * H, "endTime": end}})
            if not c:
                break
            rows += c; first = min(x["t"] for x in c)
            if len(c) < 4990 or first >= end:
                break
            end = first - 1; time.sleep(0.3)
        p = pd.DataFrame([{"t": x["t"], "o": float(x["o"]), "h": float(x["h"]), "l": float(x["l"]), "c": float(x["c"]), "v": float(x["v"])} for x in rows]).drop_duplicates("t").sort_values("t")
        p.to_parquet(os.path.join(out, "perp", short + ".parquet"))
        fr, st = [], int(p["t"].min())
        while st < now:                                                       # hourly funding, 500 a call
            f = post({"type": "fundingHistory", "coin": name, "startTime": st})
            if not f:
                break
            fr += f; last = max(x["time"] for x in f)
            if len(f) < 500 or last <= st:
                break
            st = last + 1; time.sleep(0.2)
        fd = pd.DataFrame([{"t": x["time"], "rate": float(x["fundingRate"]), "premium": float(x["premium"])} for x in fr]).drop_duplicates("t") if fr else pd.DataFrame(columns=["t", "rate", "premium"])
        fd.to_parquet(os.path.join(out, "funding", short + ".parquet"))
        sym = YH.get(short, short); cash, cm = yahoo(sym) if sym else (None, None)
        if cash is not None:
            cash.to_parquet(os.path.join(out, "cash", short + ".parquet"))
        info[short] = {"volume_usd_day": round(v), "perp_from": str(pd.Timestamp(int(p["t"].min()), unit="ms"))[:10], "perp_bars": len(p), "funding_rows": len(fd),
                       "yahoo": sym, "cash_days": None if cash is None else len(cash), "cash_from": None if cash is None else cash["date"].iloc[0], **(cm or {})}
        print(short, info[short], flush=True)
        json.dump(info, open(os.path.join(out, "markets.json"), "w"), indent=1)
    print("DONE", len(info), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
