"""Point-in-time text for model C: exchange announcements (Binance, Bybit, OKX, Upbit, from their own APIs) and public Telegram
channels (read through Telegram's public web preview, t.me/s/<channel>), stored with the time each item was published by the
platform and, for items the live collector saw, the time we first saw it.

Layout under OUT (default ~/algopipe-research/text):
  raw/<source>.jsonl     one item per line, append-only: source, id, published_ms, first_seen_ms (None if backfilled), fetched_ms,
                         title, text, url, edited, views, extra
  items.parquet          all sources, deduplicated (a live sighting wins), with coin tags, a rough kind and time_ok
  universe.json          tickers used for tagging (Hyperliquid and Binance perps, live and from the research price panels)
  code/                  the copy cron runs (updated deliberately, like the paper checkout); code/COMMIT names its commit
Commands:
  textsrc.py backfill OUT [SOURCE ...]   all history the APIs give; Telegram back to 2021-01-01; resumable
  textsrc.py collect OUT                 newest page of every source; new items get first_seen_ms = now (run from cron)
  textsrc.py build OUT                   rebuild items.parquet (and refresh universe.json once a day)
Point-in-time caveats: Telegram posts can be edited after publication; the web preview shows the latest version and whether it was
edited, and only the live collector keeps the version first seen. Deleted posts are missing from backfilled history. OKX restamped
its old notices when it moved its help centre (2023-03-03): those rows have time_ok = False, and OKX history is usable from 2024.
Binance's releaseDate checks out against Binance's own Telegram channel (posted a median 0.5-1 min later, 91-98% within 5 min)."""
from __future__ import annotations
import fcntl, html, json, os, re, sys, time, urllib.parse, urllib.request
from http.cookiejar import CookieJar
import numpy as np, pandas as pd

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
TG_CUTOFF = pd.Timestamp("2021-01-01").value // 10**6
BINANCE = {"48": "listing", "161": "delisting", "49": "news", "128": "airdrop"}
BYBIT = {"new_crypto": "listing", "delistings": "delisting"}
OKX = {"announcements-new-listings": "listing", "announcements-delistings": "delisting", "announcements-trading-updates": "trading_update"}
UPBIT = {"trade": "exchange_notice"}
CHANNELS = ["binance_announcements", "bybit_announcements", "OKXAnnouncements", "upbit_news", "CoinMarketCapAnnouncements",
            "wublockchainenglish", "WatcherGuru", "TreeNewsFeed", "tree_news", "EquationNews", "unfolded", "spotonchain", "cointelegraph"]


def now_ms() -> int:
    return int(time.time() * 1000)


PATIENT = True                                            # backfill waits out rate limits; the cron collector gives up quickly


OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))   # keeps Cloudflare's bot cookie (Upbit)


def http(url, headers=None):
    tries = 6 if PATIENT else 2
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
            with OPENER.open(req, timeout=30) as r:
                return r.read()
        except Exception as e:
            code = getattr(e, "code", None)
            if code == 404:
                return None
            if PATIENT:
                print(time.strftime("%H:%M:%S"), f"retry {k + 1}: {code or str(e)[:60]} {url[:90]}", flush=True)
            time.sleep(min(600, (60 if code == 429 else 3) * 2 ** k) if PATIENT else 3)
    raise RuntimeError(f"giving up on {url}")


# ---------------------------------------------------------------- sources: each returns a list of raw items, newest first
def binance(cat, page, size=50):
    b = http(f"https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={cat}&pageNo={page}&pageSize={size}")
    if b is None:
        return []
    cats = json.loads(b)["data"]["catalogs"]
    return [{"id": str(a["id"]), "published_ms": int(a["releaseDate"]), "title": a["title"], "text": "",
             "url": f"https://www.binance.com/en/support/announcement/{a['code']}", "extra": {"code": a["code"], "catalog": cat}}
            for a in (cats[0]["articles"] if cats else [])]


def bybit(kind, page, limit=100):
    d = json.loads(http(f"https://api.bybit.com/v5/announcements/index?locale=en-US&limit={limit}&page={page}&type={kind}"))
    return [{"id": a["url"].rstrip("/").rsplit("-", 1)[-1], "published_ms": int(a.get("publishTime") or a["dateTimestamp"]), "title": a["title"],
             "text": a.get("description") or "", "url": a["url"], "extra": {"tags": a.get("tags"), "date_ms": a.get("dateTimestamp"),
                                                                             "start_ms": a.get("startDateTimestamp")}} for a in d["result"]["list"]]


def okx(kind, page):
    d = json.loads(http(f"https://www.okx.com/api/v5/support/announcements?annType={kind}&page={page}"))
    det = d["data"][0]["details"] if d.get("data") else []
    return [{"id": a["url"].rstrip("/").rsplit("/", 1)[-1], "published_ms": int(a["pTime"]), "title": a["title"], "text": "", "url": a["url"],
             "extra": {"business_ms": int(a["businessPTime"]) if a.get("businessPTime") else None}} for a in det]


def upbit(kind, page, per=20):
    d = json.loads(http(f"https://api-manager.upbit.com/api/v1/announcements?os=web&page={page}&per_page={per}&category={kind}",
                        {"Referer": "https://upbit.com/", "Origin": "https://upbit.com", "Accept": "application/json"}))
    return [{"id": str(a["id"]), "published_ms": int(pd.Timestamp(a["first_listed_at"] or a["listed_at"]).value // 10**6), "title": a["title"], "text": "",
             "url": f"https://upbit.com/service_center/notice?id={a['id']}", "extra": {"listed_at": a["listed_at"], "category": a.get("category")}}
            for a in d["data"]["notices"]]


_MSG = re.compile(r'<div class="tgme_widget_message [^"]*"[^>]*data-post="([^"/]+)/(\d+)"(.*?)(?=<div class="tgme_widget_message_wrap|\Z)', re.S)


def _clean(fragment: str) -> str:
    t = re.sub(r"<br\s*/?>", "\n", fragment); t = re.sub(r"<[^>]+>", "", t); return html.unescape(t).strip()


def telegram(channel, before=None):
    page = http(f"https://t.me/s/{channel}" + (f"?before={before}" if before else ""))
    out = []
    for name, mid, body in _MSG.findall((page or b"").decode("utf-8", "replace")):
        tm = re.search(r'tgme_widget_message_date[^>]*>\s*<time datetime="([^"]+)"', body) or re.search(r'<time datetime="([^"]+)"', body)
        if not tm:
            continue
        tx = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', body, re.S)
        views = re.search(r'<span class="tgme_widget_message_views">([^<]*)</span>', body)
        fwd = re.search(r'tgme_widget_message_forwarded_from_name[^>]*>(?:<span[^>]*>)?([^<]*)', body)
        links = re.findall(r'<a href="(https?://[^"]+)"', tx.group(1)) if tx else []
        out.append({"id": mid, "published_ms": int(pd.Timestamp(tm.group(1)).value // 10**6), "title": "", "text": _clean(tx.group(1)) if tx else "",
                    "url": f"https://t.me/{name}/{mid}", "edited": re.search(r'tgme_widget_message_meta">\s*edited', body) is not None,
                    "views": views.group(1) if views else None, "extra": {"forwarded_from": html.unescape(fwd.group(1)).strip() if fwd else None, "links": links[:10],
                                                                         "channel": name}})
    return sorted(out, key=lambda x: -int(x["id"]))


SOURCES = {**{f"binance:{c}": ("binance", c) for c in BINANCE}, **{f"bybit:{c}": ("bybit", c) for c in BYBIT}, **{f"okx:{c}": ("okx", c) for c in OKX},
           **{f"upbit:{c}": ("upbit", c) for c in UPBIT}, **{f"tg:{c}": ("telegram", c) for c in CHANNELS}}
FETCH = {"binance": binance, "bybit": bybit, "okx": okx, "upbit": upbit}
PAUSE = {"binance": 2.5, "bybit": 0.8, "okx": 1.0, "upbit": 600.0, "telegram": 1.5}   # Upbit (Cloudflare) throttles hard; the live collector must not get blocked


# ---------------------------------------------------------------- storage
def raw_path(out, source):
    return os.path.join(out, "raw", source.replace(":", "__") + ".jsonl")


def seen_ids(out, source) -> set:
    p = raw_path(out, source); s = set()
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                try:
                    s.add(json.loads(line)["id"])
                except Exception:
                    pass
    return s


def append(out, source, items, live: bool, seen: set) -> int:
    new = [it for it in items if it["id"] not in seen]
    if not new:
        return 0
    p = raw_path(out, source); os.makedirs(os.path.dirname(p), exist_ok=True); t = now_ms()
    with open(p, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for it in new:
            f.write(json.dumps({"source": source, **it, "first_seen_ms": t if live else None, "fetched_ms": t,
                                "edited": it.get("edited"), "views": it.get("views")}, ensure_ascii=False) + "\n")
            seen.add(it["id"])
        fcntl.flock(f, fcntl.LOCK_UN)
    return len(new)


def log(out, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(out, "text.log"), "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- backfill and live collection
def backfill(out, sources=None):
    for source in sources or list(SOURCES):
        try:
            backfill_one(out, source)
        except Exception as e:                                  # the state file lets a later run resume where this one stopped
            log(out, f"backfill {source}: stopped ({str(e)[:120]}); resume later")
    log(out, "BACKFILL DONE")


def backfill_one(out, source):
    kind, arg = SOURCES[source]; seen = seen_ids(out, source); n = 0; t0 = time.time()
    p_state = os.path.join(out, "state", source.replace(":", "__") + ".json"); os.makedirs(os.path.dirname(p_state), exist_ok=True)
    st = json.load(open(p_state)) if os.path.exists(p_state) else {}
    if st.get("done"):
        return
    if kind == "telegram":
        before = st.get("before")
        while True:
            items = telegram(arg, before)
            for _ in range(4):                                  # an empty page mid-history is a hiccup, not the start of the channel
                if items or before is None or before <= 1:
                    break
                time.sleep(30); items = telegram(arg, before)
            if not items:
                log(out, f"backfill {source}: empty page before id {before}; treating it as the start of the channel")
                break
            n += append(out, source, items, False, seen)
            oldest = min(items, key=lambda x: int(x["id"])); before = int(oldest["id"])
            json.dump({"before": before, "oldest": oldest["published_ms"]}, open(p_state, "w"))
            if oldest["published_ms"] < TG_CUTOFF or before <= 1:
                break
            time.sleep(PAUSE[kind])
    else:
        page = st.get("page", 1)
        while True:
            items = FETCH[kind](arg, page)
            if not items:
                break
            n += append(out, source, items, False, seen); page += 1
            json.dump({"page": page}, open(p_state, "w")); time.sleep(PAUSE[kind])
    json.dump({**(json.load(open(p_state)) if os.path.exists(p_state) else {}), "done": True}, open(p_state, "w"))
    log(out, f"backfill {source}: {n} new items, {len(seen)} total, {time.time() - t0:.0f}s")


def collect(out):
    tot = {}
    for source, (kind, arg) in SOURCES.items():
        try:
            seen = seen_ids(out, source); n = 0
            if kind == "telegram":
                before = None
                for _ in range(5):                                         # a busy channel can post more than a page between runs
                    items = telegram(arg, before)
                    k = append(out, source, items, True, seen); n += k
                    if not items or k < len(items):
                        break
                    before = min(int(x["id"]) for x in items); time.sleep(1.0)
            else:
                n = append(out, source, FETCH[kind](arg, 1), True, seen)
            tot[source] = n
        except Exception as e:
            tot[source] = f"error {str(e)[:80]}"
        time.sleep(0.3 if kind != "telegram" else 1.0)
    new = {k: v for k, v in tot.items() if v}
    if new:
        log(out, f"collect: {new}")


# ---------------------------------------------------------------- normalized table with coin tags
PANELS = os.path.expanduser("~/algopipe-research/btstore/snapshots/research-20261212-spot/raw")   # research price panels (delisted coins too)


def base_of(sym: str) -> str:
    b = re.sub(r"(USDT|USDC|BUSD)$", "", sym)
    m = re.match(r"^(?:1000+|1M)([A-Z0-9]+)$", b)
    return m.group(1) if m else (b[1:] if b.startswith("k") and b[1:].isupper() else b)


def universe(out, refresh=False):
    """Coins worth tagging: Hyperliquid perps (live), Binance USDT perps (live) and every perp in the research price panels, so delisted
    coins still get tagged in old posts. HIP-3 (equities etc.) is left out on purpose: tickers like AMD or ARM collide with words."""
    p = os.path.join(out, "universe.json")
    if os.path.exists(p) and not refresh and time.time() - os.path.getmtime(p) < 86400:
        return set(json.load(open(p)))
    req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=b'{"type":"meta"}', headers={"Content-Type": "application/json", "User-Agent": UA})
    names = {base_of(u["name"]) for u in json.loads(urllib.request.urlopen(req, timeout=30).read())["universe"]}
    try:
        names |= {base_of(s["baseAsset"]) for s in json.loads(http("https://fapi.binance.com/fapi/v1/exchangeInfo"))["symbols"]}
    except Exception as e:
        log(out, f"universe: Binance futures list unavailable ({str(e)[:80]})")
    import glob, pyarrow.parquet as pq
    for pat in ("binance_archive/bars/4h/*.parquet", "hyperliquid_s3/bars/4h/*.parquet", "hyperliquid_api/bars/4h/*.parquet"):
        for f in glob.glob(os.path.join(PANELS, pat)):
            for ins in pq.read_table(f, columns=["instrument"]).column("instrument").unique().to_pylist():
                parts = ins.split(":")
                if len(parts) == 3 and parts[1] == "perp":
                    names.add(base_of(parts[2]))
    names = {n for n in names if len(n) >= 2 and n not in GENERIC}
    json.dump(sorted(names), open(p, "w")); return names


STOP = {"USD", "USDT", "USDC", "API", "UTC", "KRW", "NEW", "THE", "AND", "FOR", "ALL", "ETF", "SEC", "CEO", "NFT", "DEX", "CEX", "AI", "ONE", "GAS",
        "SUN", "NOT", "ANT", "COIN", "MAX", "NEAR", "OP", "S", "W", "TRUMP", "BANK", "LIFE", "FUN", "WIN", "BIG", "TOP", "KEY", "SAFE", "REAL", "ME",
        "ACT", "MOVE", "HOOK", "PEOPLE", "PUMP", "NEIRO", "DOGS", "HOT", "CAT", "GOAT", "TURBO", "MAGIC", "USUAL", "CORE", "FLOW", "RENDER", "BAND",
        "POWER", "STORY", "SONIC", "PORTAL", "SPACE", "HIGH", "LOW", "UP", "DOWN", "IN", "ON", "AT", "IS", "IT", "OR", "BY", "TO", "US", "EU", "UK"}
GENERIC = {"USD", "USDT", "USDC", "API", "UTC", "KRW", "NEW", "THE", "AND", "FOR", "ALL", "ETF", "SEC", "CEO", "NFT", "DEX", "CEX", "VIP", "APR",
           "UP", "DOWN", "HIGH", "LOW", "IN", "ON", "AT", "IS", "IT", "OR", "BY", "TO", "US", "EU", "UK", "EEA", "HK", "P2P", "OTC", "TRADFI", "AI",
           "FDUSD", "TUSD", "BUSD", "USDP", "USDS", "USDE", "USD1", "PYUSD", "RLUSD", "DAI", "EUR", "EURI", "TRY", "BRL", "JPY", "GBP", "AUD", "UAH",
           "BIDR", "IDRT", "ZAR", "NGN", "RUB", "PLN", "RON", "ARS", "MXN", "COP", "CZK", "BKRW", "DEFI", "BTCDOM", "FOOTBALL", "BLUEBIRD", "KYC", "FAQ"}
SAFE_BARE = {"BTC", "ETH", "SOL", "XRP", "DOGE", "HYPE", "ADA", "AVAX", "LINK", "DOT", "LTC", "TRX", "TON", "ARB", "POL", "MATIC", "APT", "TIA", "INJ",
             "UNI", "AAVE", "PEPE", "BONK", "SHIB", "WLD", "ENA", "JUP", "PENDLE", "ONDO", "SUI", "SEI", "XLM", "HBAR", "KAS", "XMR", "FIL", "ATOM",
             "ALGO", "XTZ", "BERA", "STRK", "PYTH", "JTO", "RAY", "TAO", "FET", "VIRTUAL", "FARTCOIN", "PENGU", "BNB", "ICP", "ETC", "BCH", "CRV",
             "LDO", "MKR", "RUNE", "SAND", "MANA", "GALA", "AXS", "IMX", "ORDI", "WIF", "FLOKI", "ZEC", "DYDX", "GMX", "SNX", "COMP", "EIGEN", "ZRO",
             "AERO", "MORPHO", "KAITO", "IP", "MON", "PURR", "XPL", "ASTER", "LINEA", "WLFI", "MNT", "OKB", "CRO", "LEO", "HNT", "GRT", "QNT", "VET"}
NAMES = {"bitcoin": "BTC", "ethereum": "ETH", "ether": "ETH", "solana": "SOL", "ripple": "XRP", "dogecoin": "DOGE", "hyperliquid": "HYPE",
         "cardano": "ADA", "avalanche": "AVAX", "chainlink": "LINK", "polkadot": "DOT", "litecoin": "LTC", "toncoin": "TON", "arbitrum": "ARB",
         "aptos": "APT", "celestia": "TIA", "injective": "INJ", "uniswap": "UNI", "shiba inu": "SHIB", "worldcoin": "WLD", "ethena": "ENA",
         "pendle": "PENDLE", "ondo": "ONDO", "stellar": "XLM", "hedera": "HBAR", "kaspa": "KAS", "monero": "XMR", "filecoin": "FIL", "cosmos": "ATOM",
         "algorand": "ALGO", "tezos": "XTZ", "berachain": "BERA", "starknet": "STRK", "bittensor": "TAO", "fartcoin": "FARTCOIN", "pudgy penguins": "PENGU",
         "bnb chain": "BNB", "bitcoin cash": "BCH", "ethereum classic": "ETC", "zcash": "ZEC", "dydx": "DYDX", "eigenlayer": "EIGEN", "layerzero": "ZRO",
         "morpho": "MORPHO", "monad": "MON", "plasma": "XPL", "world liberty": "WLFI", "mantle": "MNT", "cronos": "CRO", "dogwifhat": "WIF", "jupiter": "JUP"}
SUFFIX = re.compile(r"\b(?:1000+|1M)?([A-Z][A-Z0-9]{1,14}?)(?:USDT|USDC|BUSD|PERP)\b")
PAIR = re.compile(r"\b(?:1000+|1M)?([A-Z][A-Z0-9]{1,14})/(?:USDT|USDC|USD|KRW|BTC|ETH|USD1)\b")


def coins_in(text: str, venue: str, uni: set) -> list:
    """$CASHTAGS, (TICKER), XYZUSDT and XYZ/USDT anywhere; bare tickers in exchange titles (where coins are listed as such) and, in other
    posts, only a short list of unambiguous majors and their names. Upper-casing headlines make anything looser unsafe."""
    strong = set(re.findall(r"\$([A-Za-z][A-Za-z0-9]{1,14})\b", text)) | set(re.findall(r"\(([A-Z0-9]{2,15})\)", text))
    strong |= set(SUFFIX.findall(text)) | set(PAIR.findall(text))
    if venue != "tg" or text.startswith(("Binance", "Bybit", "OKX")):                # exchange notices list tickers as such
        weak = {x for x in re.findall(r"\b([A-Z][A-Z0-9]{1,14})\b(?![-Ⓢ]M)", text) if x not in GENERIC}
        return sorted({x.upper() for x in strong | weak if x.upper() in uni and x.upper() not in GENERIC})
    else:
        weak = {x for x in re.findall(r"\b([A-Z][A-Z0-9]{1,14})\b", text) if x in SAFE_BARE}
        low = text.lower(); weak |= {t for n, t in NAMES.items() if re.search(rf"\b{re.escape(n)}\b", low)}
    quote = {"USD", "USDT", "USDC", "KRW", "BUSD", "USD1"}
    return sorted({x.upper() for x in strong if x.upper() in uni and x.upper() not in quote} | {x.upper() for x in weak if x.upper() in uni and x.upper() not in STOP})


KEYS = [  # (kind, pattern, exclusions); the first kind in this list that matches wins
    ("monitoring_off", r"remov\w*\s+(?:the\s+)?(?:monitoring|seed)\s+tag|유의\s*종목\s*지정\s*해제|투자\s*유의\s*(?:종목\s*)?(?:지정\s*)?해제", None),
    ("pair_removal", r"(?:remov\w*|delist\w*)[^\n]{0,60}\bpairs?\b", None),
    ("delist", r"delist|거래지원\s*종료|will remove|to remove|removal of|cease trading|will be removed", None),
    ("monitoring", r"monitoring tag|유의\s*종목|투자\s*유의|investment warning", None),
    ("perp_listing", r"(?:will launch|launch(?:es|ed|ing)?|new listing|will list|to list|\blists?\b|listing|introduc\w+|\bnew\b|adds?)\b[^\n]{0,80}"
                     r"(?:perpetual|delivery contract|futures contract|\bcontracts?\b)|(?:will launch|will add|adds?)\b[^\n]{0,60}\bon\b[^\n]{0,40}\bfutures\b",
     r"copy trading|funding rate|funding interval|margin tier|tick size|price limit|trading bot|\bgrid\b|options|delist|settle|maximum leverage|"
     r"position limit|leverage (?:and|&) margin|adjust"),
    ("spot_listing", r"will list|to list|\blists\b|new listing|listing\s*:|디지털\s*자산\s*추가|신규\s*거래지원|마켓\s*추가|for spot trading|on spot\b|"
                     r"spot listing|seed tag applied|\)\s*now available|just landed",
     r"convert|binance pay|p2p|simple earn|copy trading|\bloans?\b|launchpool|launchpad|word of the day|quiz|futures|perpetual|options|margin|trading bots?"),
    ("airdrop", r"airdrop|hodler|launchpool|megadrop|launchpad", r"revamp|word of the day|quiz"),
    ("migration", r"migration|token swap|rebrand|redenomination|renam(?:e|ing)|contract swap|ticker change", None),
    ("hack", r"\bhack(?:ed|er|ers)?\b|\bexploit(?:ed|s)?\b|\bdrain(?:ed)?\b|stolen|security (?:incident|breach)|compromised", r"hackathon"),
    ("unlock", r"token unlock|unlocks?\s+(?:of\s+)?\$?[\d.,]+\s*(?:[mbk]\b|million|billion)|\bunlock(?:s|ing|ed)?\b[^\n]{0,40}\b(?:tokens?|supply)\b",
     r"reward|perk|exclusive|liquidity|bonus|feature|benefit")]


def kinds(text: pd.Series) -> pd.Series:
    low = text.str.lower(); k = pd.Series(None, index=text.index, dtype=object)
    for name, pat, neg in KEYS[::-1]:
        hit = low.str.contains(pat, regex=True)
        if neg:
            hit &= ~low.str.contains(neg, regex=True)
        k[hit] = name
    return k


def build(out):
    uni = universe(out); rows = []
    for fn in sorted(os.listdir(os.path.join(out, "raw"))):
        with open(os.path.join(out, "raw", fn)) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    d = pd.DataFrame(rows)
    d["live"] = d["first_seen_ms"].notna()
    if d["live"].any():                                   # items published before the collector first ran on a source were not "first seen" by it
        start = d["source"].map(d.loc[d["live"]].groupby("source")["first_seen_ms"].min())
        old = d["live"] & (d["published_ms"] < start - 600_000)
        d.loc[old, "first_seen_ms"] = np.nan; d.loc[old, "live"] = False
    d = d.sort_values(["source", "id", "live"], ascending=[True, True, False]).drop_duplicates(["source", "id"], keep="first")
    d["venue"] = d["source"].str.split(":").str[0]
    d["channel"] = np.where(d["venue"] == "tg", d["source"].str.split(":").str[1], None)
    full = (d["title"].fillna("") + "\n" + d["text"].fillna("")).str.strip()
    d["coins"] = [coins_in(t, v, uni) for t, v in zip(full, d["venue"])]
    head = full.str.split("\n", n=1).str[0].str[:240]                       # a post's first line is its headline; digests mention everything below it
    d["kind"] = kinds(d["title"].fillna("").where(d["venue"] != "tg", head))   # exchange notices: title only (bodies are empty or boilerplate)
    d["published"] = pd.to_datetime(d["published_ms"], unit="ms"); d["first_seen"] = pd.to_datetime(d["first_seen_ms"], unit="ms")
    # bulk re-imports carry the import date, not the publication date (OKX moved its help centre on 2023-03-03 and restamped ~480 old
    # notices); a day with 50+ items and 20x the source's usual daily count is treated as one, and its items get time_ok = False
    day = d["published"].dt.floor("D"); per = d.groupby([d["source"], day])["id"].transform("size")
    usual = d["source"].map(d.groupby([d["source"], day]).size().groupby(level=0).median())     # median over days, not over rows
    d["time_ok"] = ~((per >= 50) & (per >= 20 * usual))
    d["lag_s"] = (d["first_seen_ms"] - d["published_ms"]) / 1000
    keep = ["source", "venue", "channel", "id", "published", "time_ok", "first_seen", "lag_s", "live", "kind", "coins", "title", "text", "url", "edited",
            "views"]
    d = d[keep].sort_values("published").reset_index(drop=True)
    d.to_parquet(os.path.join(out, "items.parquet"), index=False)
    s = d.groupby("source").agg(n=("id", "size"), first=("published", "min"), last=("published", "max"), live=("live", "sum"),
                                time_ok=("time_ok", "mean"),
                                tagged=("coins", lambda x: float(np.mean([len(c) > 0 for c in x]))))
    log(out, "build: " + json.dumps({"items": int(len(d)), "sources": int(len(s))}))
    return s


if __name__ == "__main__":
    cmd, out = sys.argv[1], os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/algopipe-research/text")
    os.makedirs(out, exist_ok=True)
    if cmd == "backfill":
        backfill(out, sys.argv[3:] or None)
    elif cmd == "collect":
        with open(os.path.join(out, ".collect.lock"), "w") as lk:
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(0)
            PATIENT = False
            collect(out)
    elif cmd == "build":
        print(build(out).to_string())
