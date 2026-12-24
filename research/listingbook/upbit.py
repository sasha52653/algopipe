"""Paper book upbit_fade (protocol.json). Public data only, no orders. Usage: upbit.py tick|status|verify DIR"""
from __future__ import annotations
import calendar, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "live"))
import venue as V
from core import walk
RAW = os.path.expanduser("~/algopipe-research/text/raw/upbit__trade.jsonl"); MIN = 60_000; WAIT, HOLD, LATE, WATCH = 60, 240, 5, 780; USD, FEE, MIN_VOL, AGAIN = 1000.0, 4.5e-4, 2e5, 3 * 86_400_000
NEW = re.compile("신규 거래지원 안내|디지털 자산 추가"); NOT = re.compile("종료|유의|취소|철회"); TICKER = re.compile(r"\(([A-Z0-9]{2,12})\)"); QUOTES = {"KRW", "USDT", "BTC"}
stamp = lambda ms: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ms / 1000)); full = lambda ms: -(-ms // MIN) * MIN


def coins(title: str) -> list:
    """Tickers of a listing notice, or nothing. Quote markets in brackets are not coins: '(KRW, USDT 마켓)' has no bare ticker, '(BTC)' alone would be bitcoin."""
    return [] if not NEW.search(title) or NOT.search(title) else [c for c in dict.fromkeys(TICKER.findall(title)) if c not in QUOTES]


def events(path: str, since: int) -> list:
    out, last = [], {}
    for x in sorted((json.loads(l) for l in open(path)), key=lambda q: (q["published_ms"], q["id"])):
        for c in coins(x["title"]):
            if x["published_ms"] - last.get(c, -AGAIN) >= AGAIN and x["published_ms"] >= since: out.append({"id": f"{x['id']}:{c}", "coin": c, "t": x["published_ms"], "title": x["title"]})
            last[c] = x["published_ms"]
    return out


def add(d, name, row):
    with open(f"{d}/{name}", "a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")


def market(coin: str):
    """(Hyperliquid name, size decimals, dollars traded in 24 hours) or None."""
    u, ctx = V.info({"type": "metaAndAssetCtxs"})
    for a, x in zip(u["universe"], ctx):
        if a["name"] in (coin, "k" + coin) and not a.get("isDelisted"): return a["name"], a["szDecimals"], float(x["dayNtlVlm"])
    return None


def fill(name: str, buy: bool, size: float | None, usd: float | None, dec: int):
    """Walk the live book -> (size, price). A size, or a dollar amount turned into one at the middle price."""
    b = V.info({"type": "l2Book", "coin": name})["levels"]; mid = (float(b[0][0]["px"]) + float(b[1][0]["px"])) / 2; sz = round(usd / mid, dec) if size is None else size; q, px = walk(b, buy, sz, float("inf") if buy else 0.0)
    if q < sz * .999: raise RuntimeError(f"book of {name} too thin: {q} of {sz}")
    return sz, px, mid


def funding(name: str, a: int, b: int) -> float:
    return sum(float(r["fundingRate"]) for r in V.info({"type": "fundingHistory", "coin": name, "startTime": a + 1, "endTime": b}))


def result(p: dict, cx: float, bx: float, fc: float, fb: float) -> dict:
    """Net of one trade as a share of USD: short coin, long BTC."""
    coin = p["size"] * (p["px"] - cx); btc = p["btc_size"] * (bx - p["btc_px"]); fee = FEE * (p["size"] * (p["px"] + cx) + p["btc_size"] * (p["btc_px"] + bx)); fund = fc * p["size"] * p["px"] - fb * p["btc_size"] * p["btc_px"]
    return {k: round(v / USD, 6) for k, v in dict(coin=coin, btc=btc, funding=fund, fees=-fee, net=coin + btc + fund - fee).items()}


def tick(d: str, now: int | None = None, path: str = RAW):
    now = now or int(time.time() * 1000); f = f"{d}/state.json"; st = json.load(open(f)) if os.path.exists(f) else {"start": now, "open": {}, "done": [], "watch": {}}

    def save(): json.dump(st, open(f + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(f + ".tmp", f)

    def enter(e):
        if e["id"] not in st["watch"]: st["watch"][e["id"]] = e | {"name": (market(e["coin"]) or [None])[0]}; add(d, "events.jsonl", st["watch"][e["id"]] | {"at": stamp(now)}); save()
        due = full(e["t"]) + WAIT * MIN
        if now < due: return
        m = market(e["coin"]); why = "not on Hyperliquid" if m is None else f"volume ${m[2]:,.0f}" if m[2] < MIN_VOL else "seen too late" if now > due + LATE * MIN else None
        if why: st["done"].append(e["id"]); save(); add(d, "events.jsonl", {"id": e["id"], "coin": e["coin"], "skipped": why, "at": stamp(now)}); return
        q, px, mid = fill(m[0], False, None, USD, m[1]); bq, bpx, bmid = fill("BTC", True, None, USD, 5); st["open"][e["id"]] = p = {"id": e["id"], "coin": e["coin"], "name": m[0], "notice": e["t"], "in": now, "size": q, "px": px, "mid": mid, "btc_size": bq, "btc_px": bpx, "btc_mid": bmid, "volume": m[2]}; save(); add(d, "fills.jsonl", p | {"what": "in", "at": stamp(now)})

    def leave(k, p):
        if now < full(p["notice"]) + (WAIT + HOLD) * MIN: return
        _, cx, _ = fill(p["name"], True, p["size"], None, 0); _, bx, _ = fill("BTC", False, p["btc_size"], None, 5); r = result(p, cx, bx, funding(p["name"], p["in"], now), funding("BTC", p["in"], now)); st["done"].append(k); del st["open"][k]; save(); add(d, "fills.jsonl", {"id": k, "what": "out", "px": cx, "btc_px": bx, "at": stamp(now)}); add(d, "trades.jsonl", {"id": k, "coin": p["coin"], "name": p["name"], "notice": stamp(p["notice"]), "in": stamp(p["in"]), "out": stamp(now), "px_in": p["px"], "px_out": cx, "btc_in": p["btc_px"], "btc_out": bx} | r)

    def path_():
        act = [e["name"] for e in st["watch"].values() if e["name"] and now <= full(e["t"]) + WATCH * MIN]
        if act: m = V.mids(); add(d, "path.jsonl", {"t": now, "btc": m["BTC"], **{n: m[n] for n in dict.fromkeys(act) if n in m}})

    jobs = [(enter, (e,)) for e in events(path, st["start"]) if e["id"] not in st["done"] and e["id"] not in st["open"]] + [(leave, x) for x in list(st["open"].items())] + [(path_, ())]
    for job, x in jobs:                                                        # one coin's trouble must not stop or repeat another's trade
        try: job(*x)
        except Exception as e: add(d, "alerts.jsonl", {"at": stamp(now), "what": job.__name__, "id": x[0] if x and isinstance(x[0], str) else x[0]["id"] if x else None, "msg": f"{type(e).__name__}: {str(e)[:160]}"}); print(stamp(now), job.__name__, type(e).__name__, str(e)[:160], flush=True)
    st["watch"] = {k: e for k, e in st["watch"].items() if now <= full(e["t"]) + WATCH * MIN or k not in st["done"]}; save()


rows = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def probation(net: list) -> str:
    n = len(net)
    if sum(net) <= -.25: return "DROPPED: total loss of 25% of one trade"
    if n < 12: return f"on probation, {n} of 12 trades"
    m = sum(net) / n; s = (sum((x - m) ** 2 for x in net) / (n - 1)) ** .5; t = m / s * n ** .5 if s else 0.0
    return f"DROPPED: average {m:+.2%}" if m <= 0 else f"PROMOTED: t {t:.1f}" if t >= 2 else "DROPPED: 24 trades without a promotion" if n >= 24 else f"on probation, {n} trades, t {t:.1f}"


def status(d: str):
    T = rows(f"{d}/trades.jsonl"); st = json.load(open(f"{d}/state.json")); E = rows(f"{d}/events.jsonl"); net = [x["net"] for x in T]; print(json.dumps({"book": "upbit_fade", "since": stamp(st["start"])[:16], "notices with a coin": len({e["id"] for e in E}), "skipped": {e["coin"]: e["skipped"] for e in E if "skipped" in e}, "open": [p["coin"] for p in st["open"].values()], "waiting": [e["coin"] for k, e in st["watch"].items() if k not in st["done"] and k not in st["open"]], "trades": len(T), "average net %": round(sum(net) / len(net) * 100, 2) if T else None, "sum %": round(sum(net) * 100, 2), "winners": sum(x > 0 for x in net), "last": T[-3:], "alerts": len(rows(f"{d}/alerts.jsonl")), "status": probation(net)}, indent=1, ensure_ascii=False))


def verify(d: str, path: str = RAW):
    """Every notice since the start has an entry or a reason; every fill lies inside the exchange's one-minute candles; every result adds up again."""
    st = json.load(open(f"{d}/state.json")); F, T = rows(f"{d}/fills.jsonl"), rows(f"{d}/trades.jsonl"); bad = []; now = int(time.time() * 1000); known = {x["id"] for x in F} | {e["id"] for e in rows(f"{d}/events.jsonl") if "skipped" in e}
    for e in events(path, st["start"]):
        if e["id"] not in known and now > full(e["t"]) + (WAIT + LATE + 2) * MIN: bad.append(f"no entry and no reason: {e['id']}")
    name = {x["id"]: x["name"] for x in F if x["what"] == "in"}
    for x in F:
        t = calendar.timegm(time.strptime(x["at"], "%Y-%m-%d %H:%M:%S")) * 1000
        if now - t > 2 * 86_400_000: continue
        for n, px in ((name[x["id"]], x["px"]), ("BTC", x["btc_px"])):
            k = V.info({"type": "candleSnapshot", "req": {"coin": n, "interval": "1m", "startTime": t - 2 * MIN, "endTime": t + 2 * MIN}})
            if k and not min(float(c["l"]) for c in k) * .99 <= px <= max(float(c["h"]) for c in k) * 1.01: bad.append(f"{x['id']} {x['what']}: price {px} of {n} outside the candles")
    I = {x["id"]: x for x in F if x["what"] == "in"}
    for x in T:
        r = result(I[x["id"]], x["px_out"], x["btc_out"], 0, 0); gap = x["net"] - x["funding"] - (r["net"] - r["funding"])
        if abs(gap) > 1e-5: bad.append(f"{x['id']}: result differs by {gap:+.6f}")
    out = {"at": stamp(now)[:16], "fills": len(F), "trades": len(T), "bad": bad}; json.dump(out, open(f"{d}/verify.json", "w"), ensure_ascii=False); print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__": {"tick": tick, "status": status, "verify": verify}[sys.argv[1]](os.path.abspath(os.path.expanduser(sys.argv[2])))
