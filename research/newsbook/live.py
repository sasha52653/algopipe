"""The news_jump paper book on the server (protocol.json). Usage: live.py init|snap|tick|verify|status DIR
snap (cron, every minute) stores one Hyperliquid quote per coin; tick (cron, every minute) judges new posts and decides at each 4-hour close;
verify (nightly) rebuilds every post and decision from the stored quotes and raw posts and compares them with the log."""
import csv, glob, hashlib, json, os, shutil, sys, tempfile, time, urllib.request
import numpy as np
from core import *
import core
TEXT = os.path.expanduser("~/algopipe-research/text"); HL = "https://api.hyperliquid.xyz/info"; UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}


def http(url, body=None, timeout=10):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=UA), timeout=timeout).read())


def base(name):
    from textsrc import base_of
    return base_of(name)


def quotes():
    meta, ctx = http(HL, {"type": "metaAndAssetCtxs"}, 8); out = {}; f = lambda x: float(x) if x is not None else np.nan
    for u, c in zip(meta["universe"], ctx):
        if not u.get("isDelisted"):
            k = u["name"]; k = k[1:] if k.startswith("k") and k[1:].isupper() else k; b, a = c.get("impactPxs") or (None, None); out[k] = (f(c.get("midPx")), f(b), f(a), f(c.get("dayNtlVlm")), f(c.get("funding")))
    return out


def alert(d, msg):
    add_line(f"{d}/alerts.jsonl", {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "msg": msg[:500]}); print(time.strftime("%H:%M:%S", time.gmtime()), "ALERT", msg[:500], flush=True)


def snap(d):
    t0 = time.time(); t = round(t0 / 60)
    while time.time() - t * 60 < 25:
        try:
            Snaps(f"{d}/snap").write(t, quotes()); return
        except Exception as e:
            err = f"{type(e).__name__}: {e}"; time.sleep(2)
    alert(d, f"no snapshot for minute {t}: {err if 'err' in dir() else 'started late'}")


def universe(d):
    """The collector's ticker list; a copy of every version used is kept so verify can read posts the same way."""
    raw = open(f"{TEXT}/universe.json").read(); h = hashlib.sha256(raw.encode()).hexdigest()[:10]; p = f"{d}/universe/{h}.json"
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(raw)
    return set(json.loads(raw)), h


def binance_adv(d):
    p = f"{d}/binance.json"
    def adv(coin, post):
        try:
            if not os.path.exists(p) or time.time() - os.path.getmtime(p) > 86400:
                s = http("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=20)["symbols"]; dump(p, {base(x["baseAsset"]): x["symbol"] for x in s if x["quoteAsset"] == "USDT" and x["contractType"] == "PERPETUAL" and x["status"] == "TRADING"})
            sym = json.load(open(p)).get(coin)
            if sym is None:
                return 0.0
            k = [x for x in http(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=4h&limit=44&endTime={post['published_ms']}") if x[6] < post["published_ms"]][-42:]
            return sum(float(x[7]) for x in k) / 7 if len(k) == 42 else 0.0
        except Exception as e:
            alert(d, f"Binance volume for {coin}: {type(e).__name__}: {e}"); return None
    return adv


def engine(d):
    s = Snaps(f"{d}/snap"); u, h = universe(d); e = Engine(d, s, Closes(f"{d}/closes.jsonl", s), Scorer(f"{d}/model"), binance_adv(d), u); e.tag = h; return e


def new_posts(d, off):
    """Complete new lines of the collector's raw files since the stored offsets."""
    out = []
    for f in sorted(glob.glob(f"{TEXT}/raw/*.jsonl")):
        k = os.path.basename(f); a = off.get(k, 0); n = os.path.getsize(f)
        if n <= a:
            continue
        with open(f, "rb") as h:
            h.seek(a); b = h.read(n - a)
        b = b[:b.rfind(b"\n") + 1]; off[k] = a + len(b); out += [json.loads(x) for x in b.splitlines() if x.strip()]
    return out


def init(d):
    """Start flat: price history for volatility, headlines of the last day (so repeats are recognised), file offsets, model check."""
    assert not os.path.exists(f"{d}/state.json"), "already started"
    man = json.load(open(f"{d}/model/manifest.json"))["sha256"]; assert all(hashlib.sha256(open(f"{d}/model/{f}", "rb").read()).hexdigest() == h for f, h in man.items()), "model files changed"
    now = int(time.time()) // 60; meta = http(HL, {"type": "meta"})["universe"]; bars = {}
    for u in meta:
        if u.get("isDelisted"):
            continue
        k = u["name"]; k2 = k[1:] if k.startswith("k") and k[1:].isupper() else k
        for tr in range(4):
            try:
                c = http(HL, {"type": "candleSnapshot", "req": {"coin": k, "interval": "4h", "startTime": (now - 200 * H4) * 60_000, "endTime": now * 60_000}}); break
            except Exception:
                time.sleep(10); c = []
        for x in c:
            t = x["t"] // 60_000 + H4
            if t <= now: bars.setdefault(t, {})[k2] = float(x["c"])
        time.sleep(2.5)                                                      # shares the address's rate limit with the other paper books
    s = Snaps(f"{d}/snap"); C = Closes(f"{d}/closes.jsonl", s)
    for t in sorted(bars): C.add(t, bars[t])
    e = engine(d); off = {}; ps = [p for p in new_posts(d, off) if p["published_ms"] >= (now - 1560) * 60_000]
    for p in sorted(ps, key=lambda p: p["published_ms"]):
        x = read_post(p, e.uni)
        if not isinstance(x, str): e.st["heads"][x[1]] = p["published_ms"]
    now = int(time.time()) // 60 + 1                                         # the book starts here: posts published from now on count
    e.st |= {"start": now, "offsets": off, "close": now // H4 * H4}; dump(f"{d}/start.json", {"start": now, "close": now // H4 * H4, "heads": e.st["heads"], "code": open(f"{d}/code_commit").read().strip()}); e.save(); print("closes", len(bars), "coins", len(bars[max(bars)]), "headlines", len(e.st["heads"]), "start", time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)))


def tick(d):
    now = int(time.time()) // 60; s = Snaps(f"{d}/snap")
    for _ in range(20):                                                      # the snapshot of this minute is being written
        if s.at(now) is not None: break
        time.sleep(1); s = Snaps(f"{d}/snap")
    e = engine(d)
    for p in new_posts(d, e.st["offsets"]):
        if p.get("first_seen_ms") and p["published_ms"] >= e.st["start"] * 60_000: e.take(p)
    e.save(); n = len(e.st["pending"]); c0 = e.st["close"]; e.tick(now); e.save()
    if len(e.st["pending"]) != n or e.st["close"] != c0: print(time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)), "judged", n - len(e.st["pending"]), "| close", e.st["close"] != c0, "| positions", {k: round(v, 4) for k, v in e.st["pos"].items()}, flush=True)
    if now % 60 == 30:
        f = max(os.path.getmtime(x) for x in glob.glob(f"{TEXT}/raw/*.jsonl"))
        if time.time() - f > 6 * 3600: alert(d, "no new post from any source for 6 hours")
        if now - e.st["close"] > H4 + 35: alert(d, "the last 4-hour close was not decided")


def verify(d, fresh_days=2):
    """Same code, fresh state: do the stored quotes and raw posts give the logged posts and decisions again?"""
    now = int(time.time()) // 60; st = json.load(open(f"{d}/start.json")); log_, dec = lines(f"{d}/posts.jsonl"), lines(f"{d}/decisions.jsonl"); raw = {(p["source"], p["id"]): p for f in glob.glob(f"{TEXT}/raw/*.jsonl") for p in map(json.loads, open(f)) if p.get("first_seen_ms") and p["published_ms"] >= st["start"] * 60_000}
    out = {"at": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "posts": len({(x["source"], x["id"]) for x in log_}), "decisions": len(dec), "bad": []}; done = {(x["source"], x["id"]) for x in log_}
    out["bad"] += [f"never judged: {k}" for k, p in raw.items() if k not in done and p["first_seen_ms"] < (now - 20) * 60_000]
    tmp = tempfile.mkdtemp(); s = Snaps(f"{d}/snap"); C = Closes(f"{tmp}/closes.jsonl", s)
    for x in lines(f"{d}/closes.jsonl"):
        if x["t"] <= st["close"]: C.add(x["t"], x["mid"], False)
    advs = {(x["source"], x["id"], x["coin"]): x["adv"] for x in log_ if "adv" in x}; old = {x["text"]: x["score"] for x in log_ if "text" in x and x["judged"] < now - fresh_days * DAY}; sc = Scorer(f"{d}/model")
    e = Engine(tmp, s, C, lambda t: old[t] if t in old else sc(t), lambda c, p: advs.get((p["source"], p["id"], c)), set()); e.st |= {"heads": dict(st["heads"]), "close": st["close"], "start": st["start"]}
    at = {}
    for x in log_: at.setdefault(x["judged"], {})[(x["source"], x["id"])] = x["uni"]
    for t in sorted(set(at) | {x["decided"] for x in dec}):
        for k, h in at.get(t, {}).items():
            if k not in raw: out["bad"].append(f"raw post gone: {k}"); continue
            e.take(raw[k]); e.uni = set(json.load(open(f"{d}/universe/{h}.json"))); e.tag = h
        e.judge(t)
        for x in dec:
            if x["decided"] == t: e.decide(x["T"], t)
    key = lambda x: (x["source"], x["id"], x.get("coin")); a, b = {key(x): x for x in log_}, {key(x): x for x in lines(f"{tmp}/posts.jsonl")}
    for k in sorted(set(a) | set(b), key=str):
        x, y = a.get(k), b.get(k)
        if x is None or y is None or x.get("drop") != y.get("drop") or x.get("entry") != y.get("entry") or any(abs(x[q] - y[q]) > 1e-4 for q in ("jump", "score") if q in x and q in y): out["bad"].append(f"post differs: {k}")
    b = {x["T"]: x for x in lines(f"{tmp}/decisions.jsonl")}
    for x in dec:
        y = b.get(x["T"], {"pos": {}})["pos"]
        if set(x["pos"]) != set(y) or any(abs(x["pos"][c] - y[c]) > 1e-6 for c in y): out["bad"].append(f"decision differs: {x['T']}")
    if os.path.exists(f"{d}/ledger.csv") and open(f"{d}/ledger.csv").read() != open(f"{tmp}/ledger.csv").read(): out["bad"].append("ledger differs")
    m = np.array([s.at(t) is not None for t in range(max(st["start"] + 1, now - DAY), now)]); out["minutes stored, last day"] = round(float(m.mean()), 4); shutil.rmtree(tmp); out["n_bad"] = len(out["bad"]); out["bad"] = out["bad"][:20]; dump(f"{d}/verify.json", out)
    if out["bad"]: alert(d, f"verify: {out['n_bad']} differences, first: {out['bad'][0]}")
    print(json.dumps(out), flush=True); return out


def status(d):
    st = json.load(open(f"{d}/state.json")); L = list(csv.DictReader(open(f"{d}/ledger.csv"))) if os.path.exists(f"{d}/ledger.csv") else []; P = lines(f"{d}/posts.jsonl"); s = Snaps(f"{d}/snap"); day = {}
    for x in L: day.setdefault(str(np.datetime64(x["time"], "m") - 1)[:10], []).append(x)
    q = lambda k: np.array([sum(float(x[k]) for x in v) for v in day.values()]); v = q("net"); n = len(v); t = float(v.mean() / v.std(ddof=1) * n ** .5) if n > 2 and v.std() > 0 else None
    o = {"since": time.strftime("%Y-%m-%d %H:%M", time.gmtime(st["start"] * 60)), "days": n, "closes": len(L)} | {f"{k} %": round(float(q(k).sum() * 100), 3) if n else 0 for k in ("net", "gross", "hedge", "funding", "cost", "net_test_costs", "net_btc_hedge")} | {"t": round(t, 2) if t else None, "posts seen": len({(x["source"], x["id"]) for x in P}), "coin posts scored": sum("score" in x for x in P), "jumps": sum(abs(x.get("jump", 0)) >= JUMP for x in P), "traded": sum("entry" in x for x in P), "positions": {k: round(x, 4) for k, x in st["pos"].items()}}
    r = json.load(open(os.path.join(core.HERE, "protocol.json")))["probation"]; o["probation"] = "dropped" if t and n >= r["min_days"] and t <= r["drop_t"] else "promoted" if t and n >= r["promote_days"] and t >= r["promote_t"] else "on probation"; early = {k: [] for k in (1, 3, 15, 60)}
    for x in P:                                                               # what entering sooner would have added before the 4-hour close, after the wider spread
        if "entry" in x and x["entry"] <= st["close"]:
            i = s.col[x["coin"]]; b, _ = s.near(x["entry"], (1, -1), st["close"] + 1)
            for k in early:
                a, _ = s.near(ceil_min(x["published_ms"]) + 3 + k, (1, -1), st["close"] + 1)
                if a is not None and b is not None and x["entry"] > ceil_min(x["published_ms"]) + 3 + k:
                    h = lambda z: (z[i, ASK] / z[i, BID] - 1) / 2; early[k].append((np.sign(x["score"]) * (b[i, MID] / a[i, MID] - 1 - market(a, b)[0]) - h(a) + h(b)) * 1e4)
    o["entering sooner, bps a post (minutes after the jump check)"] = {k: [len(e), round(float(np.nanmean(e)), 1)] if e else [0, None] for k, e in early.items()}; o["alerts"] = len(lines(f"{d}/alerts.jsonl")); o["verify"] = json.load(open(f"{d}/verify.json")) if os.path.exists(f"{d}/verify.json") else None
    dump(f"{d}/status.json", o); print(json.dumps(o, indent=1)); return o


if __name__ == "__main__":
    d = os.path.expanduser(sys.argv[2])
    try:
        {"init": init, "snap": snap, "tick": tick, "verify": verify, "status": status}[sys.argv[1]](d)
    except Exception as e:
        alert(d, f"{sys.argv[1]} failed: {type(e).__name__}: {e}"); raise
