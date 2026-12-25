"""The news_general paper book (general_book_protocol.json): market.py's book with all sources, the general net and its stricter cut.
Usage: general_book.py init|close|verify|status DIR"""
import glob, json, os, re, sys, time
import market as K
from core import read_post
RAW = (os.path.expanduser("~/algopipe-research/text/raw"), os.path.expanduser("~/algopipe-research/text_more/raw"))
NEW = {"tg:CoinnessGL", "tg:NewListingsFeed", "tg:lookonchainchannel", "tg:hyperliquid_announcements", "tg:marketfeed"}
MACHINE = re.compile(r"rises? above|falls? below|(?:risen|fallen|up|down) [\d.,]+% in the past \d+|liquidat\w+ (?:in the past|breakdown)|futures liquidations|worth of futures liquidated|long[-/ ]?short ratio|transferred (?:from|to)|\bminted\]|Season Index|Live Feed|stocks? (?:indexes |markets? )?(?:open|close)|Key economic events|spot (?:BTC|ETH|SOL|XRP|Bitcoin|Ethereum) ETFs? (?:see|record|log|post)", re.I)      # as in sources/news_more.py
STOCKS = set(); _recent, _entering, _score = K.recent_posts, K.entering, K.score_posts


def tail(f, size=4_000_000):
    """The last posts of a collector file."""
    n = os.path.getsize(f)
    with open(f, "rb") as h: h.seek(max(n - size, 0)); b = h.read().split(b"\n")[0 if n <= size else 1:]
    for x in b:
        if x.strip():
            try: yield json.loads(x)
            except ValueError: continue


def recent_posts(T, now_ms, source=None):
    if source is None: source = [p for d in RAW for f in sorted(glob.glob(f"{d}/*.jsonl")) for p in tail(f) if p.get("first_seen_ms") and p["first_seen_ms"] <= now_ms]
    return _recent(T, now_ms, source)


def entering(ps, T, uni):
    """The present sources as in news_market; a new channel's post is a repeat if any source had its headline in the 24 hours before."""
    out, drop = _entering([p for p in ps if p["source"] not in NEW], T, uni); seen = {}
    for p in ps:
        new = p["source"] in NEW; mine = new and p["published_ms"] > (T - K.H4 - 3) * 60_000; full = ((p.get("title") or "") + "\n" + (p.get("text") or "")).strip(); first = full.split("\n")[0]
        x = "edited" if new and p.get("edited") else "machine-made" if new and (MACHINE.search(full[:200]) or (p["source"] == "tg:CoinnessGL" and MACHINE.search(first))) else read_post(p, uni)
        if isinstance(x, str): drop += [(p, x)] if mine else []; continue
        coins, head, full = x; prev = seen.get(head); seen[head] = p["published_ms"]
        if mine: (drop.append((p, "repeat")) if prev is not None and p["published_ms"] - prev < 86_400_000 else out.append((p, coins, full)))
    return sorted(out, key=lambda r: r[0]["published_ms"]), drop


def score_posts(d, T, rows, *a, **k):
    out = _score(d, T, rows, *a, **k)
    for o in out:
        if o["coin"] in STOCKS: o.pop("z", None); o["drop"] = "tokenised stock"
    return out


KOREAN, LISTING = re.compile(r"(?i)upbit|bithumb"), re.compile(r"(?i)\blist(?:s|ed|ing)?\b|will add|korean won"); key = lambda x: f"{x['source']}:{x['id']}"


def edited_later(d, posts, now_ms):
    """Was a traded Telegram post edited after it was seen? Asked once, a day after publication, kept in edited.json (None: no longer shown)."""
    f = f"{d}/edited.json"; E = json.load(open(f)) if os.path.exists(f) else {}
    for p in posts:
        if key(p) in E or not p["source"].startswith("tg:") or now_ms - p["published_ms"] < 86_400_000: continue
        try:
            import textsrc
            E[key(p)] = {x["id"]: x["edited"] for x in textsrc.telegram(p["source"][3:], int(p["id"]) + 1)}.get(str(p["id"]))
        except Exception: continue
    json.dump(E, open(f, "w")); return E


def breakdown(d, now_ms):
    """Where the result comes from (the audit of 25 December 2026): each coin's position times its 4-hour return, before hedge, funding and costs. Reporting only."""
    P, D = K.lines(f"{d}/posts.jsonl"), K.lines(f"{d}/decisions.jsonl"); C = {x["t"]: x["mid"] for x in K.lines(f"{d}/closes.jsonl")}; tr = [x for x in P if "z" in x]; E = edited_later(d, tr, now_ms); B = {}; kor = lambda x: bool(KOREAN.search(x["text"]) and LISTING.search(x["text"]))
    def add(k, v): b = B.setdefault(k, [0, 0.0]); b[0] += 1; b[1] += v
    for a, b in zip(D, D[1:]):
        for c, w in a["news"].items():
            m0, m1 = C.get(a["T"], {}).get(c), C.get(b["T"], {}).get(c)
            if not m0 or not m1: continue
            v = w * (m1 / m0 - 1) * 100; run = [x for x in tr if x["coin"] == c and x["entry"] <= a["T"] < x["entry"] + K.HOLD]; add("Korean listings" if any(map(kor, run)) else "ETH" if c == "ETH" else "other coins", v); add("longs" if w > 0 else "shorts", v)
            if any(E.get(key(x)) for x in run): add("posts edited later", v)
    sc = [x for x in P if "score" in x]; sh = len(tr) / len(sc) if sc else None; kind = lambda x: "Korean listings" if kor(x) else "ETH" if x["coin"] == "ETH" else "other coins"
    return {"result by part, % of the book, before hedge, funding and costs (coin periods, sum)": {k: [n, round(v, 3)] for k, (n, v) in sorted(B.items())}, "traded posts": {k: sum(kind(x) == k for x in tr) for k in ("Korean listings", "ETH", "other coins")} | {"longs": sum(x["z"] > 0 for x in tr), "shorts": sum(x["z"] < 0 for x in tr), "edited later": sum(E.get(key(x)) is True for x in tr), "checked for edits": sum(key(x) in E for x in tr)},
            "scored": len(sc), "above the threshold": len(tr), "share": round(sh, 3) if sc else None, "share expected": "0.05 to 0.15", "warning": "the threshold lets through too many or too few posts" if len(sc) >= 200 and not .05 <= sh <= .15 else None}


def status(d): K.status(d); o = breakdown(d, int(time.time() * 1000)); K.dump(f"{d}/breakdown.json", o); print(json.dumps(o, indent=1, ensure_ascii=False))


K.recent_posts, K.entering, K.score_posts = recent_posts, entering, score_posts
if __name__ == "__main__":
    d_ = os.path.expanduser(sys.argv[2]); f_ = f"{d_}/model/stocks.json"; STOCKS |= set(json.load(open(f_)))
    try: {"init": K.init, "close": K.close, "verify": K.verify, "status": status}[sys.argv[1]](d_)
    except Exception as e: K.alert(d_, f"{sys.argv[1]} failed: {type(e).__name__}: {e}"); raise
