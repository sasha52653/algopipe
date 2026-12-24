"""The news_general paper book (general_book_protocol.json): market.py's book with all sources, the general net and its stricter cut.
Usage: general_book.py init|close|verify|status DIR"""
import glob, json, os, re, sys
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


K.recent_posts, K.entering, K.score_posts = recent_posts, entering, score_posts
if __name__ == "__main__":
    d_ = os.path.expanduser(sys.argv[2]); f_ = f"{d_}/model/stocks.json"; STOCKS |= set(json.load(open(f_)))
    try: {"init": K.init, "close": K.close, "verify": K.verify, "status": K.status}[sys.argv[1]](d_)
    except Exception as e: K.alert(d_, f"{sys.argv[1]} failed: {type(e).__name__}: {e}"); raise
