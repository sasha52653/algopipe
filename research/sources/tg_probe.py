"""Look at public Telegram channels through their web preview (t.me/s/NAME): do they exist, how big, how busy, what do they post, who do they forward and link to. Reads one page a channel, about one request a second.
Usage: tg_probe.py OUT_JSON NAME [NAME ...]   (adds to OUT_JSON)"""
import html, json, os, re, sys, time; sys.path.insert(0, os.path.expanduser("~/algopipe-research/text/code")); import textsrc as X; X.PATIENT = False
out, names = os.path.expanduser(sys.argv[1]), sys.argv[2:]; D = json.load(open(out)) if os.path.exists(out) else {}; low = {k.lower() for k in D}
num = lambda s: float(s[:-1]) * {"K": 1e3, "M": 1e6}[s[-1]] if s[-1] in "KM" else float(s)
for n in names:
    if n.lower() in low: continue
    try: b = X.http(f"https://t.me/s/{n}")
    except Exception as e: print(n, "failed", str(e)[:60]); time.sleep(5); continue
    p = (b or b"").decode("utf-8", "replace"); m = re.search(r'<div class="tgme_header_title[^"]*"[^>]*>(.*?)</div>', p, re.S) or re.search(r'property="og:title" content="([^"]*)"', p); sub = re.search(r'<span class="counter_value">([\d.KM]+)</span>\s*<span class="counter_type">subscriber', p); keep = X.http; X.http = lambda *a, **k: b; it = X.telegram(n); X.http = keep; now = time.time() * 1000; days = (it[0]["published_ms"] - it[-1]["published_ms"]) / 864e5 if len(it) > 1 else 0; fw = [i["extra"]["forwarded_from"] for i in it if i["extra"].get("forwarded_from")]; tl = sorted({z for i in it for l in i["extra"]["links"] for z in re.findall(r"t\.me/(?:s/)?([A-Za-z]\w{4,31})", l)} | {z for i in it for z in re.findall(r"(?<!\w)@([A-Za-z]\w{4,31})", i["text"])})
    D[n] = {"title": X._clean(m.group(1)) if m else None, "subs": num(sub.group(1)) if sub else None, "posts": len(it), "last_h": round((now - it[0]["published_ms"]) / 36e5, 1) if it else None, "per_day": round((len(it) - 1) / max(days, .02), 1) if len(it) > 1 else 0, "forwards": fw[:5], "links": tl[:12], "sample": [i["text"].replace("\n", " ")[:110] for i in it[:3]]}; low.add(n.lower()); time.sleep(1.1)
json.dump(D, open(out, "w"), ensure_ascii=False, indent=0)
for n in names:
    d = D.get(n)
    if d and d["posts"]: print(f"{n:28s} | {str(d['title'])[:34]:34s} | subs {d['subs'] or 0:>9.0f} | last {d['last_h']:>7}h | {d['per_day']:>6}/day | {d['sample'][0][:90]}")
print("no public feed:", [n for n in names if n in D and not D[n]["posts"]])
