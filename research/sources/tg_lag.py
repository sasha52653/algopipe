"""How long after publication does Telegram's web page show a post? Polls one busy channel. Usage: tg_lag.py CHANNEL SECONDS EVERY"""
import os, sys, time; sys.path.insert(0, os.path.expanduser("~/algopipe-research/text_more/code")); import textsrc as X; X.PATIENT = False; ch, n, ev = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); seen = {i["id"] for i in X.telegram(ch)}; t0 = time.time(); lag = []
while time.time() - t0 < n:
    time.sleep(ev)
    try: it = X.telegram(ch)
    except Exception: continue
    for i in it:
        if i["id"] not in seen: seen.add(i["id"]); lag.append(round(time.time() - i["published_ms"] / 1000, 1))
print(ch, "new posts", len(lag), "seconds from publication to the page:", sorted(lag))
