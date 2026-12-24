"""Five further Telegram channels (candidates_2026-12-24.json; the user's yes of 24 Dec 2026), kept apart from text/raw because the running news books read every file there. Same storage format as textsrc.py.
Usage: more.py backfill OUT [CHANNEL ...] | more.py collect OUT"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import textsrc as X, pandas as pd
CH = ["NewListingsFeed", "hyperliquid_announcements", "lookonchainchannel", "CoinnessGL", "marketfeed"]; FROM = {"marketfeed": "2024-01-01"}                         # marketfeed posts 250+ a day, mostly macro: only the Hyperliquid years
X.SOURCES = {f"tg:{c}": ("telegram", c) for c in CH}; X.PAUSE["telegram"] = 1.0; mode, out = sys.argv[1], os.path.expanduser(sys.argv[2]); os.makedirs(out, exist_ok=True)
if mode == "collect": X.PATIENT = False; X.collect(out)
elif mode == "segment":                                                       # more.py segment OUT CHANNEL BEFORE_ID FROM_DATE: one stretch of a long history, in an OUT of its own
    import json; c, b, d = sys.argv[3:6]; f = f"{out}/state/tg__{c}.json"; os.makedirs(f"{out}/state", exist_ok=True); X.TG_CUTOFF = pd.Timestamp(d).value // 10**6
    if not os.path.exists(f): json.dump({"before": int(b)}, open(f, "w"))
    X.backfill(out, [f"tg:{c}"])
else:
    for c in sys.argv[3:] or CH: X.TG_CUTOFF = pd.Timestamp(FROM.get(c, "2021-01-01")).value // 10**6; X.backfill(out, [f"tg:{c}"])
    X.log(out, "ALL BACKFILLED")
