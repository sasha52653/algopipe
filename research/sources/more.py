"""Five further Telegram channels (candidates_2026-12-24.json; the user's yes of 24 Dec 2026), kept apart from text/raw because the running news books read every file there. Same storage format as textsrc.py.
Usage: more.py backfill OUT [CHANNEL ...] | more.py collect OUT"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import textsrc as X, pandas as pd
CH = ["NewListingsFeed", "hyperliquid_announcements", "lookonchainchannel", "CoinnessGL", "marketfeed"]; FROM = {"marketfeed": "2024-01-01"}                         # marketfeed posts 250+ a day, mostly macro: only the Hyperliquid years
X.SOURCES = {f"tg:{c}": ("telegram", c) for c in CH}; X.PAUSE["telegram"] = 1.0; mode, out = sys.argv[1], os.path.expanduser(sys.argv[2]); os.makedirs(out, exist_ok=True)
if mode == "collect": X.PATIENT = False; X.collect(out)
else:
    for c in sys.argv[3:] or CH: X.TG_CUTOFF = pd.Timestamp(FROM.get(c, "2021-01-01")).value // 10**6; X.backfill(out, [f"tg:{c}"])
    X.log(out, "ALL BACKFILLED")
