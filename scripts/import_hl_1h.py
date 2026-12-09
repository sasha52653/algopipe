"""Hyperliquid 1h bars rebuilt from the asset-context archive (~/hl-archive/asset_ctxs: snapshots every minute, about
every four minutes from late 2026): open, high, low, close of the mark price per hour. Usage: import_hl_1h.py STORE ARCHIVE [YYYYMM YYYYMM]"""
import sys, time
from bt.data.store import Store
from bt.data import importers as IM
st = Store(sys.argv[1]); months = tuple(sys.argv[3:5]) if len(sys.argv) >= 5 else None
print(IM.import_hl_bars_archive(st, sys.argv[2], bar="1h", months=months, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)))
