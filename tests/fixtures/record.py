"""Re-record the adapter fixtures from the live APIs (run by hand; tests never touch the network).
  python tests/fixtures/record.py"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from bt.data.adapters.http import post_json, get_bytes
from bt.data.adapters import hyperliquid_api as hl, binance_archive as ba

D = os.path.dirname(os.path.abspath(__file__)); U = hl.URL
now = 1764460800000                                   # 2025-11-30 00:00 UTC, fixed so fixtures are stable
rec = {}
dexs = post_json(U, {"type": "perpDexs"}); rec["perpDexs"] = dexs[:2]
m, c = post_json(U, {"type": "metaAndAssetCtxs", "dex": ""}); keep = [i for i, u in enumerate(m["universe"]) if u["name"] in ("BTC", "ETH", "LUNA")]
rec["metaAndAssetCtxs:"] = [{"universe": [m["universe"][i] for i in keep]}, [c[i] for i in keep]]
name = dexs[1]["name"]; m, c = post_json(U, {"type": "metaAndAssetCtxs", "dex": name})
rec[f"metaAndAssetCtxs:{name}"] = [{"universe": m["universe"][:2]}, c[:2]]
m, c = post_json(U, {"type": "spotMetaAndAssetCtxs"}); pairs = [u for u in m["universe"] if u["name"] in ("PURR/USDC", "@107")]
toks = {t for u in pairs for t in u["tokens"]}
rec["spotMetaAndAssetCtxs"] = [{"universe": pairs, "tokens": [t for t in m["tokens"] if t["index"] in toks]}, [x for x in c if x.get("coin") in ("PURR/USDC", "@107")]]
rec["candleSnapshot:BTC:4h"] = post_json(U, {"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "4h", "startTime": now - 10 * 4 * 3600000, "endTime": now}})
rec["fundingHistory:BTC"] = post_json(U, {"type": "fundingHistory", "coin": "BTC", "startTime": now - 6 * 3600000, "endTime": now})
rec["l2Book:BTC"] = post_json(U, {"type": "l2Book", "coin": "BTC"})
json.dump(rec, open(os.path.join(D, "hyperliquid.json"), "w"), indent=0)
for name, url in (("binance_klines_BTCUSDT_4h_2025-10.zip", f"{ba.BASE}/{ba.ROOT['perp']}/BTCUSDT/4h/BTCUSDT-4h-2025-10.zip"),
                  ("binance_funding_BTCUSDT_2025-10.zip", f"{ba.BASE}/{ba.ROOT['funding']}/BTCUSDT/BTCUSDT-fundingRate-2025-10.zip")):
    open(os.path.join(D, name), "wb").write(get_bytes(url))
print(sorted(os.listdir(D)))
