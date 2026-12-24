"""After types_protocol.json: selling listings for 24 hours by exchange, before and after July 2025, coins on Hyperliquid or not. Usage: types_where.py EMBED_DIR"""
import json, os, sys, numpy as np, pandas as pd
O = os.path.expanduser("~/algopipe-research/text_more/test"); E = os.path.expanduser(sys.argv[1]); DAY = 86400 * 10**9; R = pd.read_parquet(f"{O}/rows.parquet"); R["jump"] = pd.read_parquet(f"{O}/feat.parquet", columns=["jump"]).jump.to_numpy(); hl = set(json.load(open(f"{E}/hlmin/names.json"))); x = R.raw.str.lower(); has = x.str.contains; L = has(r"\blist(?:s|ed|ing)?\b|addition of the korean won") & ~has("delist|suspend|volume"); R["ex"] = np.select([L & has("upbit"), L & has("bithumb"), L & has("coinbase|robinhood"), L & has("binance"), L & has("bybit|okx|kraken|kucoin|bitget|gate")], ["Upbit", "Bithumb", "Coinbase/Robinhood", "Binance", "other"], ""); bad = np.load(f"{O}/strong.npz")["bad"][-len(R):]
R = R[(R.ex != "") & (R["T"] >= pd.Timestamp("2024-01-01").value) & ~bad]; R["ret"] = np.clip(R.y4 * R.vol * 6 ** .5, -.3, .3) * 1e4; R = R.sort_values("pub").drop_duplicates(["ex", "asset", "T"]); R["hl"] = R.asset.isin(hl); cut = pd.Timestamp("2025-07-01").value


def s(q):
    if len(q) < 5: return f"{len(q)} trades"
    p = -q.ret - 30; g = p.groupby(q["T"] // DAY).mean(); return f"{len(q)} trades {p.mean():+.0f} (t {g.mean() / g.std() * len(g) ** .5:.1f}), wins {(p > 0).mean():.2f}"


for ex in ("Upbit", "Bithumb", "Coinbase/Robinhood", "Binance", "other"):
    for h in (True, False):
        q = R[(R.ex == ex) & (R.hl == h)]; j = q[q.jump >= 2]; print(f"{ex:19s}", "on HL " if h else "not HL", "| all, to June 2025:", s(q[q["T"] < cut]), "; after:", s(q[q["T"] >= cut]), "| jumped, to June 2025:", s(j[j["T"] < cut]), "; after:", s(j[j["T"] >= cut]))
