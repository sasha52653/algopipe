"""Files of the dashboard: trades, posts, ledger (JSON with the code that made them) and hourly prices (CSV)."""
import json, re, pandas as pd
R = json.load(open("result.json")); M = json.load(open("m15.json")); iso = lambda m: pd.Timestamp(int(m) * 60, unit="s").strftime("%Y-%m-%dT%H:%MZ"); K = re.compile("upbit|bithumb", re.I)
def head(p):
    s = next((x for x in (p["title"].strip() or p["text"].strip()).split("\n") if len(re.sub(r"\W", "", x)) > 8), p["text"][:80]); m = re.match(r"\[(.{15,}?)\]", s); s = m.group(1) if m else re.sub(r"^(EquationNews AI \(No Accuracy Guaranteed\): )", "", s); s = re.sub(r"\s+", " ", s).strip(); return s if len(s) <= 170 else s[:170].rsplit(" ", 1)[0]
def body(p):
    s = re.sub(r"https?://\S+", "", p["text"]); s = re.sub(r"\s+", " ", s).strip(); h = head(p); s = s[s.find(h) + len(h):].lstrip("] .:") if h in s else s; return s[:200] + ("…" if len(s) > 200 else "")
nm = lambda s: s.replace("tg:", "").replace("binance:161", "Binance notices").replace("binance:48", "Binance notices").replace("okx:announcements-trading-updates", "OKX notices")
tr, po = [], []
for t in R["trades"]:
    first = [p for p in t["posts"] if p["T"] == t["open"]]; lead = max(first or t["posts"], key=lambda p: abs(p["score"]))
    tr.append(dict(id=t["id"], coin=t["coin"], side=t["side"], opened=iso(t["open"]), closed=iso(t["close"]), hours=t["hours"], entry=t["entry"], exit=t["exit"], move=t["move"], size=t["size"], result=round(t["result"], 3), costs=round(t["cost"] + t["funding"], 3), posts=len(t["posts"]), korean="yes" if any(K.search(p["title"] + p["text"]) for p in t["posts"]) else "no", headline=head(lead)))
    po += [dict(trade=t["id"], published=pd.Timestamp(p["ms"], unit="ms").strftime("%Y-%m-%dT%H:%M:%SZ"), decided=iso(p["T"]), source=nm(p["source"]), score=round(p["score"], 2), headline=head(p), excerpt=body(p), url=p["url"]) for p in t["posts"]]
c = 0; le = []
for x in R["ledger"]: c += x["net"]; le.append(dict(time=iso(x["T"]), total=round(c * 100, 3), **{k: round(x[k] * 100, 4) for k in ("net", "news", "hedge", "funding", "cost")}, size=round(x["size"] * 100, 1)))
code = [{"label": f, "value": open(f).read(), "type": "code", "lang": "python"} for f in ("month_trades.py", "fetch_hl.py")]; inp = [{"label": "Signals", "value": "Posts scored by the live book's code with the model trained to 24 November 2026"}, {"label": "Prices, funding, volume", "value": "Hyperliquid public API"}]
for n, r in (("trades", tr), ("posts", po), ("ledger", le)): json.dump({"rows": r, "meta": code + inp}, open(f"{n}.json", "w"), ensure_ascii=False)
o = []
for k, v in M.items():
    d = pd.DataFrame(v, columns=["t", "o", "h", "l", "c"]); d["b"] = d.t // 60 * 60; g = d.groupby("b").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index(); g = g[g.b <= pd.Timestamp("2026-12-30 04:00").value // (60 * 10**9)]; g.insert(0, "coin", k); g["b"] = g.b * 60; o.append(g)
P = pd.concat(o).rename(columns={"b": "time", "o": "open", "h": "high", "l": "low", "c": "close"}); P.to_csv("prices.csv", index=False, float_format="%.7g"); print(len(tr), len(po), len(le), len(P)); print(json.dumps(tr[14:17], ensure_ascii=False)[:900]); print(json.dumps(po[30:33], ensure_ascii=False)[:1200])
