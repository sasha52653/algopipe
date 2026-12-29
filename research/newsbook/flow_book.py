"""The news_general_flow paper book (flow_book_protocol.json): news_general's entries with the flow exit, decided every hour.
Usage: flow_book.py init|tick|status DIR   (entries from ~/algopipe-news4/posts.jsonl, quotes from news_jump's recorder)"""
import csv, json, os, shutil, sys, time
import numpy as np, pandas as pd
import market as K
from core import Snaps, Closes, dump, add_line, lines, H4, MID, VLM, FLOOR
SRC = os.path.expanduser("~/algopipe-news4"); LIMIT, HEDGE_N, FLOW, DOWN, UP = 2880, 20, -.5, -.5, 1.0; key = lambda x: f'{x["source"]}|{x["id"]}|{x["coin"]}'


class C4(Closes):
    """The 4-hour closes only (the book decides every hour; volatility is of 4-hour closes)."""
    def add(self, t, mids, log=True):
        if t % H4 == 0: super().add(t, mids, log)


def bars(sym, n, T):
    """Closed hourly bars up to minute T, indexed by the minute they close."""
    r = K.get("fapi/v1/klines", symbol=sym, interval="1h", limit=n); x = pd.DataFrame([(int(k[0]) // 60000 + 60, float(k[4]), float(k[5]), float(k[9])) for k in r], columns=["t", "close", "vol", "tb"]).set_index("t"); return x[x.index <= T]


def measure(x, hed, entry, T, d):
    """(result in units against the hedge, flow z in the trade's direction) at hour T; None where it cannot be measured."""
    c = x.close; r = c.pct_change().clip(-.9, 3); unit = r.rolling(720, min_periods=168).std().get(entry, np.nan) * 24 ** .5
    if not (entry in c.index and T in c.index and np.isfinite(unit) and unit > 0): return None, None
    u = d * ((c[T] / c[entry] - 1) - ((1 + hed[(hed.index > entry) & (hed.index <= T)]).prod() - 1)) / unit; t_ = 2 * x.tb.rolling(12, min_periods=12).sum() / x.vol.rolling(12, min_periods=12).sum().where(lambda v: v > 0) - 1; z = ((t_ - t_.rolling(168, min_periods=72).mean()) / t_.rolling(168, min_periods=72).std()).get(T, np.nan); return float(u), (float(d * z) if np.isfinite(z) else None)


def init(d):
    assert not os.path.exists(f"{d}/start.json"), "already started"; now = int(time.time()) // 60; shutil.copy2(f"{SRC}/closes.jsonl", f"{d}/closes.jsonl"); dump(f"{d}/start.json", {"start": now, "start_T": now // 60 * 60, "first_entry": -(-now // H4) * H4, "code": open(f"{d}/code_commit").read().strip()}); dump(f"{d}/state.json", {}); print("start", time.strftime("%Y-%m-%d %H:%M", time.gmtime(now * 60)), "first entry", time.strftime("%Y-%m-%d %H:%M", time.gmtime(-(-now // H4) * H4 * 60)))


def tick(d):
    t0 = time.time(); now = int(t0) // 60; T = now // 60 * 60; st = json.load(open(f"{d}/start.json")); done = {x["T"] for x in lines(f"{d}/decisions.jsonl")}
    if T in done or T <= st["start_T"]: return
    if now - T > 40: K.alert(d, f"hour {T} skipped: {now - T} minutes late"); return
    while T % H4 == 0 and time.time() < T * 60 + 420 and not any(x["T"] == T for x in lines(f"{SRC}/decisions.jsonl")[-3:]): time.sleep(5)      # news_general decides its entries first
    posts = [x for x in lines(f"{SRC}/posts.jsonl") if "z" in x and x["entry"] >= st["first_entry"]]; state = json.load(open(f"{d}/state.json")); S = Snaps(K.SNAP); a, _ = S.near(T, (1, -1, 2), now + 2); live = [x for x in posts if x["entry"] < T < x["entry"] + LIMIT and key(x) not in state]; note = []
    if live and a is not None:
        try:
            sym = {K.asset(s): s for s in K.Market(d).symbols()}; vol = np.where(np.isfinite(a[:, MID]) & (np.nan_to_num(a[:, VLM]) >= FLOOR), np.nan_to_num(a[:, VLM]), 0); top = [S.coins[i] for i in np.argsort(-vol)[:HEDGE_N] if vol[i] > 0]; hr = pd.concat([bars(sym[c], 60, T).close.pct_change().clip(-.9, 3) for c in top if c in sym], axis=1).mean(axis=1); B = {}
            for x in live:
                c = x["coin"]
                if c not in sym: note.append(f"{c}: no Binance contract"); continue
                if c not in B: B[c] = bars(sym[c], 1000, T)
                u, f = measure(B[c], hr, x["entry"], T, float(np.sign(x["z"]))); out = u is not None and f is not None and f < FLOW and (u <= DOWN or u >= UP); add_line(f"{d}/checks.jsonl", {"T": T, "post": key(x), "hours": (T - x["entry"]) // 60, "u": None if u is None else round(u, 3), "flow": None if f is None else round(f, 3), "out": bool(out)})
                if out: state[key(x)] = {"T": T, "hours": (T - x["entry"]) // 60, "u": round(u, 3), "flow": round(f, 3)}
            dump(f"{d}/state.json", state)
        except Exception as e: K.alert(d, f"hour {T}: exits not checked ({type(e).__name__}: {e}); positions kept")
    for m in note: K.alert(d, f"hour {T}: {m}")
    traded = [(x["coin"], x["z"] if key(x) not in state else 0.0, x["entry"]) for x in posts if x["entry"] <= T < x["entry"] + LIMIT]; fill = int(time.time()) // 60 + 1
    while time.time() < fill * 60 + 5: time.sleep(1)
    S2 = Snaps(K.SNAP); news = K.Book(d, S2, C4(f"{d}/closes.jsonl", S2)).decide(T, fill - 1, traded, fill); print(time.strftime("%Y-%m-%d %H:%M", time.gmtime(T * 60)), f"trades in the window {len(traded)}, held {sum(z != 0 for _, z, _ in traded)}, checked {len(live)}, closed by the rule so far {len(state)}, filled {fill - T} min after the hour, {time.time() - t0:.0f} s | positions", {k: round(v, 4) for k, v in news.items()}, flush=True)


def status(d):
    st = json.load(open(f"{d}/start.json")); rd = lambda f: list(csv.DictReader(open(f))) if os.path.exists(f) else []; L = rd(f"{d}/ledger.csv"); t0 = str(np.datetime64(st["first_entry"], "m")).replace("T", " "); G = [x for x in rd(f"{SRC}/ledger.csv") if x["time"] > t0]; state = json.load(open(f"{d}/state.json")); D = lines(f"{d}/decisions.jsonl"); posts = [x for x in lines(f"{SRC}/posts.jsonl") if "z" in x and x["entry"] >= st["first_entry"]]
    def daily(R):
        o = {}
        for x in R: k = str(np.datetime64(x["time"], "m") - 1)[:10]; o[k] = o.get(k, 0.0) + float(x["net"])
        return o
    a, b = daily([x for x in L if x["time"] > t0]), daily(G); days = sorted(set(a) & set(b)); df = np.array([a[k] - b[k] for k in days]); t = float(df.mean() / df.std(ddof=1) * len(df) ** .5) if len(df) > 2 and df.std() > 0 else None; q = lambda R, k: round(sum(float(x[k]) for x in R) * 100, 3)
    o = {"since": time.strftime("%Y-%m-%d %H:%M", time.gmtime(st["start"] * 60)), "first entry": t0, "days": len(days), "hours decided": len(L), "net %": q(L, "net"), "news %": q(L, "news"), "hedge %": q(L, "hedge"), "funding %": q(L, "funding"), "cost %": q(L, "cost"), "news_general over the same closes, net %": q(G, "net"), "difference %": round(q(L, "net") - q(G, "net"), 3), "t of daily differences": round(t, 2) if t is not None else None, "trades": len(posts), "closed by the flow rule": len(state), "hours held by those": [v["hours"] for v in state.values()][-12:], "positions": {k: round(v, 4) for k, v in D[-1]["news"].items()} if D else {}, "verdict": "ADOPT" if t is not None and len(days) >= 60 and t >= 1.65 else "DROP" if t is not None and len(days) >= 30 and t <= -1.5 else "running", "alerts": len(lines(f"{d}/alerts.jsonl"))}
    dump(f"{d}/status.json", o); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    d_ = os.path.expanduser(sys.argv[2])
    try: {"init": init, "tick": tick, "status": status}[sys.argv[1]](d_)
    except Exception as e: K.alert(d_, f"{sys.argv[1]} failed: {type(e).__name__}: {e}"); raise
