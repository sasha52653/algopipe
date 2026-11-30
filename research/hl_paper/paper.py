"""Paper forward test of the HL strategies. Run every 4h shortly after the bar close:
    python3 paper.py            -> appends to state/decisions.jsonl and state/pnl.csv, rewrites README.md and state/summary.json

Books (all frozen as validated in the research bundle):
  top5       model C, top/bottom 5, equal weight, 72h staggered (18 sub-books)
  top5_stop  same, each short closed after a 2.5-sigma adverse move
  neutral    model C, per-volatility-bucket long/short, inverse-vol, dollar/BTC/alt neutral, 72h staggered
  listing    short perps listed 1-30 days ago (24h volume >= $1M), equal weight -0.5, +0.5 BTC, 40%/3-day stop
  carry      short 0.5 BTC + 0.5 ETH HL perp, long the same amount of Binance spot

Accounting per book, bar t -> t+1: positions decided at close t earn the HL close-to-close return, pay HL funding settled
in (t, t+1], and pay costs on the change in positions at t (logged as turnover; net shown at 7.5 and 10.4 bps per side).
Decisions are logged when made; a bar is 'backfilled' if a run was missed and its decision was reconstructed later.
"""
import json, os, sys, time, urllib.request
import numpy as np, pandas as pd, lightgbm as lgb
import core as C

HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.environ.get("PAPER_STATE", f"{HERE}/state")
HL, BN, BS = "https://api.hyperliquid.xyz/info", "https://www.binance.com/fapi/v1/klines", "https://data-api.binance.vision/api/v3/klines"
HIST_DAYS, BAR = 100, pd.Timedelta(hours=4)
BOOKS = ["top5", "top5_stop", "neutral", "listing", "carry"]
COSTS = {"cost_7.5bp": 7.5e-4, "cost_10.4bp": 10.4e-4}
MAP = json.load(open(f"{HERE}/model/map.json"))                    # HL coin -> Binance USD-M symbol


def get(url, data=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                         headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:
            err = e; time.sleep(1 + 2 * k)
    raise RuntimeError(f"{url} failed: {err}")


def hl(body): return get(HL, body)


# ------------------------------------------------------------------------------------------------ data
def load_market(now):
    meta = hl({"type": "meta"})
    coins = [u["name"] for u in meta["universe"] if not u.get("isDelisted")]
    t0 = int((now - pd.Timedelta(days=HIST_DAYS)).timestamp() * 1000); t1 = int(now.timestamp() * 1000)
    frames = {k: {} for k in "chlv"}
    for c in coins:
        rows = hl({"type": "candleSnapshot", "req": {"coin": c, "interval": "4h", "startTime": t0, "endTime": t1}}); time.sleep(0.05)
        if not rows: continue
        idx = pd.to_datetime([r["t"] + 4 * 3600 * 1000 for r in rows], unit="ms", utc=True)          # bar CLOSE time
        for k in "chlv": frames[k][c] = pd.Series([float(r[k]) for r in rows], index=idx)
    out = {k: pd.DataFrame(v).sort_index() for k, v in frames.items()}
    last_closed = now.floor("4h")
    full = pd.date_range(out["c"].index[0], last_closed, freq="4h")
    out = {k: v[~v.index.duplicated()].reindex(full) for k, v in out.items()}
    close = out["c"]; first, last = close.notna().idxmax(), close.notna()[::-1].idxmax()
    live = pd.DataFrame({c: (close.index >= first[c]) & (close.index <= last[c]) for c in close.columns}, index=close.index)
    close = close.ffill().where(live)
    return close, out["h"].fillna(close).where(live), out["l"].fillna(close).where(live), out["v"].fillna(0.0).where(live)


def binance_flow(P):
    v, tb, cnt = (pd.DataFrame(np.nan, index=P.idx, columns=P.assets) for _ in range(3))
    for c in P.assets:
        s = MAP.get(c)
        if not s: continue
        try:
            rows = get(f"{BN}?symbol={s}&interval=4h&limit=1000&endTime={int(P.idx[-1].timestamp() * 1000) - 1}"); time.sleep(0.05)
        except RuntimeError:
            continue
        idx = pd.to_datetime([r[0] + 4 * 3600 * 1000 for r in rows], unit="ms", utc=True)
        d = pd.DataFrame({"v": [float(r[5]) for r in rows], "tb": [float(r[9]) for r in rows], "n": [float(r[8]) for r in rows]}, index=idx)
        d = d[~d.index.duplicated()].reindex(P.idx)                                                   # exact bar-close alignment, no fill
        v[c], tb[c], cnt[c] = d["v"], d["tb"], d["n"]
    return v, tb, cnt


def listing_dates(coins):
    p = f"{ST}/listings.json"; known = json.load(open(p)) if os.path.exists(p) else {}
    for c in coins:
        if c in known: continue
        rows = hl({"type": "candleSnapshot", "req": {"coin": c, "interval": "1d", "startTime": 1672531200000, "endTime": int(time.time() * 1000)}})
        known[c] = int(rows[0]["t"]) if rows else None; time.sleep(0.05)
    json.dump(known, open(p, "w"), indent=0)
    return {c: (pd.Timestamp(v, unit="ms", tz="UTC") if v else None) for c, v in known.items()}


def funding(coins, a, b):
    """Per-coin funding rate summed by bar close: rates settled in (bar-4h, bar]."""
    out = {}
    for c in coins:
        rows = hl({"type": "fundingHistory", "coin": c, "startTime": int(a.timestamp() * 1000) - 3600 * 1000, "endTime": int(b.timestamp() * 1000) + 3600 * 1000}); time.sleep(0.05)
        s = pd.Series({pd.Timestamp(r["time"] // 3600000 * 3600000, unit="ms", tz="UTC"): float(r["fundingRate"]) for r in rows or []}, dtype=float)
        out[c] = s.groupby(s.index.ceil("4h")).sum() if len(s) else s
    return out


def spot(sym, idx):
    rows = get(f"{BS}?symbol={sym}&interval=4h&limit=1000&endTime={int(idx[-1].timestamp() * 1000) - 1}")
    s = pd.Series([float(r[4]) for r in rows], index=pd.to_datetime([r[0] + 4 * 3600 * 1000 for r in rows], unit="ms", utc=True))
    return s[~s.index.duplicated()].reindex(idx)


# ------------------------------------------------------------------------------------------------ signals and books
def predictions(P, F, bars):
    meta = json.load(open(f"{HERE}/model/modelC_meta.json")); names = meta["features"]
    boosters = [lgb.Booster(model_file=f"{HERE}/model/modelC_seed{s}.txt") for s in (0, 1, 2)]
    pred = np.full((len(P.idx), len(P.assets)), np.nan); el = P.elig.values
    for t in bars:
        ai = np.nonzero(el[t])[0]
        if not len(ai): continue
        X = np.column_stack([F[n].values[t, ai] for n in names]).astype(np.float64); X[~np.isfinite(X)] = np.nan
        pred[t, ai] = np.mean([b.predict(X) for b in boosters], axis=0)
    return pred


def books(P, pred, first_ts):
    T_ = len(P.idx); a0 = T_ - 40
    Sg = C.bucket_demean(P, pred)
    W = {"top5": C.overlap(C.book_top5(P, Sg), C.H), "neutral": C.overlap(C.book_bucketed(P, Sg), C.H)}
    W["top5_stop"], _ = C.stopped_book(P, Sg, a0, T_, k=2.5, sides=("short",))
    W["listing"], _, _ = C.listing_book(P, first_ts, 1, 30, "btc", 0.40, 1e6)
    Wc = np.zeros((T_, len(P.assets))); Wc[:, P.assets.index("BTC")] = -0.5; Wc[:, P.assets.index("ETH")] = -0.5
    W["carry"] = Wc
    return W


# ------------------------------------------------------------------------------------------------ ledger
def read_decisions():
    p = f"{ST}/decisions.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def main():
    os.makedirs(ST, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    close, high, low, vol = load_market(now)
    P = C.LivePanel(close, high, low, vol); P = C.extend(P)
    v, tb, cnt = binance_flow(P); F = C.portable_features(P, v, tb, cnt)
    T_ = len(P.idx); bars = list(range(T_ - 80, T_))
    pred = predictions(P, F, bars)
    first_ts = listing_dates(P.assets)
    W = books(P, pred, first_ts)
    dec = read_decisions(); done = {d["t"] for d in dec}
    capped = set(hl({"type": "perpsAtOpenInterestCap"}) or [])
    last_dec = pd.Timestamp(dec[-1]["t"]) if dec else P.idx[-1 - int(os.environ.get("PAPER_TEST_BACK", "0"))]
    new = []
    for t in range(T_ - 40, T_):
        ts = P.idx[t]
        if ts < last_dec or str(ts) in done: continue
        held_now = {P.assets[j] for b in BOOKS for j in np.nonzero(np.abs(W[b][t]) > 1e-9)[0]}
        row = {"t": str(ts), "logged_at": str(now), "mode": "live" if t == T_ - 1 else "backfilled", "held_at_oi_cap": sorted(held_now & capped),
               "books": {b: {P.assets[j]: round(float(W[b][t, j]), 6) for j in np.nonzero(np.abs(W[b][t]) > 1e-9)[0]} for b in BOOKS}}
        new.append(row)
    with open(f"{ST}/decisions.jsonl", "a") as f:
        for r in new: f.write(json.dumps(r) + "\n")
    dec += new
    # book P&L for every decision whose next bar has closed and is not booked yet
    pp = f"{ST}/pnl.csv"; pnl = pd.read_csv(pp) if os.path.exists(pp) else pd.DataFrame(columns=["t", "book"])
    booked = set(zip(pnl["t"].astype(str), pnl["book"])) if len(pnl) else set()
    todo = [d for d in dec if pd.Timestamp(d["t"]) + BAR <= P.idx[-1] and (d["t"], "top5") not in booked]
    rows = []
    if todo:
        held = sorted({c for d in todo for b in BOOKS for c in d["books"][b]} | {"BTC", "ETH"})
        fund = funding(held, pd.Timestamp(todo[0]["t"]), pd.Timestamp(todo[-1]["t"]) + BAR)
        spx = {c: spot(f"{c}USDT", P.idx) for c in ("BTC", "ETH")}
        prev = {d["t"]: d for d in dec}
        for d in todo:
            t0 = pd.Timestamp(d["t"]); t1 = t0 + BAR; pd_ = prev.get(str(t0 - BAR))
            for b in BOOKS:
                w = d["books"][b]; wp = pd_["books"][b] if pd_ else {}
                gross = sum(wt * (P.close.at[t1, c] / P.close.at[t0, c] - 1) for c, wt in w.items() if np.isfinite(P.close.at[t1, c] / P.close.at[t0, c]))
                fu = -sum(wt * float(fund.get(c, pd.Series(dtype=float)).get(t1, 0.0)) for c, wt in w.items())
                if b == "carry":
                    gross += sum(0.5 * (spx[c].at[t1] / spx[c].at[t0] - 1) for c in ("BTC", "ETH"))
                turn = sum(abs(w.get(c, 0.0) - wp.get(c, 0.0)) for c in set(w) | set(wp)) if pd_ or b != "carry" else 0.0
                if b == "carry" and not pd_: turn = 1.0 + 1.0                                                 # first entry: perp and spot legs
                rows.append({"t": d["t"], "book": b, "mode": d["mode"], "gross": gross, "funding": fu, "turnover": turn,
                             **{k: gross + fu - c * turn for k, c in COSTS.items()}})
    if rows:
        pnl = pd.concat([pnl, pd.DataFrame(rows)], ignore_index=True); pnl.to_csv(pp, index=False)
    report(pnl, dec, now)
    print("decisions logged", len(new), "| bars booked", len(rows) // len(BOOKS), "| last bar", P.idx[-1])


def report(pnl, dec, now):
    lines = ["# HL paper forward test", "", f"Updated {now:%Y-%m-%d %H:%M} UTC. Started {dec[0]['t'][:16] if dec else '-'} UTC. "
             "Positions are decided at each 4h close from data available then; P&L uses HL prices and funding.", ""]
    summ = {"updated": str(now), "books": {}}
    if len(pnl):
        lines += ["| book | bars | net % (7.5 bp) | net % (10.4 bp) | funding % | max DD % (7.5 bp) | backfilled bars |", "|---|---|---|---|---|---|---|"]
        for b in BOOKS:
            x = pnl[pnl.book == b]
            if not len(x): continue
            eq = x["cost_7.5bp"].cumsum(); dd = float((eq.cummax() - eq).max() * 100) if len(eq) else 0.0
            s = {"bars": len(x), "net_7.5bp_pct": round(float(x["cost_7.5bp"].sum() * 100), 2), "net_10.4bp_pct": round(float(x["cost_10.4bp"].sum() * 100), 2),
                 "funding_pct": round(float(x["funding"].sum() * 100), 2), "maxdd_pct": round(dd, 2), "backfilled": int((x["mode"] == "backfilled").sum())}
            summ["books"][b] = s
            lines.append(f"| {b} | {s['bars']} | {s['net_7.5bp_pct']:+.2f} | {s['net_10.4bp_pct']:+.2f} | {s['funding_pct']:+.2f} | {s['maxdd_pct']:.2f} | {s['backfilled']} |")
        d = pnl.assign(day=pd.to_datetime(pnl["t"]).dt.floor("1D")).pivot_table(index="day", columns="book", values="cost_7.5bp", aggfunc="sum")
        lines += ["", "Daily net % (7.5 bp):", "", "| day | " + " | ".join(d.columns) + " |", "|---" * (len(d.columns) + 1) + "|"]
        for day, r in d.tail(30).iterrows():
            lines.append(f"| {day:%Y-%m-%d} | " + " | ".join(f"{100 * v:+.2f}" if np.isfinite(v) else "" for v in r.values) + " |")
    if dec:
        last = dec[-1]; lines += ["", f"Latest positions ({last['t'][:16]} UTC):", ""]
        for b in ("top5_stop", "listing"):
            w = last["books"][b]; lines.append(f"- {b}: " + ", ".join(f"{c} {v:+.3f}" for c, v in sorted(w.items(), key=lambda x: -x[1])))
    open(os.environ.get("PAPER_README", f"{HERE}/README.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summ, open(f"{ST}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
