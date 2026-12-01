"""Independent check of backtest runs. This file imports nothing from bt: it reads the raw Parquet files of the
snapshot a run used (or downloads prices and funding again from the exchange), applies each strategy's rule in a plain
bar-by-bar loop written from the documented conventions, and compares every bar with the run's ledger.

  python3 scripts/verify_independent.py --runs RUNS_DIR --store STORE name=run_id[:kind] ... [--api]

kinds (default: the name): btc_cross, btc_hold, btc_cross_maker, hl_eth_trend, hl_momentum, hl_momentum_stop
--api: for btc_cross, btc_hold and hl_eth_trend also recompute from data fetched now from Binance / Hyperliquid.

Conventions being checked (README and design doc):
  * a bar is named by its close time T and covers (T - bar, T]; a missing close inside a history keeps the last price
  * a decision at close T fills at close T; the position is then held over (T, T + bar]
  * ledger row T: gross = position held over the bar x close-to-close return; costs of the trade made at the previous
    close; funding = -position x sum of the rates settled in (T - bar, T] (settlement times rounded to the minute)
  * weights are on a fixed capital of 1: P&L adds up, no compounding; decisions start hold_bars + 1 bars before --from
  * taker cost = fee + slippage per unit traded; maker: limit at close -/+ offset x sigma, filled only if the next bar
    trades through it by through_bps, at the limit price, maker fee; fallback to taker after N unfilled bars
"""
import argparse, glob, json, os, sys, time, urllib.request
import numpy as np, pandas as pd

BAR = 4 * 3600 * 10**9
MIN = 60 * 10**9
SRC = {"binance": "binance_archive", "hyperliquid": "hyperliquid_api"}


def ns(s):
    return int(pd.Timestamp(s, tz="UTC").value)


# ------------------------------------------------------------------------------------------------ data, two sources
def from_store(store, snapshot, venue, instruments, t0, t1):
    """close/high/low per bar and funding per bar, straight from the snapshot's Parquet files."""
    root = os.path.join(store, "snapshots", snapshot, "raw", SRC[venue])
    def read(table, sub, cols):
        parts = [pd.read_parquet(f, columns=cols, filters=[("instrument", "in", instruments)]) for f in sorted(glob.glob(os.path.join(root, table, sub, "*.parquet")))]
        d = pd.concat(parts, ignore_index=True)
        return d.drop_duplicates(["time", "instrument"], keep="last")
    bars = read("bars", "4h", ["time", "instrument", "high", "low", "close"]); fund = read("funding", "-", ["time", "instrument", "rate"])
    return grid(bars, fund, instruments, t0, t1)


def grid(bars, fund, instruments, t0, t1):
    times = t0 + BAR * np.arange((t1 - t0) // BAR + 1, dtype=np.int64)
    out = {}
    for name in ("close", "high", "low"):
        w = bars.pivot(index="time", columns="instrument", values=name).reindex(index=times, columns=instruments)
        out[name] = w
    c = out["close"]; has = c.notna()
    live = has.cumsum().gt(0) & has[::-1].cumsum()[::-1].gt(0)                 # between an instrument's first and last bar
    filled = c.ffill().where(live)
    out["high"] = out["high"].fillna(filled).where(live); out["low"] = out["low"].fillna(filled).where(live); out["close"] = filled
    f = fund.copy(); f["time"] = (f["time"] + MIN // 2) // MIN * MIN            # settlement time to the nearest minute
    f["bar"] = -(-f["time"] // BAR) * BAR                                       # the bar whose (T - bar, T] holds it
    out["funding"] = f.groupby(["bar", "instrument"])["rate"].sum().unstack("instrument").reindex(index=times, columns=instruments)
    return times, out


def http(url, body=None):
    for k in range(5):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (independent check)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:                                                  # noqa: BLE001
            err = e; time.sleep(2 + 3 * k)
    raise RuntimeError(f"{url}: {err}")


def from_binance(symbol, ins, t0, t1):
    rows, s = [], (t0 - BAR) // 10**6
    while s <= t1 // 10**6:
        k = http(f"https://fapi.binance.com/fapi/v1/klines?symbol={symbol}&interval=4h&limit=1500&startTime={s}")
        if not k:
            break
        rows += [(int(x[0]) * 10**6 + BAR, float(x[2]), float(x[3]), float(x[4])) for x in k]      # open time + 4h = the bar's close time
        s = int(k[-1][0]) + 1; time.sleep(0.2)
    bars = pd.DataFrame(rows, columns=["time", "high", "low", "close"]).drop_duplicates("time"); bars["instrument"] = ins
    rows, s = [], (t0 - BAR) // 10**6
    while True:
        k = http(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&limit=1000&startTime={s}")
        if not k:
            break
        rows += [(int(x["fundingTime"]) * 10**6, float(x["fundingRate"])) for x in k]
        if len(k) < 1000:
            break
        s = int(k[-1]["fundingTime"]) + 1; time.sleep(0.2)
    fund = pd.DataFrame(rows, columns=["time", "rate"]).drop_duplicates("time"); fund["instrument"] = ins
    return grid(bars[bars["time"] <= t1], fund[fund["time"] <= t1 + MIN], [ins], t0, t1)


def from_hyperliquid(coin, ins, t0, t1):
    k = http("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h", "startTime": (t0 - BAR) // 10**6, "endTime": t1 // 10**6}})
    bars = pd.DataFrame([(int(x["t"]) * 10**6 + BAR, float(x["h"]), float(x["l"]), float(x["c"])) for x in k], columns=["time", "high", "low", "close"]).drop_duplicates("time")
    bars["instrument"] = ins
    rows, s = [], (t0 - BAR) // 10**6
    while s <= t1 // 10**6:
        f = http("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": coin, "startTime": s, "endTime": t1 // 10**6 + 60000})
        if not f:
            break
        rows += [(int(x["time"]) * 10**6, float(x["fundingRate"])) for x in f]
        if len(f) < 500:
            break
        s = int(f[-1]["time"]) + 1; time.sleep(0.25)
    fund = pd.DataFrame(rows, columns=["time", "rate"]).drop_duplicates("time"); fund["instrument"] = ins
    return grid(bars[bars["time"] <= t1], fund, [ins], t0, t1)


# ------------------------------------------------------------------------------------------------ the strategies, restated
def rule_single(c, F, want, start, cost, hi=None, lo=None, sigma=None, maker=None):
    """One instrument, weight 1 while want[t] is true. Taker, or maker when `maker` is given.
    Returns per-bar arrays (gross, cost, funding) indexed like c, and the list of trades (bar, qty, price, kind)."""
    n = len(c); gross = np.zeros(n); costs = np.zeros(n); fund = np.zeros(n); trades = []
    pos = 0.0; owed = 0.0; order = None; age = 0
    for t in range(start - 2, n):                                # hold_bars 1: decisions begin 2 bars before the first measured bar
        r = c[t] / c[t - 1] - 1 if t > 0 and np.isfinite(c[t]) and np.isfinite(c[t - 1]) else 0.0
        g = pos * r; paid = owed; owed = 0.0
        if order is not None:                                    # a limit order posted at the previous close
            qty, limit = order; order = None
            through = (lo[t] <= limit * (1 - maker["through"])) if qty > 0 else (hi[t] >= limit * (1 + maker["through"]))
            if np.isfinite(limit) and through:
                g += qty * (c[t] / limit - 1); paid += maker["fee"] * abs(qty); pos += qty; age = 0
                trades.append((t, qty, limit, "maker"))
            else:
                age += 1
        else:
            age = 0
        gross[t] = g; costs[t] = paid; fund[t] = -pos * (F[t] if np.isfinite(F[t]) else 0.0)
        target = 1.0 if bool(want[t]) else 0.0
        d = target - pos
        if abs(d) > 1e-12:
            if maker is None or age >= maker["fallback"]:
                owed = cost * abs(d); pos = target; trades.append((t, d, c[t], "taker"))
            else:
                order = (d, c[t] * (1 - maker["offset"] * sigma[t]) if d > 0 else c[t] * (1 + maker["offset"] * sigma[t]))
    return gross, costs, fund, trades


def momentum(C, F, start, cost, look=42, hold=6, n_side=3, min_names=10, stop=None):
    """Long the n_side highest and short the n_side lowest look-bar log returns, a new sub-book every bar held `hold`
    bars (each lot is 1 / (2 n_side hold) of capital). stop: close a lot once the close has moved that far against it."""
    names = list(C.columns); c = C.to_numpy(); f = np.nan_to_num(F.to_numpy()); n, m = c.shape
    lr = np.log(C).diff(); score = lr.rolling(look, min_periods=look).sum().to_numpy()
    gross = np.zeros(n); costs = np.zeros(n); fund = np.zeros(n); pos = np.zeros(m); owed = 0.0; lots = []; n_stops = 0; stops_measured = 0
    unit = 1.0 / (2 * n_side * hold)
    for t in range(start - hold - 1, n):
        r = np.where(np.isfinite(c[t]) & np.isfinite(c[t - 1]), c[t] / c[t - 1] - 1, 0.0)
        gross[t] = float(pos @ r); costs[t] = owed; fund[t] = float(-(pos @ f[t]))
        lots = [l for l in lots if l["expires"] > t]
        if stop is not None:
            keep = []
            for l in lots:
                move = (c[t, l["i"]] / l["entry"] - 1) * (-1 if l["w"] > 0 else 1)
                if l["opened"] < t and move >= stop:
                    n_stops += 1; stops_measured += int(t >= start)
                else:
                    keep.append(l)
            lots = keep
        ok = [j for j in range(m) if np.isfinite(score[t, j])]
        if len(ok) >= max(min_names, 2 * n_side):
            order = sorted(ok, key=lambda j: (score[t, j], j))
            for j in order[-n_side:]:
                lots.append({"i": j, "w": unit, "entry": c[t, j], "opened": t, "expires": t + hold})
            for j in order[:n_side]:
                lots.append({"i": j, "w": -unit, "entry": c[t, j], "opened": t, "expires": t + hold})
        target = np.zeros(m)
        for l in lots:
            target[l["i"]] += l["w"]
        owed = cost * float(np.abs(target - pos).sum()); pos = target
    return gross, costs, fund, ({"stops": stops_measured} if stop is not None else {})


def sigma_of(c, bars_per_day=6):
    lr = np.log(pd.Series(c)).diff()
    return lr.rolling(14 * bars_per_day, min_periods=7 * bars_per_day).std().to_numpy()


def simulate(kind, times, D, ins, start, ex):
    taker = (ex["fees"]["default"]["taker_bps"] + ex["fill"].get("slippage_bps", 0.0)) * 1e-4 * ex.get("cost_multiplier", 1.0)
    if kind.startswith("hl_momentum"):
        return momentum(D["close"], D["funding"], start, taker, stop=0.10 if kind.endswith("stop") else None)
    c = D["close"][ins].to_numpy(); F = D["funding"][ins].to_numpy(); s = pd.Series(c)
    if kind == "btc_hold":
        want = np.isfinite(c)
    elif kind.startswith("btc_cross"):
        want = (s.rolling(120).mean() > s.rolling(600).mean()).to_numpy()
    elif kind == "hl_eth_trend":
        want = (s > s.rolling(300).mean()).to_numpy()
    else:
        raise SystemExit(f"unknown kind {kind}")
    mk = None
    if ex["fill"]["type"] == "maker":
        mk = {"offset": ex["fill"]["offset_sigma"], "through": ex["fill"]["through_bps"] * 1e-4, "fallback": ex["fill"]["fallback_after_bars"],
              "fee": ex["fees"]["default"]["maker_bps"] * 1e-4}
    g, k, f, trades = rule_single(c, F, want, start, taker, D["high"][ins].to_numpy(), D["low"][ins].to_numpy(), sigma_of(c), mk)
    return g, k, f, {"trades": len([x for x in trades if x[0] >= start - 1]), "maker": len([x for x in trades if x[3] == "maker" and x[0] >= start])}


# ------------------------------------------------------------------------------------------------ comparison
def headline(net):
    yrs = len(net) / (6 * 365); cum = np.cumsum(net)
    return {"net": net.sum() / yrs * 100, "sharpe": net.mean() / net.std() * np.sqrt(6 * 365), "maxdd": float((np.maximum.accumulate(np.maximum(cum, 0)) - cum).max() * 100)}


def check(name, kind, run_dir, store, api):
    man = json.load(open(os.path.join(run_dir, "manifest.json"))); res = json.load(open(os.path.join(run_dir, "result.json")))
    ds = man["inputs"]["data"]; ex = man["inputs"]["execution"]; s = man["inputs"]["strategy"]
    led = pd.read_parquet(os.path.join(run_dir, "ledger", "bars.parquet")); led = led[led["phase"] == "measure"].reset_index(drop=True)
    t0, t1 = ns(ds["from"]), ns(ds["to"])
    ins_all = ds.get("instruments"); ins = s["universe"]["include"][0]
    out = {"run": res["run_id"], "strategy": s["name"], "engine": res.get("engine", {}).get("engine"), "bars": len(led)}
    sources = [("stored files", lambda: from_store(store, ds["snapshot"], ds["venue"], ins_all, t0, t1))]
    if api and kind in ("btc_cross", "btc_hold"):
        sources.append(("Binance API", lambda: from_binance("BTCUSDT", ins, t0, t1)))
    if api and kind == "hl_eth_trend":
        sources.append(("Hyperliquid API", lambda: from_hyperliquid("ETH", ins, t0, t1)))
    stored = None
    for label, load in sources:
        times, D = load()
        start = int(np.searchsorted(times, led["time"].iloc[0]))
        g, k, f, extra = simulate(kind, times, D, ins, start, ex)
        rows = np.searchsorted(times, led["time"].to_numpy())
        mine = {"gross": g[rows], "cost": k[rows], "funding": f[rows]}; mine["net"] = mine["gross"] - mine["cost"] + mine["funding"]
        theirs = {"gross": led["gross"].to_numpy(), "cost": -(led["fees"] + led["slippage"]).to_numpy(), "funding": led["funding"].to_numpy(), "net": led["net"].to_numpy()}
        diff = {c: float(np.max(np.abs(mine[c] - theirs[c]))) for c in mine}
        h = headline(mine["net"]); m = res["metrics"]
        r = {"max_abs_diff_per_bar": diff, "bars_differing_by_more_than_1e-9": int((np.abs(mine["net"] - theirs["net"]) > 1e-9).sum()),
             "net_pct_yr": [round(h["net"], 4), m["net"]], "sharpe": [round(h["sharpe"], 4), m["sharpe"]], "maxdd_pct": [round(h["maxdd"], 4), m["maxdd"]], **extra}
        if label == "stored files":
            stored = D
            r["ok"] = max(diff.values()) < 1e-9 and abs(h["net"] - m["net"]) < 1e-4 and abs(h["sharpe"] - m["sharpe"]) < 1e-4 and abs(h["maxdd"] - m["maxdd"]) < 1e-4
            if "stops" in extra:
                r["stops_backtester"] = res["engine"].get("stops"); r["ok"] = r["ok"] and extra["stops"] == r["stops_backtester"]
        else:                                                                    # fresh download: first the data, then the result
            a, b = stored["close"][ins], D["close"][ins]; both = a.notna() & b.notna()
            fa, fb = stored["funding"][ins].fillna(0), D["funding"][ins].fillna(0)
            r["data"] = {"bars_compared": int(both.sum()), "close_max_rel_diff": float((a[both] / b[both] - 1).abs().max()), "closes_differing": int(((a[both] / b[both] - 1).abs() > 1e-9).sum()),
                         "funding_bars_differing": int(((fa - fb).abs() > 1e-9).sum()), "funding_total_stored_vs_fresh": [round(float(fa.sum()), 6), round(float(fb.sum()), 6)]}
            r["ok"] = abs(h["net"] - m["net"]) < 0.5 and r["bars_differing_by_more_than_1e-9"] <= max(5, len(led) // 100)
        out[label] = r
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--store", required=True); ap.add_argument("--api", action="store_true")
    ap.add_argument("items", nargs="+"); a = ap.parse_args()
    results = {}
    for it in a.items:
        name, rid = it.split("="); kind = name
        if ":" in rid:
            rid, kind = rid.split(":")
        results[name] = check(name, kind, os.path.join(a.runs, rid), a.store, a.api)
        print(json.dumps({name: results[name]}), flush=True)
    print(json.dumps({"all_ok": all(r["ok"] for r in results.values()), "checks": {k: r["ok"] for k, r in results.items()}}))
    sys.exit(0 if all(r["ok"] for r in results.values()) else 1)
