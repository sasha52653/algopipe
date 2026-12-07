"""Audit 3: the data the backtests read, against the exchanges and against itself.

  alignment   stored bar closes against the exchanges' own APIs (Binance futures klines, Hyperliquid candles), and the
              Hyperliquid bars rebuilt from mark-price snapshots against Hyperliquid's traded candles
  funding     stored rates against the APIs; their size per period (units)
  daily       daily bars built from 4h bars against Binance's own daily klines
  coverage    delisted instruments present (survivorship), stale (carried-forward) prices among universe members,
              the largest single-bar moves of universe members (bad ticks?)"""
import sys, json, time, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, "/home/sasha/algopipe/src")
from bt.data.store import Store
from bt.data import panel as P, snapshot as snap
from bt.strategy.build import universe_mask
from pilot.loop import load_config

cfg = load_config("/home/sasha/algopipe/pilots/council_wf_1.json")
store = Store(cfg["store"]); H4 = 4 * 3600 * 10**9; D = 86400 * 10**9
rng = np.random.default_rng(1); out = {}


def get(url, body=None):
    for k in range(3):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception:                                    # noqa: BLE001
            time.sleep(1 + k)
    return None


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


# ---------------------------------------------------------------- Binance 4h and 1d against the API
def binance_alignment(dk, bar, n=40):
    ds = cfg["data"][dk]; pn = P.build(store, ds)
    raw = pn["volume_raw"]; c = pn["close"]; B = pn.times[1] - pn.times[0]
    ii, tt = [], []
    cand = np.argwhere(np.isfinite(raw) & np.isfinite(c))
    for k in rng.choice(len(cand), 400, replace=False):
        t, i = cand[k]
        if pn.instruments[i].startswith("binance:perp:"):
            tt.append(t); ii.append(i)
    res, worst, missing = [], [], 0
    for t, i in zip(tt, ii):
        if len(res) >= n:
            break
        sym = pn.instruments[i].split(":")[2]; T = int(pn.times[t])
        k = get(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={bar}&startTime={(T - B) // 10**6}&limit=1")
        if not k or int(k[0][0]) != (T - B) // 10**6:
            missing += 1; continue
        api_close = float(k[0][4]); e = rel(c[t, i], api_close)
        res.append(e); worst.append((e, pn.instruments[i], str(pd.Timestamp(T, tz="UTC")), float(c[t, i]), api_close))
        # the previous kline must NOT match (a one-bar shift would)
    worst.sort(reverse=True)
    r = {"checked": len(res), "not_on_api": missing, "max_rel_err": max(res) if res else None, "share_exact": float(np.mean(np.array(res) < 1e-9)) if res else None,
         "worst": worst[:3]}
    del pn
    return r


out["binance_4h_vs_api"] = binance_alignment("bn_dev", "4h"); print("binance 4h", out["binance_4h_vs_api"], flush=True)
out["binance_1d_vs_api"] = binance_alignment("bn1d_dev", "1d"); print("binance 1d (built from 4h)", out["binance_1d_vs_api"], flush=True)


# ---------------------------------------------------------------- Hyperliquid: stored bars vs candles; rebuilt vs candles
def hl_candles(coin, t0, t1):
    return get("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h", "startTime": t0 // 10**6, "endTime": t1 // 10**6}}) or []


def hl_alignment():
    st = store
    api_rows = st.read(st.files("hyperliquid_api", "bars", "4h"))
    s3_rows = st.read(st.files("hyperliquid_s3", "bars", "4h"))
    r = {"stored_api_vs_live_api": [], "rebuilt_vs_candles": {}}
    coins = ["BTC", "ETH", "SOL", "DOGE", "WIF", "kPEPE", "ARB", "OP", "SUI", "TIA", "INJ", "AVAX"]
    errs, shift_errs = [], []
    for coin in coins:
        ins = f"hl:perp:{coin}"
        a = api_rows[api_rows["instrument"] == ins].sort_values("time")
        if not len(a):
            continue
        t1 = int(a["time"].max()); t0 = t1 - 120 * H4
        cs = hl_candles(coin, t0 - H4, t1)
        m = {int(x["t"]) * 10**6 + H4: float(x["c"]) for x in cs}
        aa = a[a["time"].isin(list(m))]
        e = [rel(cv, m[int(tv)]) for tv, cv in zip(aa["time"], aa["close"])]
        e1 = [rel(cv, m[int(tv) - H4]) for tv, cv in zip(aa["time"], aa["close"]) if int(tv) - H4 in m]
        errs += e; shift_errs += e1
        # rebuilt (mark-price) bars against traded candles where both exist
        s = s3_rows[s3_rows["instrument"] == ins].set_index("time")["close"]
        both = [(s[t], m[t]) for t in m if t in s.index]
        if len(both) > 20:
            x = np.array(both)
            lr_s, lr_c = np.diff(np.log(x[:, 0])), np.diff(np.log(x[:, 1]))
            r["rebuilt_vs_candles"][coin] = {"bars": len(both), "median_rel_gap": float(np.median(np.abs(x[:, 0] / x[:, 1] - 1))),
                                             "return_corr": float(np.corrcoef(lr_s, lr_c)[0, 1])}
    r["stored_api_vs_live_api"] = {"checked": len(errs), "max_rel_err": max(errs) if errs else None, "share_exact": float(np.mean(np.array(errs) < 1e-9)) if errs else None,
                                   "if_shifted_one_bar_median_err": float(np.median(shift_errs)) if shift_errs else None}
    return r


out["hyperliquid"] = hl_alignment(); print("hyperliquid", json.dumps(out["hyperliquid"])[:900], flush=True)


# ---------------------------------------------------------------- funding: stored vs API, and its size
def funding_checks():
    st = store; r = {}
    f = st.read(st.files("binance_archive", "funding", None)); f = f[f["instrument"] == "binance:perp:BTCUSDT"].sort_values("time")
    t1 = int(f["time"].iloc[-200]); api = get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&startTime={t1 // 10**6}&limit=100") or []
    m = {int(x["fundingTime"]) // 1000 * 1000: float(x["fundingRate"]) for x in api}
    fs = f.assign(k=f["time"] // 10**9 * 1000)
    hit = fs[fs["k"].isin(list(m))]
    r["binance_btc_vs_api"] = {"checked": len(hit), "max_abs_diff": float(np.max(np.abs(hit["rate"].to_numpy() - np.array([m[k] for k in hit["k"]])))) if len(hit) else None}
    r["binance_btc_mean_rate_per_8h"] = float(f["rate"].mean()); r["binance_btc_annualized_pct"] = float(f["rate"].mean() * 3 * 365 * 100)
    h = st.read(st.files("hyperliquid_api", "funding", None)); h = h[h["instrument"] == "hl:perp:BTC"].sort_values("time")
    t1 = int(h["time"].iloc[-300])
    api = get("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": "BTC", "startTime": t1 // 10**6, "endTime": (t1 + 100 * 3600 * 10**9) // 10**6}) or []
    m = {((int(x["time"]) + 1800000) // 3600000 * 3600000) * 10**6: float(x["fundingRate"]) for x in api}
    hh = h[h["time"].isin(list(m))]
    r["hl_btc_vs_api"] = {"checked": len(hh), "max_abs_diff": float(np.max(np.abs(hh["rate"].to_numpy() - np.array([m[int(k)] for k in hh["time"]])))) if len(hh) else None}
    r["hl_btc_mean_rate_per_hour"] = float(h["rate"].mean()); r["hl_btc_annualized_pct"] = float(h["rate"].mean() * 24 * 365 * 100)
    gaps = np.diff(h["time"].to_numpy()) / 3.6e12
    r["hl_btc_settlement_gap_hours"] = {"median": float(np.median(gaps)), "max": float(gaps.max())}
    return r


out["funding"] = funding_checks(); print("funding", out["funding"], flush=True)


# ---------------------------------------------------------------- coverage, staleness, extreme moves
UNI = {"universe": {"min_adv_usd": 5e6, "adv_days": 7, "min_history_days": 30}}


def coverage(dk):
    ds = cfg["data"][dk]; pn = P.build(store, ds).main_view(); u = universe_mask(UNI, pn)
    c = pn["close"]; raw = pn["volume_raw"]; T = len(pn.times)
    live = np.isfinite(c)
    last = np.where(live.any(0), T - 1 - live[::-1].argmax(0), -1)
    ended = int((last < T - 1 - 6).sum())
    in_uni_ended = int(((last < T - 7) & u.any(0)).sum())
    stale = u & ~np.isfinite(raw)                                  # universe members whose price was carried forward
    r = np.full(c.shape, np.nan); r[1:] = c[1:] / c[:-1] - 1
    big = np.argwhere(u & np.isfinite(r) & (np.abs(r) > 0.4))
    tops = sorted(((float(r[t, i]), pn.instruments[i], str(pd.Timestamp(int(pn.times[t]), tz="UTC"))) for t, i in big), key=lambda x: -abs(x[0]))[:12]
    yrs = pd.to_datetime(pn.times, utc=True).year
    per_year = {int(y): int(u[yrs == y].any(0).sum()) for y in np.unique(yrs)}
    res = {"instruments": len(pn.instruments), "ended_before_panel_end": ended, "ended_and_were_in_universe": in_uni_ended,
           "universe_members_per_year": per_year, "stale_share_of_universe_bars": float(stale.sum() / max(u.sum(), 1)),
           "bars_moving_over_40pct_in_universe": int(len(big)), "largest_moves": tops}
    del pn
    return res


out["coverage_hl_4h"] = coverage("hl_dev"); print("coverage hl", json.dumps(out["coverage_hl_4h"])[:1200], flush=True)
out["coverage_bn_1d"] = coverage("bn1d_dev"); print("coverage bn1d", json.dumps(out["coverage_bn_1d"])[:1200], flush=True)
out["coverage_bn_4h"] = coverage("bn_dev"); print("coverage bn4h", json.dumps(out["coverage_bn_4h"])[:1200], flush=True)
json.dump(out, open("/home/sasha/algopipe-research/audit_a3.json", "w"), indent=1, default=str)
