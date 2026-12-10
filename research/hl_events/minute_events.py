"""Minute-level event study on Hyperliquid's asset-context archive (one snapshot a minute per coin).

Events (per coin, from data up to minute t; liquid coins only):
  dropK / spikeK   the mid fell / rose by z >= K (K in 4, 6, 8, 12) over N in (5, 15, 60) minutes, z = log move /
          (trailing-24h one-minute sigma x sqrt(N)); recorded with the change in log open interest over the same N minutes
  premlowK / premhighK   the premium (perp over oracle) is K sigmas below / above its trailing-24h mean
  spread  the impact spread is >= 4x its trailing-24h mean
An event is the first minute the condition holds; after it the coin cannot produce the same kind again for 60 minutes.

Trades are costed as a taker with the archive's own impact prices: enter at t+1 minute (long at the impact ask, short at the
impact bid), exit h minutes later at the other side, 4.5 bps fee each way. Funding is not counted (hours, small).
Output: one row per event and horizon -> EVENTS parquet. Usage: minute_events.py ARCHIVE OUT FROM(YYYYMMDD) TO(YYYYMMDD)"""
import sys, os, io, glob, time
import numpy as np, pandas as pd, lz4.frame

MIN = 60 * 10**9; DAY = 1440
NS = (5, 15, 60); HS = (5, 15, 60, 240); ZS = (4.0, 6.0, 8.0, 12.0); Z0 = 4.0; COOL = 60; FEE = 4.5e-4; MIN_ADV = 1e6
COLS = ["time", "coin", "mid_px", "open_interest", "premium", "impact_bid_px", "impact_ask_px", "day_ntl_vlm"]


def load(path):
    d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(path, "rb").read())), usecols=COLS)
    d["t"] = (pd.to_datetime(d["time"], utc=True).dt.as_unit("ns").astype("int64") // MIN).astype("int64")
    return d.drop(columns="time")


def grid(d, field, t0, n, coins):
    """minutes x coins array of a field on the regular minute grid."""
    a = np.full((n, len(coins)), np.nan, np.float64)
    ci = pd.Categorical(d["coin"], categories=coins).codes; ti = (d["t"].to_numpy() - t0)
    ok = (ci >= 0) & (ti >= 0) & (ti < n)
    a[ti[ok], ci[ok]] = d[field].to_numpy(float)[ok]
    return a


def shift(a, k):
    out = np.full_like(a, np.nan)
    if k > 0: out[k:] = a[:-k]
    elif k < 0: out[:k] = a[-k:]
    else: out[:] = a
    return out


def cooled(idx, cool):
    keep = []; last = -10**9
    for i in idx:
        if i - last >= cool:
            keep.append(i); last = i
    return np.array(keep, dtype=np.int64)


def chunk(files, day0, day1):
    """Events with t in [day0, day1) (minutes since epoch); files cover one day before and one after."""
    d = pd.concat([load(f) for f in files], ignore_index=True)
    d = d[np.isfinite(d["mid_px"]) & (d["mid_px"] > 0)]
    coins = sorted(d["coin"].unique()); t0 = int(d["t"].min()); n = int(d["t"].max()) - t0 + 1
    mid = grid(d, "mid_px", t0, n, coins); bid = grid(d, "impact_bid_px", t0, n, coins); ask = grid(d, "impact_ask_px", t0, n, coins)
    oi = grid(d, "open_interest", t0, n, coins); prem = grid(d, "premium", t0, n, coins); adv = grid(d, "day_ntl_vlm", t0, n, coins)
    del d
    with np.errstate(invalid="ignore", divide="ignore"):
        lm = np.log(mid); loi = np.log(np.where(oi > 0, oi, np.nan))
        r1 = lm - shift(lm, 1)
        sig = pd.DataFrame(r1).rolling(DAY, min_periods=DAY // 2).std().shift(1).to_numpy()          # known before t
        spr = np.where((ask >= bid) & (mid > 0), (ask - bid) / mid, np.nan)
        spr_m = pd.DataFrame(spr).rolling(DAY, min_periods=DAY // 2).mean().shift(1).to_numpy()
        pm = pd.DataFrame(prem).rolling(DAY, min_periods=DAY // 2).mean().shift(1).to_numpy()
        ps = pd.DataFrame(prem).rolling(DAY, min_periods=DAY // 2).std().shift(1).to_numpy()
        pz = (prem - pm) / ps; sr = spr / spr_m
    liquid = adv >= MIN_ADV
    btc = coins.index("BTC") if "BTC" in coins else None
    lo, hi = day0 - t0, day1 - t0
    rows = []

    def emit(kind, N, j, idx, z, doi):
        idx = cooled(idx[(idx >= lo) & (idx < hi)], COOL)
        for i in idx:
            e = i + 1
            if e >= n or not (np.isfinite(ask[e, j]) and np.isfinite(bid[e, j])):
                continue
            for h in HS:
                x = e + h
                if x >= n or not (np.isfinite(ask[x, j]) and np.isfinite(bid[x, j]) and np.isfinite(mid[x, j])):
                    continue
                rows.append((kind, N, coins[j], (t0 + i) * MIN, h, float(z[i, j]) if z is not None else np.nan, float(doi[i, j]) if doi is not None else np.nan,
                             float(pz[i, j]), float(sr[i, j]), float(adv[i, j]),
                             bid[x, j] / ask[e, j] - 1 - 2 * FEE, bid[e, j] / ask[x, j] - 1 - 2 * FEE, mid[x, j] / mid[e, j] - 1,
                             (mid[x, btc] / mid[e, btc] - 1) if btc is not None and np.isfinite(mid[x, btc]) and np.isfinite(mid[e, btc]) else np.nan,
                             float(spr[e, j])))
    with np.errstate(invalid="ignore", divide="ignore"):
        for N in NS:
            z = (lm - shift(lm, N)) / (sig * np.sqrt(N)); doi = loi - shift(loi, N)
            for zt in ZS:                                                  # each threshold has its own first crossing and cooldown
                for sgn, kind in ((-1, "drop"), (1, "spike")):
                    hit = (sgn * z >= zt) & liquid & np.isfinite(sig)
                    for j in np.flatnonzero(hit.any(0)):
                        emit(f"{kind}{int(zt)}", N, j, np.flatnonzero(hit[:, j]), z, doi)
        for zt in ZS:
            for sgn, kind in ((-1, "premlow"), (1, "premhigh")):
                hit = (sgn * pz >= zt) & liquid
                for j in np.flatnonzero(hit.any(0)):
                    emit(f"{kind}{int(zt)}", 0, j, np.flatnonzero(hit[:, j]), pz, None)
        hit = (sr >= 4.0) & liquid
        for j in np.flatnonzero(hit.any(0)):
            emit("spread", 0, j, np.flatnonzero(hit[:, j]), sr, None)
    return pd.DataFrame(rows, columns=["kind", "N", "coin", "time", "h", "z", "doi", "prem_z", "spread_x", "adv", "net_long", "net_short", "mid_ret", "btc_ret", "spread"])


def main(archive, out, frm, to):
    files = {os.path.basename(f)[:8]: f for f in glob.glob(f"{archive}/*.csv.lz4")}
    days = [d for d in sorted(files) if frm <= d < to]
    parts = []
    for k in range(0, len(days), 7):                                          # a week at a time, with a day on each side
        wk = days[k:k + 7]
        prev = [d for d in sorted(files) if d < wk[0]][-1:]; nxt = [d for d in sorted(files) if d > wk[-1]][:1]
        nxt = [d for d in nxt if d < to]                                       # never read past the end (the hidden months)
        use = prev + wk + nxt
        d0 = int(pd.Timestamp(wk[0], tz="UTC").value // MIN); d1 = int((pd.Timestamp(wk[-1], tz="UTC").value // MIN) + DAY)
        try:
            ev = chunk([files[d] for d in use], d0, d1)
        except Exception as e:                                                # noqa: BLE001
            print("FAILED", wk[0], type(e).__name__, str(e)[:150], flush=True); continue
        parts.append(ev); print(time.strftime("%H:%M:%S"), wk[0], len(ev), "rows", flush=True)
    ev = pd.concat(parts, ignore_index=True)
    ev.to_parquet(out, index=False); print("events", len(ev), "->", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
