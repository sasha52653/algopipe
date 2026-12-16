"""Residual reversion against statistical factors (Avellaneda-Lee); every rule and number is in resid_protocol.json
(frozen before any run). Usage: resid.py pilots/council_tf_11.json hl_4h|bn_4h|hl_1h OUT.json"""
import json, math, os, sys, warnings
import numpy as np, pandas as pd

MAIN = {"W": 180, "m": 3, "top": 50, "min_coins": 20, "unit": 1 / 20, "open": 1.25, "close_long": 0.50, "close_short": 0.75, "cost_mult": 1.0}
END = "2026-11-25 00:00"


def estimate(R: np.ndarray, m: int):
    """One window of bar returns (W x N) -> eigenportfolio weights Q (N x m), betas (m x N), the last cumulative residual,
    the autoregression's mean and equilibrium deviation, and which coins are tradable."""
    W, N = R.shape; sd = R.std(0, ddof=1); ok = sd > 0
    Y = (R - R.mean(0)) / np.where(ok, sd, 1.0); C = Y.T @ Y / (W - 1)
    val, vec = np.linalg.eigh(C); V = vec[:, np.argsort(-val)[:m]]
    Q = V / np.where(ok, sd, np.inf)[:, None]; F = R @ Q
    A = np.column_stack([np.ones(W), F]); B, *_ = np.linalg.lstsq(A, R, rcond=None); res = R - A @ B
    X = np.cumsum(res, 0); x0, x1 = X[:-1], X[1:]
    v0 = x0.var(0); b = np.where(v0 > 0, ((x0 - x0.mean(0)) * (x1 - x1.mean(0))).mean(0) / np.where(v0 > 0, v0, 1.0), np.nan)
    a = x1.mean(0) - b * x0.mean(0); z = x1 - a - b * x0
    good = ok & np.isfinite(b) & (b > 0) & (b <= math.exp(-2.0 / W))
    with np.errstate(all="ignore"):
        mu = a / (1 - b); se = np.sqrt(z.var(0, ddof=1) / (1 - b * b))
    good &= np.isfinite(mu) & np.isfinite(se) & (se > 0)
    mu = mu - (mu[good].mean() if good.any() else 0.0)
    return Q, B[1:], X[-1], mu, se, good


def run(close: np.ndarray, dv: np.ndarray, fund: np.ndarray, cost: float, bpd: int, p: dict) -> dict:
    T, N = close.shape; W, m, u = p["W"], p["m"], p["unit"]; c = cost * p["cost_mult"]
    with np.errstate(all="ignore"):
        r = close[1:] / close[:-1] - 1.0
    r = np.vstack([np.full((1, N), np.nan), r]); fund = np.nan_to_num(fund)
    net = np.zeros(T); gross = np.zeros(T); costs = np.zeros(T); fnd = np.zeros(T); expo = np.zeros(T); npos = np.zeros(T); live = np.zeros(T, bool); turn = np.zeros(T)
    pos = np.zeros(N); wprev = np.zeros(N); U = None; opened = 0
    for t in range(W + 1, T - 1):
        if (t - (W + 1)) % bpd == 0:                                          # the daily re-estimation, on returns up to this bar's close
            win = close[t - W:t + 1]; okc = np.isfinite(win).all(0) & (win > 0).all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning); adv = np.nanmean(dv[max(0, t - 30 * bpd):t + 1], 0)
            cand = np.flatnonzero(okc & np.isfinite(adv) & (adv > 0)); cand = cand[np.argsort(-adv[cand])][:p["top"]]
            if len(cand) < p["min_coins"]:
                U = None; pos[:] = 0
            else:
                U = cand; Q, B, X, mu, se, good = estimate(r[t - W + 1:t + 1][:, U], m)
                keep = np.zeros(N, bool); keep[U[good]] = True; pos[~keep] = 0
        elif U is not None:                                                   # carry the cumulative residual forward with this bar's returns
            ru = r[t, U]; bad = ~np.isfinite(ru); ru = np.where(bad, 0.0, ru); X = X + ru - (ru @ Q) @ B
            if bad.any():
                good = good & ~bad; pos[U[bad]] = 0
        w = np.zeros(N)
        if U is not None:
            live[t] = True; s = (X - mu) / np.where(good, se, np.inf); pu = pos[U]
            new = np.where(pu == 0, np.where(good & (s < -p["open"]), 1.0, np.where(good & (s > p["open"]), -1.0, 0.0)),
                           np.where(pu > 0, np.where(good & (s <= -p["close_long"]), 1.0, 0.0), np.where(good & (s >= p["close_short"]), -1.0, 0.0)))
            opened += int(((pu == 0) & (new != 0)).sum()); pos[U] = new
            w[U] = u * new - u * (Q @ (B @ new))
        d = np.abs(w - wprev).sum(); costs[t] -= c * d; turn[t] = d; expo[t] = np.abs(w).sum(); npos[t] = np.abs(pos).sum()
        rn = np.where(np.isfinite(r[t + 1]), r[t + 1], 0.0); gross[t + 1] += float(w @ rn); fnd[t + 1] -= float(w @ fund[t + 1]); wprev = w
    return {"net": gross + fnd + costs, "gross": gross, "costs": costs, "funding": fnd, "live": live, "expo": expo, "npos": npos, "turn": turn, "opened": opened}


def summary(r: dict, times: np.ndarray, to_ns: int, bpd: int) -> dict:
    m = r["live"] & (times <= to_ns)
    if not m.any():
        return {"error": "no trading"}
    first = int(np.argmax(m)); m[first:] = times[first:] <= to_ns
    day = pd.to_datetime(times[m] - 1, unit="ns").floor("D")
    d = pd.DataFrame({k: r[k][m] for k in ("net", "gross", "costs", "funding")}).groupby(day.to_numpy()).sum(); n = len(d); yr = 365 * 100
    tt = lambda x: round(float(x.mean() / x.std() * math.sqrt(len(x))), 2) if len(x) > 2 and x.std() > 0 else None
    eq = d["net"].cumsum()
    by = {int(y): {"net_pct": round(float(g["net"].sum()) * 100, 1), "t": tt(g["net"]), "before_costs_pct": round(float(g["gross"].sum()) * 100, 1), "days": int(len(g))} for y, g in d.groupby(d.index.year)}
    return {"from": str(d.index[0])[:10], "to": str(d.index[-1])[:10], "days": n, "net_pct_yr": round(float(d["net"].mean()) * yr, 1), "t": tt(d["net"]),
            "before_costs_and_funding_pct_yr": round(float(d["gross"].mean()) * yr, 1), "t_before_costs": tt(d["gross"]),
            "costs_pct_yr": round(float(d["costs"].mean()) * yr, 1), "funding_pct_yr": round(float(d["funding"].mean()) * yr, 1), "maxdd_pct": round(float((eq.cummax() - eq).max()) * 100, 1),
            "turnover_per_day": round(float(r["turn"][m].sum() / n), 2), "mean_gross_exposure": round(float(r["expo"][m].mean()), 2), "mean_positions": round(float(r["npos"][m].mean()), 1),
            "positions_opened": int(r["opened"]), "by_year": by}


def load(cfg_path, which):
    from pilot.loop import load_config
    from bt.data.store import Store
    from bt.data import panel as PN
    from bt import execution as EX
    venue, bar = which.split("_")
    if bar == "1h":
        c = load_config(os.path.join(os.path.dirname(cfg_path), "council_trade_2.json")); d = c["data"]["hl1h_dev"]
        spec = {k: v for k, v in d.items() if k not in ("extra", "flow_from")}; spec.update(tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32")
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
        import features as F
        c = load_config(cfg_path); d = c["data"]["hl_dev" if venue == "hl" else "bn_dev"]
        spec = {k: v for k, v in d.items() if k not in ("extra", "flow_from")}
        spec.update(snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32"); spec["from"] = "2023-06-01 00:00" if venue == "hl" else "2020-12-01 00:00"
        if venue == "hl":
            spec["sources"] = ["hyperliquid_api", "hyperliquid_s3"]
    pn = PN.build(Store(c["store"]), spec); ex = json.load(open("specs/exec/hl_measured.json"))
    fee, slip = EX.cost_rates(ex, list(pn.instruments)); cost = float(np.median(fee + slip))
    close = np.asarray(pn["close"], float); vol = np.asarray(pn["volume"], float) * close
    if "quote_volume" in pn.fields:
        q = np.asarray(pn["quote_volume"], float); vol = np.where(np.isfinite(q) & (q > 0), q, vol)
    return close, vol, np.asarray(pn["funding"], float), np.asarray(pn.times), cost, (24 if bar == "1h" else 6)


def main(cfg_path, which, out):
    from bt.util import to_ns
    close, dv, fund, times, cost, bpd = load(cfg_path, which); end = to_ns(END); print(which, close.shape, "cost per side", cost, "bars per day", bpd, flush=True)
    variants = {"main": {}, "costs_doubled": {"cost_mult": 2.0}, "W_60": {"W": 60}, "W_360": {"W": 360}, "factors_1": {"m": 1}, "factors_5": {"m": 5}, "entry_2.0": {"open": 2.0}}
    res = {"set": which, "cost_per_side": cost, "protocol": "research/statarb/resid_protocol.json", "runs": {}}
    for name, ch in variants.items():
        s = summary(run(close, dv, fund, cost, bpd, {**MAIN, **ch}), times, end, bpd); res["runs"][name] = s
        print(name, {k: s.get(k) for k in ("net_pct_yr", "t", "before_costs_and_funding_pct_yr", "t_before_costs", "costs_pct_yr", "funding_pct_yr", "turnover_per_day", "mean_gross_exposure")}, flush=True)
        json.dump(res, open(out, "w"), indent=1, default=str)
    m = res["runs"]["main"]
    res["verdict"] = {"holds": bool((m.get("net_pct_yr") or -1) > 0 and (m.get("t") or -9) >= 2),
                      "effect_before_costs": bool((m.get("before_costs_and_funding_pct_yr") or -1) > 0 and (m.get("t_before_costs") or -9) >= 3)}
    json.dump(res, open(out, "w"), indent=1, default=str); print("VERDICT", res["verdict"], "DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
