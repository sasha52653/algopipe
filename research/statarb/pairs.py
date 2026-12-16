"""Pairs trading, walk-forward: every rule and number is in protocol.json (frozen before any run).
Usage: pairs.py pilots/council_tf_11.json hl|bn OUT.json"""
import json, math, os, sys
import numpy as np, pandas as pd

BPD = 6; DAY = 86400 * 10**9
MAIN = {"form_days": 180, "trade_days": 30, "top": 50, "pairs": 20, "per_coin": 2, "entry": 2.0, "stop": 4.0, "b": (0.3, 3.0), "half_life_days": (1.0, 30.0),
        "cost_mult": 1.0, "placebo": None, "min_coins": 20}
END = "2026-11-25 00:00"


def select(lp: np.ndarray, p: dict, rng=None):
    """The pairs of one formation window (lp: log closes, columns ordered most traded first): [(i, j, a, b, sd, t)]."""
    n, N = lp.shape; out = []
    x = lp - lp.mean(0); var = (x ** 2).sum(0)
    for i in range(N):
        for j in range(i + 1, N):
            if var[j] <= 0:
                continue
            b = float((x[:, i] * x[:, j]).sum() / var[j])
            if not p["b"][0] <= b <= p["b"][1]:
                continue
            s = x[:, i] - b * x[:, j]; s0 = s[:-1]; ds = np.diff(s); den = float((s0 ** 2).sum())
            if den <= 0:
                continue
            phi = float((s0 * ds).sum() / den)
            if not -1 < phi < 0:
                continue
            hl = -math.log(2) / math.log(1 + phi) / BPD
            if not p["half_life_days"][0] <= hl <= p["half_life_days"][1]:
                continue
            e = ds - phi * s0; se = math.sqrt(float((e ** 2).sum()) / (len(e) - 1) / den)
            out.append((i, j, float(lp[:, i].mean() - b * lp[:, j].mean()), b, float(s.std()), phi / se if se > 0 else 0.0))
    if p["placebo"] is not None:                                             # any eligible-coin pair, by chance: same model, no selection by mean reversion
        out = []; idx = [(i, j) for i in range(N) for j in range(i + 1, N)]
        for k in rng.permutation(len(idx)):
            i, j = idx[k]
            if var[j] > 0:
                b = float((x[:, i] * x[:, j]).sum() / var[j]); s = x[:, i] - b * x[:, j]
                if p["b"][0] <= b <= p["b"][1] and s.std() > 0:
                    out.append((i, j, float(lp[:, i].mean() - b * lp[:, j].mean()), b, float(s.std()), 0.0))
    else:
        out.sort(key=lambda r: r[5])
    used, pick = {}, []
    for r in out:
        if used.get(r[0], 0) < p["per_coin"] and used.get(r[1], 0) < p["per_coin"]:
            pick.append(r); used[r[0]] = used.get(r[0], 0) + 1; used[r[1]] = used.get(r[1], 0) + 1
            if len(pick) == p["pairs"]:
                break
    return pick


def run(close: np.ndarray, dv: np.ndarray, fund: np.ndarray, times: np.ndarray, cost: float, p: dict, seed: int = 0) -> dict:
    """The book's P&L per bar (net, before costs and funding, costs, funding; fractions of the book) and its trades."""
    T, N = close.shape; F, R = p["form_days"] * BPD, p["trade_days"] * BPD; c = cost * p["cost_mult"]; K = p["pairs"]
    net = np.zeros(T); gross = np.zeros(T); costs = np.zeros(T); fnd = np.zeros(T); used = np.zeros(T); live = np.zeros(T, bool); trades = []
    rng = np.random.default_rng(seed); fund = np.nan_to_num(fund)
    for t0 in range(F, T - 1, R):
        w = close[t0 - F:t0]; ok = np.isfinite(w).all(0) & (w > 0).all(0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning); adv = np.nanmean(dv[t0 - 30 * BPD:t0], 0)
        cand = np.flatnonzero(ok & np.isfinite(adv) & (adv > 0))
        cand = cand[np.argsort(-adv[cand])][:p["top"]]
        if len(cand) < p["min_coins"]:
            continue
        t1 = min(t0 + R, T); live[t0:t1] = True
        for (i, j, a, b, sd, ts) in select(np.log(w[:, cand]), p, rng):
            ci, cj = cand[i], cand[j]; pos = 0; dead = False
            for t in range(t0, t1):
                pi, pj = close[t, ci], close[t, cj]; good = np.isfinite(pi) and np.isfinite(pj) and pi > 0 and pj > 0
                if pos:
                    xi, xj = (pi if good else li), (pj if good else lj)                       # a leg that stopped trading leaves at its last price
                    g = qi * (xi - li) + qj * (xj - lj); f = (qi * li * fund[t, ci] + qj * lj * fund[t, cj])
                    gross[t] += g / K; fnd[t] -= f / K; tr["gross"] += g; tr["funding"] -= f; used[t] += 1.0 / K; li, lj = xi, xj
                z = (math.log(pi) - a - b * math.log(pj)) / sd if good else float("nan")
                last = t == t1 - 1
                if pos:
                    why = "gone" if not good else "stop" if abs(z) >= p["stop"] else "revert" if pos * z >= 0 else "time" if last else None
                    if why:
                        cx = c * (abs(qi) * li + abs(qj) * lj); costs[t] -= cx / K; tr["cost"] -= cx
                        tr.update(exit=int(times[t]), why=why, bars=t - tr["t_in"], net=tr["gross"] + tr["funding"] + tr["cost"]); trades.append(tr); pos = 0
                        dead = dead or why in ("stop", "gone")
                elif good and not dead and not last and p["entry"] <= abs(z) < p["stop"]:
                    pos = -1 if z > 0 else 1                                                  # z > 0: the first coin is dear: short it, long the other
                    qi, qj = pos / (1 + b) / pi, -pos * b / (1 + b) / pj; li, lj = pi, pj
                    costs[t] -= c / K; tr = {"entry": int(times[t]), "t_in": t, "a": int(ci), "b": int(cj), "z": round(z, 2), "gross": 0.0, "funding": 0.0, "cost": -c}
    net = gross + fnd + costs
    return {"net": net, "gross": gross, "costs": costs, "funding": fnd, "used": used, "live": live, "trades": trades}


def summary(r: dict, times: np.ndarray, to_ns: int) -> dict:
    m = r["live"] & (times <= to_ns)
    if not m.any():
        return {"error": "no trading period"}
    day = pd.to_datetime(times[m] - 1, unit="ns").floor("D")
    d = pd.DataFrame({k: r[k][m] for k in ("net", "gross", "costs", "funding")}).groupby(day.to_numpy()).sum(); n = len(d); yr = 365 * 100
    eq = d["net"].cumsum(); tr = [x for x in r["trades"] if x["exit"] <= to_ns]; tn = np.array([x["net"] for x in tr]) if tr else np.array([0.0])
    by = {}
    for y, g in d["net"].groupby(d.index.year):
        by[int(y)] = {"net_pct": round(float(g.sum()) * 100, 1), "t": round(float(g.mean() / g.std() * math.sqrt(len(g))), 2) if len(g) > 2 and g.std() > 0 else None, "days": int(len(g))}
    why = pd.Series([x["why"] for x in tr]).value_counts(normalize=True).round(2).to_dict() if tr else {}
    return {"from": str(d.index[0])[:10], "to": str(d.index[-1])[:10], "days": n, "net_pct_yr": round(float(d["net"].mean()) * yr, 1),
            "t": round(float(d["net"].mean() / d["net"].std() * math.sqrt(n)), 2) if d["net"].std() > 0 else None,
            "before_costs_and_funding_pct_yr": round(float(d["gross"].mean()) * yr, 1), "costs_pct_yr": round(float(d["costs"].mean()) * yr, 1),
            "funding_pct_yr": round(float(d["funding"].mean()) * yr, 1), "maxdd_pct": round(float((eq.cummax() - eq).max()) * 100, 1),
            "trades": len(tr), "net_per_trade_bps": round(float(tn.mean()) * 1e4, 1), "win_share": round(float((tn > 0).mean()), 2),
            "mean_bars_held": round(float(np.mean([x["bars"] for x in tr])), 1) if tr else None, "exits": why, "slots_in_use": round(float(r["used"][m].mean()), 2), "by_year": by,
            "_daily": d["net"]}


def load(cfg_path, which):
    from pilot.loop import load_config
    from bt.data.store import Store
    from bt.data import panel as PN
    from bt import execution as EX
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
    import features as F
    c = load_config(cfg_path); d = c["data"]["hl_dev" if which == "hl" else "bn_dev"]
    spec = {k: v for k, v in d.items() if k not in ("extra", "flow_from")}
    spec.update(snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32"); spec["from"] = "2023-06-01 00:00" if which == "hl" else "2020-12-01 00:00"
    if which == "hl":
        spec["sources"] = ["hyperliquid_api", "hyperliquid_s3"]              # the exchange's archive too: its API alone starts in August 2024
    pn = PN.build(Store(c["store"]), spec); ex = json.load(open("specs/exec/hl_measured.json"))
    fee, slip = EX.cost_rates(ex, list(pn.instruments)); cost = float(np.median(fee + slip))
    close = np.asarray(pn["close"], float); vol = np.asarray(pn["volume"], float) * close                # dollar volume (Hyperliquid's quote_volume field is empty)
    if "quote_volume" in pn.fields:
        q = np.asarray(pn["quote_volume"], float); vol = np.where(np.isfinite(q) & (q > 0), q, vol)
    return close, vol, np.asarray(pn["funding"], float), np.asarray(pn.times), cost, list(pn.instruments)


def main(cfg_path, which, out):
    from bt.util import to_ns
    close, dv, fund, times, cost, inst = load(cfg_path, which); end = to_ns(END); print(which, close.shape, "cost per side", cost, flush=True)
    variants = {"main": {}, "before_costs": {"cost_mult": 0.0}, "costs_doubled": {"cost_mult": 2.0}, "entry_1.5": {"entry": 1.5}, "entry_2.5": {"entry": 2.5},
                "formation_90d": {"form_days": 90}, "top_30": {"top": 30}}
    res = {"set": which, "cost_per_side": cost, "protocol": "research/statarb/protocol.json", "runs": {}}
    for name, ch in variants.items():
        r = run(close, dv, fund, times, cost, {**MAIN, **ch}); s = summary(r, times, end)
        if name == "main":
            main_daily = s["_daily"]; res["main_trades_sample"] = [{**{k: v for k, v in x.items() if k not in ("a", "b", "t_in")}, "pair": f"{inst[x['a']]} / {inst[x['b']]}",
                                                                    "entry": str(pd.Timestamp(x["entry"], unit="ns"))[:16], "exit": str(pd.Timestamp(x["exit"], unit="ns"))[:16]} for x in r["trades"][-40:]]
        s.pop("_daily", None); res["runs"][name] = s; print(name, {k: s.get(k) for k in ("net_pct_yr", "t", "before_costs_and_funding_pct_yr", "costs_pct_yr", "funding_pct_yr", "trades", "net_per_trade_bps")}, flush=True)
        json.dump(res, open(out, "w"), indent=1, default=str)
    pl = []
    for seed in range(10):
        s = summary(run(close, dv, fund, times, cost, {**MAIN, "placebo": True}, seed=seed), times, end); s.pop("_daily", None); pl.append(s)
        print("placebo", seed, s.get("net_pct_yr"), s.get("t"), flush=True)
    res["placebo"] = {"draws": len(pl), "net_pct_yr_mean": round(float(np.mean([s["net_pct_yr"] for s in pl])), 1), "net_pct_yr_each": [s["net_pct_yr"] for s in pl],
                      "t_each": [s["t"] for s in pl], "before_costs_mean": round(float(np.mean([s["before_costs_and_funding_pct_yr"] for s in pl])), 1), "trades_mean": round(float(np.mean([s["trades"] for s in pl])))}
    m = res["runs"]["main"]
    res["verdict"] = {"holds": bool(m.get("net_pct_yr", -1) > 0 and (m.get("t") or -9) >= 2), "beats_placebo_mean": bool(m.get("net_pct_yr", -1e9) > res["placebo"]["net_pct_yr_mean"])}
    json.dump(res, open(out, "w"), indent=1, default=str); print("VERDICT", res["verdict"], "DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
