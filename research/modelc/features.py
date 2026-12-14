"""Do the spot-market inputs improve the learned model (model C: LightGBM on the 64 portable inputs, 5 long / 5 short on
Hyperliquid, held 3 days)? The only books earning money on paper come from this model, and it has never seen spot data.

Both models are retrained walk-forward every 90 days from October 2024 on everything earlier (Binance and Hyperliquid),
so every prediction is out of sample. The comparison, fixed before running:
  base       the 64 portable inputs
  plus_spot  the same plus 13 inputs: share of trading done in spot (3 and 14 days), taker imbalance in spot and in the
             perp, the perp-spot basis (now and its week's mean), the coin's Korean premium and Korea's share of trading,
             its Coinbase premium, funding over 1 and 7 days and funding against the market's median
The new inputs are ADOPTED only if plus_spot beats base on net return and on t over the whole walk-forward period
(October 2024 to 24 November 2026) AND in 2026 alone. Nothing about the model or the columns is tuned.
Usage: features.py pilots/council_tf_11.json OUT.json"""
import copy, json, sys
import pandas as pd
from pilot.loop import Pilot, load_config

SNAP = "research-20261212-spot"; END = "2026-11-25 00:00"
F = lambda f: f"ext(name='spotflow', field='{f}')"
share = lambda n: f"sum({F('sp_qv')}, {n}) / (sum({F('sp_qv')}, {n}) + sum({F('pf_qv')}, {n}))"
imb = lambda tb, qv, n: f"(2 * sum({F(tb)}, {n}) - sum({F(qv)}, {n})) / sum({F(qv)}, {n})"
COLS = [["sp_share_3d", share(18)], ["sp_share_14d", share(84)], ["sp_imb_3d", imb("sp_tb", "sp_qv", 18)], ["sp_imb_14d", imb("sp_tb", "sp_qv", 84)],
        ["pf_imb_3d", imb("pf_tb", "pf_qv", 18)], ["basis", "ext(name='spot', field='basis')"], ["basis_7d", "mean(ext(name='spot', field='basis'), 42)"],
        ["kr_prem", "ext(name='spot', field='kr_prem')"], ["kr_share_3d", f"sum({F('kr_qv')}, 18) / (sum({F('kr_qv')}, 18) + sum({F('sp_qv')}, 18))"],
        ["cb_prem", "ext(name='cb', field='cb_prem')"], ["fund_1d", "funding_ann(bars=6)"], ["fund_7d", "funding_ann(bars=42)"],
        ["fund_rel_7d", "funding_ann(bars=42) - xs_median(funding_ann(bars=42))"]]


def by_year(b) -> dict:
    """Per calendar year, from the measured bars: the cumulative net return on fixed capital over the part of the year
    measured (NOT annualized), the same annualized, and a t on DAILY returns - the definitions of the whole-period
    metrics (a bar closing at 00:00 belongs to the day it ends)."""
    day = pd.to_datetime(b["time"].to_numpy() - 1, unit="ns").floor("D"); d = b["net"].groupby(day.to_numpy()).sum(); yr = pd.DatetimeIndex(d.index).year; out = {}
    for y in sorted(set(yr)):
        x = d[yr == y]
        out[int(y)] = {"net_pct": round(float(x.sum()) * 100, 1), "per_year_pct": round(float(x.mean()) * 365 * 100, 1), "days": int(len(x)),
                       "t": round(float(x.mean() / x.std() * len(x) ** 0.5), 2) if len(x) > 2 and x.std() > 0 else None}
    return out


def setup(cfg_path, campaign="modelc-spot-features"):
    """The walk-forward harness of the model on Hyperliquid, October 2024 to 24 November 2026, and the baseline strategy."""
    c = load_config(cfg_path)
    c["name"] = c["campaign"] = campaign; c["out"] = "~/algopipe-runs/pilots/" + campaign
    for k in ("kb", "paper_enroll", "memory", "reference"):
        c.pop(k, None)
    c["data"] = {k: v for k, v in c["data"].items() if k in ("hl_dev", "bn_dev", "hl_v")}
    for k, d in c["data"].items():
        d["snapshot"] = SNAP; d["tables"] = ["bars", "funding", "ext:spot", "ext:spotflow", "ext:cb", "ext:cbflow"]; d["to"] = "2026-12-01 00:00"; d["precision"] = "float32"
    c["data"]["bn_dev"]["from"] = "2022-01-01 00:00"                           # memory: the spot tables on 600 Binance coins since 2020 do not fit in 15 GB
    t = c["timeframes"]["4h"]; c["timeframes"] = {"4h": t}
    t["dev"] = {"data": "hl_dev", "from": t["dev"]["from"], "to": END}
    t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "hl_v", "from": END, "to": "2026-12-01 00:00"}]}
    t["tradable_check"] = False                                             # the tail window is a placeholder, not a test period
    t["ml"]["compute"] = {"vps_workers": 1}; t["ml"]["train_note"] = "Binance and Hyperliquid data up to each refit"
    P = Pilot(c, None, log=lambda m: print(m, flush=True))
    return P, json.load(open("specs/strategies/ref_modelC_top5_council.json"))


def main(cfg_path, out):
    P, base = setup(cfg_path)
    plus = copy.deepcopy(base); plus["name"] = "Model C top-5 plus spot inputs"
    plus["signal"]["model_spec"]["features"] = {"set": "portable64", "columns": [[n, "expr", {"expr": e}] for n, e in COLS]}
    res = {}
    for name, s in (("base", base), ("plus_spot", plus)):
        err = P.check(s)
        if err:
            res[name] = {"error": err}; print(name, "ERROR", err, flush=True); continue
        _, o = P.last; m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]
        per = by_year(b)
        res[name] = {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
                     "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "by_year": per}
        print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(out, "w"), indent=1)
    if all("net" in r for r in res.values()):
        a, b = res["plus_spot"], res["base"]
        res["adopt"] = bool(a["net"] > b["net"] and a["t"] > b["t"] and a["by_year"][2026]["net_pct"] > b["by_year"][2026]["net_pct"] and (a["by_year"][2026]["t"] or 0) > (b["by_year"][2026]["t"] or 0))
        print("ADOPT" if res["adopt"] else "NOT ADOPTED", flush=True)
    json.dump(res, open(out, "w"), indent=1); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
