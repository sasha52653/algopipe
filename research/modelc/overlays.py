"""Book design for the learned model (model C): can sizing, a no-trade band, a stop or volatility targeting raise what the
same predictions earn? The model's walk-forward predictions are fixed (the baseline of features.py); only the book changes.

The grid, fixed before running (24 books):
  names per side   5 (the paper book), 8, 12
  no-trade band    none, or as wide as the book (a held name stays while it ranks within the top or bottom 2n)
  risk             none | a stop on shorts (2.5 sigma against the book over the hold, at the close: the paper book's
                   top5_stop) | volatility targeting (30% a year on a 30-day lookback, at most 1.5x) | both
Chosen on October 2024 to December 2025 by t; the choice is then compared ONCE with the paper book on 2026 (to 24 Nov).
ADOPT only if on 2026 it has a higher t AND a higher net return per unit of worst drawdown than the 5-name book.
Also reported for the paper book and the choice: a kill switch (flat after a 15% drawdown, back after 7 days).
Usage: overlays.py pilots/council_tf_11.json OUT.json"""
import copy, itertools, json, sys
import pandas as pd
from bt import api
from features import setup

DEV = ("2024-10-01 04:00", "2026-01-01 00:00"); Y26 = ("2026-01-01 00:00", "2026-11-25 00:00")
STOP = {"rule": "stop", "side": "short", "sigma": 2.5, "horizon_bars": 18, "check": "close"}
VOL = {"rule": "vol_target", "annual_vol": 0.30, "lookback_days": 30, "max_scale": 1.5}
KILL = {"rule": "kill_switch", "drawdown_pct": 0.15, "resume_after_bars": 42}
RISK = {"none": [], "stop": [STOP], "vol": [VOL], "stop+vol": [STOP, VOL]}


def main(cfg_path, out):
    P, base = setup(cfg_path, "modelc-overlays")
    from bt.strategy import build as ST
    P.use("4h"); filled = P.ml_fill(ST.load(copy.deepcopy(base))); sig = P.ml_signal(filled); panel = P.sess.panel(P.dk)

    def book(n, keep, risk, extra=()):
        s = copy.deepcopy(filled); s["name"] = f"n{n} keep{keep} {risk}"
        s["portfolio"].update(n_long=n, n_short=n, min_names=max(15, 2 * n + 5), **({"keep": keep} if keep else {}))
        r = RISK[risk] + list(extra)
        if r:
            s["risk"] = r
        return s

    def run(s, w):
        m = api.backtest(s, P.datas[P.dk], P.ex, P.store, w[0], w[1], panel=panel, signal=sig)["metrics"]
        return {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "turn_day": round(float(m["turn_day"]), 3),
                "net_per_dd": round(float(m["net"]) / max(float(m["maxdd"]), 1e-9), 2)}
    res = {"dev": [], "window_dev": DEV, "window_2026": Y26}
    for n, band, risk in itertools.product((5, 8, 12), (0, 1), RISK):
        keep = n if band else 0
        r = {"n": n, "keep": keep, "risk": risk, **run(book(n, keep, risk), DEV)}; res["dev"].append(r); print("dev", json.dumps(r), flush=True)
        json.dump(res, open(out, "w"), indent=1)
    paper = next(r for r in res["dev"] if (r["n"], r["keep"], r["risk"]) == (5, 0, "none"))
    best = max(res["dev"], key=lambda r: r["t"]); res["choice"] = best
    print("CHOICE", json.dumps(best), "| paper book on dev", json.dumps(paper), flush=True)
    res["y2026"] = {"paper": run(book(5, 0, "none"), Y26), "paper_stop": run(book(5, 0, "stop"), Y26), "choice": run(book(best["n"], best["keep"], best["risk"]), Y26),
                    "paper_kill": run(book(5, 0, "none", [KILL]), Y26), "choice_kill": run(book(best["n"], best["keep"], best["risk"], [KILL]), Y26)}
    a, b = res["y2026"]["choice"], res["y2026"]["paper"]
    res["adopt"] = bool(a["t"] > b["t"] and a["net_per_dd"] > b["net_per_dd"])
    for k, v in res["y2026"].items():
        print("2026", k, json.dumps(v), flush=True)
    print("ADOPT" if res["adopt"] else "NOT ADOPTED", flush=True)
    json.dump(res, open(out, "w"), indent=1); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
