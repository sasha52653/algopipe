"""Maker-side execution for the two slow Hyperliquid signals: does resting the orders instead of crossing the spread turn
them into strategies? Both signals and their books are fixed from earlier work; only the execution changes.

Signals (4h bars, $2M universe, 60 days of history, at least 25 names, long top 10 / short bottom 10, no stops):
  rebound    the long-exit rebound with the band chosen in a9 on development: keep 10, hold 1
  momentum   claim C61's main prediction at the centre of its grid: mom(bars=84), hold 24

Execution (the engine's maker fill): at each close the change in position is posted as a limit order at
close -/+ offset x sigma; it fills at that price only if the next bar trades THROUGH it by 5 bps (so a fill means the
price moved against the order, and an order the price runs away from is missed); maker fee 1.5 bps. An order left
unfilled for `fallback` bars is traded as taker at that close (4.5 bps fee + 5.9 bps slippage), or never (None).
  tuned on development only: offset in {0, 0.25} x fallback in {1, 3, None}; the setting with the highest t is taken.
  stress: the same setting when the bar must trade through by 20 bps.
  the validation look (the config's validation window) is taken ONLY IF the chosen setting has t >= 2.28 (the bar for a
  second attempt) on development, t >= 2 under the stress, and at least 4 of the 6 maker settings beat taker.
  PASS: net > 0 with t >= 1, and net > 0 under the stress.
For the rebound this window was already looked at once with taker execution (a9): its result there is a second look.
Usage: a10_maker.py CONFIG OUT.json"""
import copy, json, sys
import numpy as np
from pilot.loop import Pilot, load_config, dev_window
from bt import api

UNI = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 2e6, "adv_days": 7, "min_history_days": 60}
SIG = {"rebound": ("0 - ts_rank(sum(ext(name='hl_oiflow', field='oi_ll'), 18) - sum(ext(name='hl_oiflow', field='oi_sc'), 18), 180)", {"hold_bars": 1, "keep": 10}),
       "momentum": ("mom(bars=84)", {"hold_bars": 24})}
OFFS, FBS, STRESS = (0.0, 0.25), (1, 3, None), 20.0


def strat(name):
    e, p = SIG[name]
    return {"schema": "strategy/1", "name": name, "bar": "4h", "universe": UNI, "signal": {"type": "expression", "expr": e},
            "portfolio": {"type": "top_bottom", "n_long": 10, "n_short": 10, "gross": 1.0, "weight": "equal", "min_names": 25, **p}}


def maker(ex, off, fb, through=5.0):
    x = copy.deepcopy(ex)
    x["fill"] = {"type": "maker", "offset_sigma": off, "through_bps": through, "fallback_after_bars": fb, "slippage_bps": ex["fill"].get("slippage_bps", 5.9)}
    x["name"] = f"maker off {off} fb {fb} through {through}"
    return x


def run(P, name, ex, dk, w, **kw):
    o = api.backtest(strat(name), P.datas[dk], ex, P.store, w["from"], w["to"], panel=P.sess.panel(dk))
    m = o["metrics"]; e = o["engine"]; b = o["ledger"].bars.query("phase == 'measure'")
    r = {**kw, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
         "funding": round(float(m["funding"]), 1), "turn_day": round(float(m["turn_day"]), 3), "maxdd": round(float(m["maxdd"]), 1),
         "fill_share": e.get("maker_fill_share"), "taker_share": e.get("taker_share"), "gross_exposure": round(float(b["gross_exposure"].mean()), 3),
         "by_year": {str(k): round(float(v) * 100, 1) for k, v in b.assign(y=b["time"].astype("datetime64[ns]").dt.year).groupby("y")["net"].sum().items()}}
    print(name, r, flush=True)
    return r


def main(cfg_path, out):
    cfg = load_config(cfg_path); cfg["out"] = cfg["out"].rstrip("/") + "-a10"; cfg["campaign"] = "audit-a10"
    P = Pilot(cfg, None, log=lambda m: None); P.use("4h"); w = dev_window(P.tcfg)
    res = {"dev_window": w, "signals": {}}
    for name in SIG:
        s = res["signals"][name] = {"expr": SIG[name][0], "dev": []}
        s["taker"] = run(P, name, P.ex, P.dk, w, exec="taker")
        for off in OFFS:
            for fb in FBS:
                s["dev"].append(run(P, name, maker(P.ex, off, fb), P.dk, w, offset=off, fallback=fb))
        best = max(s["dev"], key=lambda r: r["t"]); s["choice"] = best
        s["stress"] = run(P, name, maker(P.ex, best["offset"], best["fallback"], STRESS), P.dk, w, offset=best["offset"], fallback=best["fallback"], through=STRESS)
        s["beat_taker"] = int(sum(r["net"] > s["taker"]["net"] for r in s["dev"]))
        s["look"] = bool(best["t"] >= 2.28 and s["stress"]["t"] >= 2.0 and s["beat_taker"] >= 4)
        print(name, "choice", best["offset"], best["fallback"], "| beat taker:", s["beat_taker"], "of 6 | validation look:", s["look"], flush=True)
        json.dump(res, open(out, "w"), indent=1, default=float)
    looks = [n for n in SIG if res["signals"][n]["look"]]
    if looks:
        vw = P.tcfg["validation"]["windows"][0]; dk = vw["data"]
        for k in [k for k in P.sess.panels if k != dk]:
            del P.sess.panels[k]
        P.sess.ctx.clear()
        for name in looks:
            s = res["signals"][name]; c = s["choice"]
            v = run(P, name, maker(P.ex, c["offset"], c["fallback"]), dk, vw, window=[vw["from"], vw["to"]])
            vs = run(P, name, maker(P.ex, c["offset"], c["fallback"], STRESS), dk, vw, through=STRESS)
            vt = run(P, name, P.ex, dk, vw, exec="taker")
            s["validation"] = v; s["validation_stress"] = vs; s["validation_taker"] = vt
            s["pass"] = bool(v["net"] > 0 and v["t"] >= 1.0 and vs["net"] > 0)
            print(name, "PASS" if s["pass"] else "not passed", flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
