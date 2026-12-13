"""The weak-signal library: effects too small to pass alone, combined and judged once as one book.

Every claim was judged alone and needed t >= 2 on its development data and again later; a real edge with a Sharpe of 0.4
cannot do that, but several such edges together can. The rule, fixed before the hidden months are read:

  candidates   the main prediction of every claim in the trees `bn` and `joint` that is a cross test and whose own
               development result had a median t >= 1 in its predicted direction; taken at the middle of its grid and
               its middle holding period. What later happened to the claim (replication, confirmation, a judged strategy)
               is NOT used: dropping the ones that failed on the hidden months would select on them.
  two venues   each candidate is measured on Binance (2021 to 20 March 2026) and on Hyperliquid (2024 to 20 March 2026).
               It enters the library when the effect has the predicted sign on both: t >= 1.5 on Binance and t >= 0.5 on
               Hyperliquid, after costs. (A formula one exchange cannot compute is out.)
  distinct     strongest first (the sum of the two t), a signal is dropped when its ranking of coins correlates above
               0.7 in absolute value with one already kept (on Hyperliquid's development bars).
  the book     per timeframe with at least 4 signals: score = the mean of the signals' cross-sectional ranks, each with
               its sign (a coin without a value for a signal gets 0 from it); long the top 10, short the bottom 10 on
               Hyperliquid, equal weights, held the signals' median holding period, with a no-trade band of 10.
               Nothing is tuned.
  judged once  on Hyperliquid, 21 March to 24 November 2026: PASS = net > 0 with t >= 1, net > 0 with costs doubled and
               with trades one bar late, no coin above 35% of the profit.
Usage: build.py pilots/council_bn_1.json OUT.json [nojudge]"""
import copy, json, os, statistics, sys, tempfile
import numpy as np, pandas as pd
from pilot.loop import Pilot, load_config
from pilot import mech as M, mech_council as MC, tune as TU, observe as OB
from bt.strategy import expr as E
from bt import api

E.MAX_NODES, E.MAX_DEPTH = 4000, 14          # the combined score is one long formula; the limits are for what a model may write
TREES = ("~/algopipe-runs/tree/bn", "~/algopipe-runs/tree/joint")
BN = {"4h": ("bn_dev", "2021-06-01 00:00"), "1d": ("bn1d_dev", "2021-01-01 00:00")}; DEV_TO = "2026-03-21 00:00"
T_BN, T_HL, CORR, MIN_SIGNALS, N, KEEP = 1.5, 0.5, 0.7, 4, 10, 10
UNI = {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 2e6, "adv_days": 7, "min_history_days": 60}


def candidates():
    out, seen = [], set()
    for tp in TREES:
        for c in json.load(open(os.path.join(os.path.expanduser(tp), "claims.json")))["claims"].values():
            m = next(p for p in c["predictions"].values() if p["kind"] == "main"); r = m.get("result") or {}
            if m["test"] != "cross" or m["expect"] not in ("high", "low") or r.get("med_t") is None or r["med_t"] < 1.0 or m["bar"] not in BN:
                continue
            g = m.get("grid") or {}; mid = {k: v[len(v) // 2] for k, v in g.items()}
            ex = TU._sub(m["expr"], mid) if mid else m["expr"]; h = sorted(m["hold"])[len(m["hold"]) // 2]
            key = (m["bar"], "".join(ex.split()))
            if key in seen:
                continue
            seen.add(key)
            out.append({"id": f"L{len(out)}", "kind": "main", "text": c["name"], "test": "cross", "bar": m["bar"], "expr": ex, "grid": {}, "hold": [int(h)], "expect": m["expect"],
                        "claim": c["id"], "tree": os.path.basename(tp), "name": c["name"], "own_t": r["med_t"]})
    return out


def main(cfg_path, out, nojudge=None):
    cfg = load_config(cfg_path); tmp = tempfile.mkdtemp(prefix="library-")
    cfg["out"] = os.path.join(tmp, "out"); cfg["tree"] = dict(cfg["tree"], path=os.path.join(tmp, "tree"), closed_from=[]); cfg["campaign"] = "library-1"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); co = MC.MechCouncil(P, cfg["council"], "brief", cfg["model"]["key_file"])
    cs = candidates(); print(len(cs), "candidates", {b: sum(c["bar"] == b for c in cs) for b in BN}, flush=True)
    res = {"rule": {"t_binance": T_BN, "t_hyperliquid": T_HL, "corr": CORR, "min_signals": MIN_SIGNALS, "n": N, "keep": KEEP}, "candidates": len(cs), "books": {}}
    sgn = lambda c: -1.0 if c["expect"] == "low" else 1.0
    for bar in BN:
        cb = [c for c in cs if c["bar"] == bar]
        if not cb:
            continue
        for venue, on in (("bn", {"data": BN[bar][0], "from": BN[bar][1], "to": DEV_TO}), ("hl", co.g_rep[bar])):
            r = co.measure(cb, on)
            for c in cb:
                x = r[c["id"]][0]; c[venue] = None if x.get("t") is None else {"t": round(x["t"] if sgn(c) > 0 else x["t_low"], 2), "net": round(x["net"] if sgn(c) > 0 else -x["gross"] - x["cost"], 1)}      # the t of the predicted side's book after its costs
            P.use(bar); P.keep_panels(set())
            print(bar, venue, "measured", sum(c[venue] is not None for c in cb), "of", len(cb), flush=True)
        ok = [c for c in cb if c["bn"] and c["hl"] and c["bn"]["t"] >= T_BN and c["hl"]["t"] >= T_HL and c["bn"]["net"] > 0 and c["hl"]["net"] > 0]
        ok.sort(key=lambda c: -(c["bn"]["t"] + c["hl"]["t"]))
        # distinct: the rank of each signal on Hyperliquid's development bars
        P.use(bar); g = co.g_rep[bar]; cx = P.sess.context(g["data"], {"universe": dict(co.ms["universe"])}); mv = cx.panel
        rows = (mv.times >= pd.Timestamp(g["from"], tz="UTC").value) & (mv.times < pd.Timestamp(g["to"], tz="UTC").value)
        kept, ranks = [], []
        for c in ok:
            x = np.asarray(E.evaluate(E.parse(c["expr"], cx.bpd), cx), float); x = np.broadcast_to(x, mv["close"].shape)
            rk = pd.DataFrame(np.where(cx.universe & rows[:, None] & np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).to_numpy()[rows].ravel()
            cor = [float(pd.Series(rk).corr(pd.Series(q))) for q in ranks]
            c["max_corr"] = round(max([abs(v) for v in cor if v == v] + [0.0]), 2)
            if c["max_corr"] <= CORR:
                kept.append(c); ranks.append(rk)
        del ranks
        book = {"measured": len(cb), "both_venues": len(ok), "signals": [{k: c[k] for k in ("claim", "tree", "name", "expr", "expect", "hold", "own_t", "bn", "hl", "max_corr")} for c in kept],
                "dropped_as_duplicates": [c["name"] for c in ok if c not in kept]}
        res["books"][bar] = book
        print(bar, "library:", len(kept), "signals of", len(ok), "on both venues", flush=True)
        for c in kept:
            print("  ", c["name"][:60], "| bn t", c["bn"]["t"], "| hl t", c["hl"]["t"], "| hold", c["hold"][0], flush=True)
        json.dump(res, open(out, "w"), indent=1)
        if len(kept) < MIN_SIGNALS:
            book["judged"] = f"not judged: fewer than {MIN_SIGNALS} signals"; continue
        score = "(" + " + ".join(f"{'-1' if c['expect'] == 'low' else '1'} * where(notna({c['expr']}), rank({c['expr']}), 0)" for c in kept) + f") / {len(kept)}"
        hold = int(statistics.median([c["hold"][0] for c in kept]))
        s = {"schema": "strategy/1", "name": f"library_{bar}", "bar": bar, "universe": UNI, "signal": {"type": "expression", "expr": score},
             "portfolio": {"type": "top_bottom", "n_long": N, "n_short": N, "gross": 1.0, "weight": "equal", "hold_bars": hold, "keep": KEEP, "min_names": 25}}
        book["strategy"] = s

        def run(dk, frm, to, ex=None):
            m = api.backtest(s, P.datas[dk], ex or P.ex, P.store, frm, to, panel=P.sess.panel(dk))["metrics"]
            return {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                    "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "turn_day": round(float(m["turn_day"]), 3), "top_coin": m.get("top_instrument_share")}
        book["binance_dev"] = run(BN[bar][0], BN[bar][1], DEV_TO); print(bar, "binance dev", book["binance_dev"], flush=True)
        book["hyperliquid_dev"] = run(g["data"], g["from"], g["to"]); print(bar, "hyperliquid dev", book["hyperliquid_dev"], flush=True)
        json.dump(res, open(out, "w"), indent=1)
        if nojudge:
            continue
        P.keep_panels(set()); w = P.tcfg["validation"]["windows"][0]
        late = copy.deepcopy(P.ex); late["fill"]["delay_bars"] = 1
        dbl = copy.deepcopy(P.ex); dbl["cost_multiplier"] = 2.0
        v = run(w["data"], w["from"], w["to"]); vl = run(w["data"], w["from"], w["to"], late); vd = run(w["data"], w["from"], w["to"], dbl)
        book["hidden"] = {"window": [w["from"], w["to"]], "result": v, "one_bar_late": vl, "costs_doubled": vd,
                          "pass": bool(v["net"] > 0 and v["t"] >= 1 and vl["net"] > 0 and vd["net"] > 0 and (v["top_coin"] is None or v["top_coin"] <= 0.35))}
        print(bar, "HIDDEN", book["hidden"], flush=True)
        json.dump(res, open(out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
