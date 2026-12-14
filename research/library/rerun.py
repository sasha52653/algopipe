"""After the audit's fixes: (A) the weak-signal library selected again, and (B) the Binance carry claims as one Binance book.

(A) LIBRARY. The rule of build.py, unchanged, on corrected measurements (the t of the predicted side's book AFTER its
    costs, coins that vanish kept, even fifths, nothing read past a window's end). Each timeframe's book is run on both
    exchanges' development data and judged on the hidden months 21 March to 24 November 2026 on Hyperliquid AND on Binance.
    The old selection's hidden results are known (Hyperliquid: daily -1.1%, 4h -8.6%; Binance: daily +6.5%, 4h +71.4%):
    this is a repeat with a corrected rule, not a fresh look, and it is reported as such.
(B) CARRY. The claims of the Binance-first tree that were coherent there at some point (coherent, unreplicated,
    unconfirmed, shot), each main prediction a ranking test, measured again on Binance development (2021 to 20 March
    2026) at the middle of its grid and holding period: kept when the predicted side's book has t >= 2 after costs and a
    positive net. Strongest first, a signal is dropped when its ranking correlates above 0.7 with one already kept.
    The book: score = the mean of the kept signals' ranks with their signs; long the top 20 and short the bottom 20
    Binance perpetuals (at least $2M a day), equal weights, held the median holding period, no-trade band of 20. Nothing
    tuned. Judged ONCE on Binance, 21 March to 24 November 2026 (months the Binance-first campaign never measured on
    Binance): PASS = net > 0 with t >= 1, net > 0 with costs doubled and one bar late, no coin above 35% of the profit.
    For reference, the plainest carry book built the same way: rank by minus the last week's funding.
Usage: rerun.py pilots/council_bn_1.json OUT.json [library|carry|both]"""
import copy, json, os, statistics, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B                                                            # noqa: E402
from pilot.loop import Pilot, load_config                                    # noqa: E402
from pilot import mech_council as MC, tune as TU                             # noqa: E402
from bt.strategy import expr as E                                            # noqa: E402
from bt import api                                                           # noqa: E402

HID = ("2026-03-21 00:00", "2026-11-25 00:00"); WAS = ("coherent", "unreplicated", "unconfirmed", "shot")
BNH = {"4h": "bn_h", "1d": "bn1d_h"}
sgn = lambda c: -1.0 if c["expect"] == "low" else 1.0


def side(x, c):
    return None if x.get("t") is None else {"t": round(x["t"] if sgn(c) > 0 else x["t_low"], 2), "net": round(x["net"] if sgn(c) > 0 else -x["gross"] - x["cost"], 1)}


def distinct(P, co, ok, dk, frm, to):
    cx = P.sess.context(dk, {"universe": dict(co.ms["universe"])}); mv = cx.panel
    rows = (mv.times >= pd.Timestamp(frm, tz="UTC").value) & (mv.times < pd.Timestamp(to, tz="UTC").value)
    rows &= mv.times >= pd.Timestamp("2024-01-01", tz="UTC").value          # the last two years are enough to tell two rankings apart
    kept, ranks = [], []
    for c in ok:
        x = np.broadcast_to(np.asarray(E.evaluate(E.parse(c["expr"], cx.bpd), cx), float), mv["close"].shape)
        rk = pd.DataFrame(np.where(cx.universe & rows[:, None] & np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)[rows].ravel()
        cor = [float(pd.Series(rk).corr(pd.Series(q))) for q in ranks]
        c["max_corr"] = round(max([abs(v) for v in cor if v == v] + [0.0]), 2)
        if c["max_corr"] <= B.CORR:
            kept.append(c); ranks.append(rk)
    return kept


def strategy(name, bar, kept, n, venue):
    score = "(" + " + ".join(f"{'-1' if c['expect'] == 'low' else '1'} * where(notna({c['expr']}), rank({c['expr']}), 0)" for c in kept) + f") / {len(kept)}"
    return {"schema": "strategy/1", "name": name, "bar": bar, "universe": dict(B.UNI, venue=venue), "signal": {"type": "expression", "expr": score},
            "portfolio": {"type": "top_bottom", "n_long": n, "n_short": n, "gross": 1.0, "weight": "equal", "hold_bars": int(statistics.median([c["hold"][0] for c in kept])),
                          "keep": n, "min_names": max(25, 2 * n + 5)}}


def run(P, s, dk, frm, to, ex=None):
    s = dict(s, universe=dict(s["universe"], venue=P.datas[dk]["venue"]))
    o = api.backtest(s, P.datas[dk], ex or P.ex, P.store, frm, to, panel=P.sess.panel(dk)); m = o["metrics"]
    return {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
            "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "turn_day": round(float(m["turn_day"]), 3), "top_coin": m.get("top_instrument_share"),
            "alarms": [a for a in (o.get("alarms") or []) if "funding" in a or "empty" in a or "no positions" in a]}


def judge(P, s, dk):
    late = copy.deepcopy(P.ex); late["fill"]["delay_bars"] = 1
    dbl = copy.deepcopy(P.ex); dbl["cost_multiplier"] = 2.0
    v = run(P, s, dk, *HID); vl = run(P, s, dk, *HID, late); vd = run(P, s, dk, *HID, dbl)
    return {"window": list(HID), "result": v, "one_bar_late": vl, "costs_doubled": vd,
            "pass": bool(v["net"] > 0 and v["t"] >= 1 and vl["net"] > 0 and vd["net"] > 0 and (v["top_coin"] is None or v["top_coin"] <= 0.35))}


def main(cfg_path, out, what="both"):
    cfg = load_config(cfg_path); tmp = tempfile.mkdtemp(prefix="rerun-")
    cfg["out"] = os.path.join(tmp, "out"); cfg["tree"] = dict(cfg["tree"], path=os.path.join(tmp, "tree"), closed_from=[]); cfg["campaign"] = "library-rerun"
    for bar, k in (("4h", "bn_dev"), ("1d", "bn1d_dev")):                    # Binance through the hidden months
        cfg["data"][BNH[bar]] = dict(cfg["data"][k], **{"from": "2025-06-01 00:00", "to": HID[1]})
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); co = MC.MechCouncil(P, cfg["council"], "brief", cfg["model"]["key_file"])
    res = json.load(open(out)) if os.path.exists(out) else {}
    save = lambda: json.dump(res, open(out, "w"), indent=1)
    log = lambda *a: print(*a, flush=True)
    if what in ("library", "both"):
        cs = B.candidates(); lib = res.setdefault("library", {"candidates": len(cs), "books": {}})
        for bar in B.BN:
            cb = [c for c in cs if c["bar"] == bar]; P.use(bar); g = co.g_rep[bar]
            for venue, on in (("bn", {"data": B.BN[bar][0], "from": B.BN[bar][1], "to": B.DEV_TO}), ("hl", g)):
                r = co.measure(cb, on)
                for c in cb:
                    c[venue] = side(r[c["id"]][0], c)
                P.keep_panels(set())
            ok = [c for c in cb if c["bn"] and c["hl"] and c["bn"]["t"] >= B.T_BN and c["hl"]["t"] >= B.T_HL and c["bn"]["net"] > 0 and c["hl"]["net"] > 0]
            ok.sort(key=lambda c: -(c["bn"]["t"] + c["hl"]["t"]))
            kept = distinct(P, co, ok, g["data"], g["from"], g["to"])
            book = lib["books"][bar] = {"measured": len(cb), "both_venues": len(ok), "signals": [{k: c[k] for k in ("claim", "tree", "name", "expr", "expect", "hold", "bn", "hl", "max_corr")} for c in kept]}
            log(bar, "library:", len(kept), "signals of", len(ok), "on both venues, of", len(cb), "measured")
            for c in kept:
                log("  ", c["name"][:60], "| bn t", c["bn"]["t"], "| hl t", c["hl"]["t"], "| hold", c["hold"][0])
            save()
            if len(kept) < B.MIN_SIGNALS:
                book["judged"] = f"not judged: fewer than {B.MIN_SIGNALS} signals"; save(); continue
            s = strategy(f"library_{bar}", bar, kept, B.N, "hyperliquid"); book["strategy"] = s
            book["binance_dev"] = run(P, s, B.BN[bar][0], B.BN[bar][1], B.DEV_TO); log(bar, "binance dev", book["binance_dev"]); P.keep_panels(set())
            book["hyperliquid_dev"] = run(P, s, g["data"], g["from"], g["to"]); log(bar, "hyperliquid dev", book["hyperliquid_dev"]); P.keep_panels(set())
            book["hyperliquid_hidden"] = judge(P, s, P.tcfg["validation"]["windows"][0]["data"]); log(bar, "HL HIDDEN", book["hyperliquid_hidden"]); P.keep_panels(set())
            book["binance_hidden"] = judge(P, s, BNH[bar]); log(bar, "BINANCE HIDDEN", book["binance_hidden"]); P.keep_panels(set()); save()
    if what in ("carry", "both"):
        claims = json.load(open(os.path.expanduser("~/algopipe-runs/tree/bn/claims.json")))["claims"]; cs = []
        for c in claims.values():
            m = next(p for p in c["predictions"].values() if p["kind"] == "main")
            if c["status"] not in WAS or m["test"] != "cross" or m["expect"] not in ("high", "low") or m["bar"] not in B.BN:
                continue
            g = m.get("grid") or {}; mid = {k: v[len(v) // 2] for k, v in g.items()}
            cs.append({"id": f"K{len(cs)}", "kind": "main", "text": c["name"], "test": "cross", "bar": m["bar"], "expr": TU._sub(m["expr"], mid) if mid else m["expr"], "grid": {},
                       "hold": [int(sorted(m["hold"])[len(m["hold"]) // 2])], "expect": m["expect"], "claim": c["id"], "name": c["name"], "status": c["status"]})
        car = res.setdefault("carry", {"candidates": len(cs), "books": {}}); log(len(cs), "carry candidates", {b: sum(c["bar"] == b for c in cs) for b in B.BN})
        for bar in B.BN:
            cb = [c for c in cs if c["bar"] == bar]
            if not cb:
                continue
            P.use(bar); dk, frm = B.BN[bar]
            r = co.measure(cb, {"data": dk, "from": frm, "to": B.DEV_TO})
            for c in cb:
                c["bn"] = side(r[c["id"]][0], c)
            ok = sorted([c for c in cb if c["bn"] and c["bn"]["t"] >= 2.0 and c["bn"]["net"] > 0], key=lambda c: -c["bn"]["t"])
            kept = distinct(P, co, ok, dk, frm, B.DEV_TO)
            book = car["books"][bar] = {"measured": len(cb), "t2_after_costs": len(ok), "signals": [{k: c[k] for k in ("claim", "name", "status", "expr", "expect", "hold", "bn", "max_corr")} for c in kept],
                                        "dropped_as_duplicates": [c["name"] for c in ok if c not in kept]}
            log(bar, "carry:", len(kept), "distinct of", len(ok), "with t >= 2, of", len(cb))
            for c in kept:
                log("  ", c["name"][:60], "| bn t", c["bn"]["t"], "| hold", c["hold"][0], "|", c["expr"][:90])
            save()
            if not kept:
                continue
            s = strategy(f"bn_carry_{bar}", bar, kept, 20, "binance"); book["strategy"] = s
            plain = strategy(f"bn_plain_carry_{bar}", bar, [{"expr": f"funding_sum(bars={42 if bar == '4h' else 7})", "expect": "low", "hold": kept[0]["hold"] if len(kept) == 1 else [s["portfolio"]["hold_bars"]]}], 20, "binance")
            book["binance_dev"] = run(P, s, dk, frm, B.DEV_TO); log(bar, "carry binance dev", book["binance_dev"])
            book["plain_carry_dev"] = run(P, plain, dk, frm, B.DEV_TO); log(bar, "plain carry binance dev", book["plain_carry_dev"]); P.keep_panels(set())
            book["binance_hidden"] = judge(P, s, BNH[bar]); log(bar, "CARRY BINANCE HIDDEN", book["binance_hidden"])
            book["plain_carry_hidden"] = judge(P, plain, BNH[bar]); log(bar, "PLAIN CARRY BINANCE HIDDEN", book["plain_carry_hidden"]); P.keep_panels(set()); save()
    save(); log("DONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
