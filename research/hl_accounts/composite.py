"""One composite of every claim that was coherent on development, traded with a no-trade band, judged once.

Fixed before any validation number is seen:
  signals    every claim of the tree that reached coherence on development (now coherent, or closed after its own validation
             shot: its outcome there plays no part) and whose main prediction is a cross-sectional test. Its formula is the
             main prediction's, each grid parameter at its middle value, negated when the claim expects low values to win.
  composite  per timeframe: each signal ranked across the universe's coins (centred, -0.5..0.5), the composite is the mean
             of the ranks a coin has (at least MIN_SIGNALS of them).
  book       long the top 10, short the bottom 10 of the composite ($2M universe, at least 25 names), no stops.
  tuned on development only: the no-trade band keep in {0, 10, 20} and hold_bars in {1, 3}; per timeframe the pair with
             the highest development t is taken.
  judged     the 4h book and the daily book, half each, on 21 June to 24 November 2026: PASS if net > 0 with t >= 1
             (the campaigns' validation rule). Each book alone is reported too.
Usage: composite.py CONFIG OUT.json [--dev-only]"""
import gc, json, sys
import numpy as np, pandas as pd
from pilot.loop import Pilot, load_config, dev_window
from pilot import mech as M, tune as TU
from bt import api
from bt.strategy import expr as E
from bt.validation import daily

MIN_SIGNALS = 2
KEEPS, HOLDS, N = (0, 10, 20), (1, 3), 10
UNI = {"min_adv_usd": 2e6, "adv_days": 7, "min_history_days": 60}
VAL = {"4h": "hl_v", "1d": "hl1d_v"}


def signals(tree: M.Tree, bar: str) -> list[dict]:
    out = []
    for c in tree.claims.values():
        if c["status"] not in ("coherent", "shot"):
            continue
        m = next(p for p in c["predictions"].values() if p["kind"] == "main")
        if m["test"] != "cross" or m["bar"] != bar or m["expect"] not in ("high", "low"):
            continue
        mid = {k: v[len(v) // 2] for k, v in (m.get("grid") or {}).items()}
        out.append({"claim": c["id"], "name": c["name"], "expr": TU._sub(m["expr"], mid) if mid else m["expr"], "sign": 1.0 if m["expect"] == "high" else -1.0})
    return out


def composite(cx, sigs: list[dict]) -> tuple[np.ndarray, list]:
    uni = cx.universe; acc = np.zeros(uni.shape); cnt = np.zeros(uni.shape); used = []
    for s in sigs:
        try:
            x = np.asarray(E.evaluate(E.parse(s["expr"], cx.bpd), cx), float)
        except Exception as e:                                                # noqa: BLE001
            used.append({**s, "error": f"{type(e).__name__}: {str(e)[:120]}"}); continue
        r = pd.DataFrame(np.where(uni & np.isfinite(x), s["sign"] * x, np.nan)).rank(axis=1, pct=True).to_numpy() - 0.5
        ok = np.isfinite(r); acc += np.where(ok, r, 0.0); cnt += ok
        used.append({**s, "coverage": round(float(ok[uni].mean()), 3)})
    return np.where(cnt >= MIN_SIGNALS, acc / np.maximum(cnt, 1), np.nan), used


def strat(bar: str, keep: int, hold: int) -> dict:
    return {"schema": "strategy/1", "name": f"composite {bar} keep {keep} hold {hold}", "bar": bar, "universe": {"venue": "hyperliquid", "kind": "perp", **UNI},
            "signal": {"type": "expression", "expr": "mom(bars=1)"},          # replaced by the composite
            "portfolio": {"type": "top_bottom", "n_long": N, "n_short": N, "gross": 1.0, "weight": "equal", "hold_bars": hold, "min_names": 25, **({"keep": keep} if keep else {})}}


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 5 or x.std() == 0:
        return {"days": int(len(x))}
    eq = (1 + x).cumprod()
    return {"days": int(len(x)), "net": round(float(x.mean() * 36500), 1), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2),
            "sharpe": round(float(x.mean() / x.std() * np.sqrt(365)), 2), "maxdd": round(float((1 - eq / eq.cummax()).max() * 100), 1)}


def drop(P, keep=None):
    for k in [k for k in P.sess.panels if k != keep]:
        del P.sess.panels[k]
    for ck in list(P.sess.ctx):
        del P.sess.ctx[ck]
    gc.collect()


def main(cfg_path, out, dev_only=False):
    cfg = load_config(cfg_path); P = Pilot(cfg, None, log=lambda m: None); tree = M.Tree(cfg["tree"]["path"])
    res = {"signals": {}, "dev": {}, "choice": {}, "validation": {}}; dev_d, val_d = {}, {}
    for bar in ("4h", "1d"):
        P.use(bar); sigs = signals(tree, bar); w = dev_window(P.tcfg)
        cx = P.sess.context(P.dk, {"universe": dict(UNI)}); x, used = composite(cx, sigs)
        res["signals"][bar] = used
        print(bar, len(sigs), "signals:", [(u["claim"], u.get("coverage", u.get("error"))) for u in used], flush=True)
        best = None
        for keep in KEEPS:
            for hold in HOLDS:
                s = strat(bar, keep, hold)
                o = api.backtest(s, P.datas[P.dk], P.ex, P.store, w["from"], w["to"], panel=P.sess.panel(P.dk), signal=x, cx=cx)
                m = o["metrics"]; d = daily(o["ledger"].bars)
                row = {"keep": keep, "hold": hold, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                       "funding": round(float(m["funding"]), 1), "turn_day": round(float(m["turn_day"]), 3), "maxdd": round(float(m["maxdd"]), 1)}
                res["dev"].setdefault(bar, []).append(row); print("  dev", bar, row, flush=True)
                if best is None or row["t"] > best[0]["t"]:
                    best = (row, d)
        res["choice"][bar] = best[0]; dev_d[bar] = best[1]
        if dev_only:
            continue
        vw = P.tcfg["validation"]["windows"][0]; dk = vw["data"]
        del cx, x, o; gc.collect()
        drop(P, keep=dk)                                                      # the validation tables alone: both do not fit in memory
        cxv = P.sess.context(dk, {"universe": dict(UNI)}); xv, _ = composite(cxv, sigs)
        s = strat(bar, best[0]["keep"], best[0]["hold"])
        o = api.backtest(s, P.datas[dk], P.ex, P.store, vw["from"], vw["to"], panel=P.sess.panel(dk), signal=xv, cx=cxv)
        m = o["metrics"]; val_d[bar] = daily(o["ledger"].bars)
        del cxv, xv, o; drop(P)
        res["validation"][bar] = {"net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "gross": round(float(m["gross"]), 1), "cost": round(float(m["cost"]), 1),
                                  "turn_day": round(float(m["turn_day"]), 3), "maxdd": round(float(m["maxdd"]), 1), "top_instrument_share": m.get("top_instrument_share")}
    both = lambda d: pd.concat([d["4h"], d["1d"]], axis=1).mean(axis=1, skipna=False) if len(d) == 2 else pd.Series(dtype=float)
    res["dev_combined"] = stats(both(dev_d)); res["dev_corr"] = round(float(pd.concat([dev_d["4h"], dev_d["1d"]], axis=1).corr().iloc[0, 1]), 2)
    if not dev_only:
        res["validation_combined"] = stats(both(val_d))
        v = res["validation_combined"]; res["pass"] = bool(v.get("net", -1) > 0 and v.get("t", -9) >= 1.0)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "signals"}, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv[1:]; dev = "--dev-only" in a
    a = [x for x in a if x != "--dev-only"]
    main(a[0], a[1], dev)
