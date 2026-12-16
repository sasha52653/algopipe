"""Intraday stage 1: a walk-forward model on 5m / 15m bars with flow inputs, read before costs (protocol.json, frozen
before any run). Usage: stage1.py pilots/council_tf_10.json pilots/council_tf_11.json bn_5m|bn_15m OUT.json [selective]
selective: stage 1b (selective_protocol.json): the same cached scores, a tranche only at bars of unusual strength."""
import copy, gc, json, math, os, sys
import numpy as np, pandas as pd
from pilot.loop import Pilot, load_config
from bt.util import to_ns, BAR_NS

END = "2026-11-25 00:00"
SETS = {"bn_5m": {"bar": "5m", "data": "bn5m_dev", "data_from": "2024-12-15 00:00", "trade_from": "2025-03-01 00:00", "H": 6, "refit": {"every": "7d", "train_window": "60d"}, "holds": (3, 6, 12)},
        "bn_15m": {"bar": "15m", "data": "bn15m_dev", "data_from": "2023-06-15 00:00", "trade_from": "2024-01-01 00:00", "H": 8, "refit": {"every": "14d", "train_window": "120d"}, "holds": (4, 8, 16)}}
COSTS = {"maker_fee_1.5": 1.5e-4, "taker_fee_4.5": 4.5e-4, "taker_10.4": 10.4e-4}; N_SIDE = 5; MIN_NAMES = 15


def config(c10, c11, S):
    c = load_config(c10); ref = json.load(open(c11)); c["bt_fingerprint"] = ref["bt_fingerprint"]
    c["name"] = c["campaign"] = "intraday-stage1-" + S["bar"]; c["out"] = "~/algopipe-runs/pilots/" + c["name"]
    for k in ("kb", "paper_enroll", "memory", "reference"):
        c.pop(k, None)
    d = dict(c["data"][S["data"]], to="2026-12-01 00:00"); d["from"] = S["data_from"]
    c["data"] = {S["data"]: d, "tail": dict(d, **{"from": "2026-09-01 00:00"})}
    t = copy.deepcopy(ref["timeframes"]["4h"]); t["dev"] = {"data": S["data"], "from": S["trade_from"], "to": END}
    t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "tail", "from": END, "to": "2026-12-01 00:00"}]}
    t["tradable_check"] = False; t.pop("holdout", None); t["holdout"] = {"windows": []}
    t["ml"] = {"refit": {**S["refit"], "from": S["trade_from"]}, "seeds": [0, 1, 2], "subsample_every_bars": None, "min_train_rows": 20000, "compute": {"vps_workers": 1}, "train_extra": [],
               "train_note": "the trailing window before each refit"}
    c["timeframes"] = {S["bar"]: t}
    return c


def tstat(d):
    return round(float(d.mean() / d.std() * math.sqrt(len(d))), 2) if len(d) > 2 and d.std() > 0 else None


def strength(sig, rows):
    """Each bar's mean score of its 5 highest names minus that of its 5 lowest (NaN where too few names)."""
    out = np.full(len(sig), np.nan)
    for t in np.flatnonzero(rows):
        v = sig[t][np.isfinite(sig[t])]
        if len(v) >= MIN_NAMES:
            v = np.sort(v); out[t] = v[-N_SIDE:].mean() - v[:N_SIDE].mean()
    return out


def qualifies(st, q, window):
    """Bars whose strength is at or above the q-th percentile of the strengths of the `window` bars BEFORE them."""
    thr = pd.Series(st).rolling(window, min_periods=window // 2).quantile(q / 100.0).shift(1).to_numpy()
    return np.isfinite(st) & np.isfinite(thr) & (st >= thr)


def book(sig, close, fund, times, rows, H, only=None):
    """The staggered top/bottom book's bar returns before costs, funding and notional traded. only: the bars that may open a tranche."""
    T, N = sig.shape; tgt = np.zeros((T, N))
    for t in np.flatnonzero(rows if only is None else rows & only):
        s = sig[t]; ok = np.flatnonzero(np.isfinite(s))
        if len(ok) < MIN_NAMES:
            continue
        o = ok[np.argsort(s[ok], kind="stable")]; tgt[t, o[-N_SIDE:]] = 0.5 / N_SIDE; tgt[t, o[:N_SIDE]] = -0.5 / N_SIDE
    w = pd.DataFrame(tgt).rolling(H, min_periods=1).sum().to_numpy() / H
    with np.errstate(all="ignore"):
        r = close[1:] / close[:-1] - 1.0
    r = np.where(np.isfinite(r), r, 0.0); g = np.zeros(T); f = np.zeros(T); tr = np.zeros(T)
    g[1:] = (w[:-1] * r).sum(1); f[1:] = -(w[:-1] * np.nan_to_num(fund[1:])).sum(1); tr[1:] = np.abs(np.diff(w, axis=0)).sum(1); tr[0] = np.abs(w[0]).sum()
    book.exposure = float(np.abs(w[rows]).sum(1).mean())
    return g, f, tr


def summ(g, f, tr, times, rows):
    m = rows.copy(); day = pd.to_datetime(times[m] - 1, unit="ns").floor("D").to_numpy()
    d = pd.DataFrame({"g": g[m], "f": f[m], "tr": tr[m]}).groupby(day).sum(); n = len(d); yr = 365 * 100
    out = {"days": n, "before_costs_pct_yr": round(float(d.g.mean()) * yr, 1), "t_before_costs": tstat(d.g), "funding_pct_yr": round(float(d.f.mean()) * yr, 1),
           "turnover_per_day": round(float(d.tr.mean()), 2), "gain_per_unit_traded_bps": round(float((d.g.sum() + d.f.sum()) / d.tr.sum()) * 1e4, 2) if d.tr.sum() > 0 else None}
    out["break_even_cost_bps_a_side"] = out["gain_per_unit_traded_bps"]
    for k, c in COSTS.items():
        x = d.g + d.f - c * d.tr; out["net_" + k] = {"pct_yr": round(float(x.mean()) * yr, 1), "t": tstat(x)}
    hy = d.assign(h=[f"{p.year}H{1 if p.month <= 6 else 2}" for p in pd.to_datetime(d.index)])
    out["by_half_year"] = {k: {"before_costs_pct": round(float(v.g.sum()) * 100, 1), "t": tstat(v.g), "net_maker_fee_pct": round(float((v.g + v.f - 1.5e-4 * v.tr).sum()) * 100, 1)} for k, v in hy.groupby("h")}
    return out


def ic(sig, close, times, rows, H):
    T = len(close)
    with np.errstate(all="ignore"):
        fwd = np.full(close.shape, np.nan); fwd[:-H] = close[H:] / close[:-H] - 1.0
    out = []; idx = np.flatnonzero(rows)[::H]
    for t in idx:
        ok = np.isfinite(sig[t]) & np.isfinite(fwd[t])
        if ok.sum() >= MIN_NAMES:
            a = pd.Series(sig[t, ok]).rank(); b = pd.Series(fwd[t, ok] - fwd[t, ok].mean()).rank(); out.append((times[t], a.corr(b)))
    s = pd.Series([v for _, v in out], index=pd.to_datetime([t for t, _ in out], unit="ns")); d = s.groupby(s.index.floor("D")).mean()
    return {"mean": round(float(s.mean()), 4), "t_daily": tstat(d), "periods": int(len(s))}


def main(c10, c11, which, out, selective=None):
    S = SETS[which]; cfg = config(c10, c11, S); P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use(S["bar"])
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    s = copy.deepcopy(base); s["bar"] = S["bar"]; s["name"] = "intraday stage 1 " + which
    s["universe"] = dict(s["universe"], venue="binance", top_n_by_adv=30)
    s["signal"]["model_spec"]["label"] = dict(s["signal"]["model_spec"]["label"], bars=S["H"])
    s["portfolio"] = dict(s["portfolio"], hold_bars=S["H"])
    P.refit = dict(P.refit, train_window=S["refit"]["train_window"])           # the harness's refit keeps only every/from/seeds: the moving window is set here
    s = P.ml_fill(s); print("refit", P.refit, "| label", s["signal"]["model_spec"]["label"], "| columns", len(s["signal"]["model_spec"]["features"]["columns"]), flush=True)
    P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()
    sig = np.asarray(P.ml_signal(s), float)
    pn = P.sess.panel(P.dk); pn = pn.main_view() if hasattr(pn, "main_view") else pn
    close = np.asarray(pn["close"], float); fund = np.asarray(pn["funding"], float) if "funding" in pn.fields else np.zeros_like(close); times = np.asarray(pn.times)
    rows = (times >= to_ns(S["trade_from"])) & (times < to_ns(END)) & np.isfinite(sig).any(1)
    if selective:
        res = {"set": which, "protocol": "research/intraday/selective_protocol.json", "bar": S["bar"], "runs": {}}; st = strength(sig, rows); bpd = int(86400e9 // BAR_NS[S["bar"]])
        for q in (90, 80, 95):
            on = qualifies(st, q, 30 * bpd)
            for H in S["holds"]:
                g, f, tr = book(sig, close, fund, times, rows, H, on); r = summ(g, f, tr, times, rows)
                r.update(share_of_bars_trading=round(float(on[rows].mean()), 3), mean_gross_exposure=round(book.exposure, 3)); res["runs"][f"Q{q}_hold{H}"] = r
                print(f"Q{q} hold {H}", {k: r[k] for k in ("before_costs_pct_yr", "t_before_costs", "turnover_per_day", "break_even_cost_bps_a_side", "share_of_bars_trading", "mean_gross_exposure")}, {k: r[k] for k in r if k.startswith("net_")}, flush=True)
        m = res["runs"][f"Q90_hold{S['H']}"]
        res["verdict"] = {"maker_worth_studying": bool(m["before_costs_pct_yr"] > 0 and (m["t_before_costs"] or 0) >= 3 and (m["break_even_cost_bps_a_side"] or 0) >= 3.0),
                          "taker": bool(m["net_taker_10.4"]["pct_yr"] > 0 and (m["net_taker_10.4"]["t"] or 0) >= 2)}
        json.dump(res, open(out, "w"), indent=1, default=str); print("VERDICT", res["verdict"], "DONE", flush=True); return
    res = {"set": which, "protocol": "research/intraday/protocol.json", "bar": S["bar"], "label_bars": S["H"], "refit": P.refit, "coins_in_panel": int(close.shape[1]),
           "names_scored_per_bar": float(np.isfinite(sig[rows]).sum(1).mean()), "first": str(pd.Timestamp(times[rows][0], unit="ns")), "last": str(pd.Timestamp(times[rows][-1], unit="ns")),
           "bars_per_day": int(86400e9 // BAR_NS[S["bar"]]), "holds": {}}
    for H in S["holds"]:
        g, f, tr = book(sig, close, fund, times, rows, H); r = summ(g, f, tr, times, rows); r["rank_corr"] = ic(sig, close, times, rows, H); res["holds"][str(H)] = r
        print("hold", H, {k: r[k] for k in ("before_costs_pct_yr", "t_before_costs", "turnover_per_day", "break_even_cost_bps_a_side")}, {k: r[k] for k in r if k.startswith("net_")}, r["rank_corr"], flush=True)
        json.dump(res, open(out, "w"), indent=1, default=str)
    m = res["holds"][str(S["H"])]
    res["verdict"] = {"signal": bool(m["before_costs_pct_yr"] > 0 and (m["t_before_costs"] or 0) >= 3), "taker": bool(m["net_taker_10.4"]["pct_yr"] > 0 and (m["net_taker_10.4"]["t"] or 0) >= 2)}
    res["verdict"]["maker_worth_studying"] = bool(res["verdict"]["signal"] and (m["break_even_cost_bps_a_side"] or 0) >= 3.0)
    json.dump(res, open(out, "w"), indent=1, default=str); print("VERDICT", res["verdict"], "DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
