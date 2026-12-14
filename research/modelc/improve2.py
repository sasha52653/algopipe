"""Model C improvement round 2: five changes against the baseline on two sets, rules in improve2_protocol.json (frozen
before any fit). Usage: improve2.py pilots/council_tf_11.json hl|bn|compare OUT_DIR"""
import copy, gc, json, os, sys
import numpy as np, pandas as pd
import features as F
from pilot.loop import Pilot, load_config
from bt import api
from bt.data.panel import asset_of

SEEDS = list(range(8)); END = F.END
SET = {"hl": {"w0": "2024-10-01 04:00"}, "bn": {"w0": "2024-08-01 04:00"}}
ORDER = ("base", "c3_funding", "c4_hold5d", "c2_listed", "c5_netfund_stop", "c1_refit30")


def config(cfg_path, which):
    c = load_config(cfg_path); c["name"] = c["campaign"] = f"modelc-improve2-{which}"; c["out"] = f"~/algopipe-runs/pilots/modelc-improve2-{which}"
    for k in ("kb", "paper_enroll", "memory", "reference"):
        c.pop(k, None)
    d = c["data"]; hl, bn = d["hl_dev"], d["bn_dev"]
    one = lambda x, **kw: {**dict(x, snapshot=F.SNAP, tables=["bars", "funding"], to="2026-12-01 00:00", precision="float32"), **kw}
    hl_plain = {k: v for k, v in hl.items() if k not in ("extra", "flow_from")}
    t = c["timeframes"]["4h"]; c["timeframes"] = {"4h": t}; w0 = SET[which]["w0"]
    if which == "hl":
        c["data"] = {"hl_dev": one(hl), "bn_dev": one(bn, **{"from": "2022-01-01 00:00"}), "tail": one(hl, **{"from": "2025-06-15 00:00"}),
                     "hl_list": one(hl_plain, **{"from": "2023-05-01 00:00"}, tables=["bars"])}
        t["dev"] = {"data": "hl_dev", "from": w0, "to": END}; extra = ["bn_dev"]
    else:
        c["data"] = {"bn_dev": one(bn, **{"from": "2020-12-01 00:00"}), "tail": one(bn, **{"from": "2025-06-15 00:00"}),
                     "hl_u": one(hl_plain, **{"from": "2024-06-01 00:00"}), "hl_list": one(hl_plain, **{"from": "2023-05-01 00:00"}, tables=["bars"])}
        t["dev"] = {"data": "bn_dev", "from": w0, "to": END}; extra = []
    t["validation"] = {"gate": t["validation"]["gate"], "windows": [{"name": "unused_tail", "data": "tail", "from": END, "to": "2026-12-01 00:00"}]}
    t["tradable_check"] = False
    t["ml"] = dict(t["ml"], refit={"every": "90d", "from": w0}, seeds=SEEDS, compute={"vps_workers": 1}, train_extra=extra, train_note="rows before each refit")
    return c


def listing_times(P) -> dict:
    pn = P.sess.panel("hl_list"); c = np.asarray(pn["close"]); first = np.where(np.isfinite(c).any(0), np.isfinite(c).argmax(0), -1); out = {}
    for j, i in enumerate(pn.instruments):
        if first[j] >= 0:
            a = asset_of(i, {}).upper(); out[a] = min(out.get(a, 1 << 62), int(pn.times[first[j]]))
    return out


def hl_mask(P, base, mv):
    cx = P.sess.context("hl_u", {"universe": {k: v for k, v in base["universe"].items() if k not in ("venue", "kind")}}); hp = cx.panel
    col = {}
    for j, i in enumerate(hp.instruments):
        col.setdefault(asset_of(i, {}).upper(), []).append(j)
    pos = {int(t): k for k, t in enumerate(hp.times)}; rows = np.array([pos.get(int(t), -1) for t in mv.times]); m = np.zeros(mv.shape, bool)
    for j, i in enumerate(mv.instruments):
        js = col.get(asset_of(i, {}).upper())
        if js:
            m[rows >= 0, j] = cx.universe[rows[rows >= 0]][:, js].any(1)
    return m


def variant(base, name, listed):
    s = copy.deepcopy(base); ms = s["signal"]["model_spec"]; s["name"] = base["name"] + " / " + name
    if name == "c2_listed":
        ms["train_listed"] = listed
    if name == "c3_funding":
        s["signal"]["post"] = [{"op": "minus_funding", "bars": 18, "lookback_days": 3}] + list(s["signal"].get("post", []))
    if name == "c4_hold5d":
        s["portfolio"] = dict(s["portfolio"], hold_bars=30)
    if name == "c5_netfund_stop":
        ms["label"] = dict(ms["label"], net_of_funding=True)
        s["risk"] = list(s.get("risk") or []) + [{"rule": "stop", "side": "short", "sigma": 2.5, "horizon_bars": 18, "check": "close"}]
    return s


def daily(b):
    day = pd.to_datetime(b["time"].to_numpy() - 1, unit="ns").floor("D")
    return b.groupby(day.to_numpy())[["net", "gross", "fees", "slippage", "funding"]].sum()


def run_set(cfg_path, which, out_dir):
    P = Pilot(config(cfg_path, which), None, log=lambda m: print(m, flush=True)); P.use("4h")
    base = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    if which == "bn":
        base["universe"] = dict(base["universe"], venue="binance")
    listed = listing_times(P); print("listed coins", len(listed), flush=True)
    mv = P.sess.panel(P.dk); mv = mv.main_view() if hasattr(mv, "main_view") else mv
    mask = hl_mask(P, base, mv) if which == "bn" else None
    refit0 = dict(P.refit, seeds=SEEDS); print("refit", refit0, flush=True)
    for name in ORDER:
        path = os.path.join(out_dir, f"{which}_{name}.json")
        if os.path.exists(path):
            continue
        s = P.ml_fill(variant(base, name, listed))
        P.refit = dict(refit0, every="30d") if name == "c1_refit30" else refit0
        P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect()             # the training job builds its own panels: this process holds none meanwhile
        try:
            sig = np.asarray(P.ml_signal(s), float)
        finally:
            P.refit = refit0
        if mask is not None:
            sig = np.where(mask, sig, np.nan)
        o = api.backtest(s, P.datas[P.dk], P.ex, P.store, SET[which]["w0"], END, panel=P.sess.panel(P.dk), signal=sig)
        m = o["metrics"]; b = o["ledger"].bars; b = b[b["phase"] == "measure"]; d = daily(b)
        r = {"set": which, "variant": name, "net": round(float(m["net"]), 1), "t": round(float(m["tstat"]), 2), "sharpe": round(float(m["sharpe"]), 2), "gross": round(float(m["gross"]), 1),
             "cost": round(float(m["cost"]), 1), "funding": round(float(m["funding"]), 1), "maxdd": round(float(m["maxdd"]), 1), "top_coin": m.get("top_instrument_share"),
             "by_year": F.by_year(b), "days": [str(x)[:10] for x in d.index], "daily_net": [float(x) for x in d["net"]]}
        json.dump(r, open(path, "w")); print(which, name, {k: r[k] for k in ("net", "t", "maxdd", "cost", "funding")}, flush=True)
    print("SET DONE", which, flush=True)


def compare(out_dir):
    P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve2_protocol.json")))
    res = {"protocol": P["adoption_rule"], "sets": {}, "adopted": []}
    for which in ("hl", "bn"):
        b = json.load(open(os.path.join(out_dir, f"{which}_base.json"))); bs = pd.Series(b["daily_net"], index=b["days"]); rows = {"base": {k: b[k] for k in ("net", "t", "maxdd", "cost", "funding")}}
        for name in ORDER[1:]:
            p = os.path.join(out_dir, f"{which}_{name}.json")
            if not os.path.exists(p):
                rows[name] = {"missing": True}; continue
            v = json.load(open(p)); vs = pd.Series(v["daily_net"], index=v["days"]); dd = (vs - bs).dropna()
            pt = float(dd.mean() / dd.std() * np.sqrt(len(dd))) if dd.std() > 0 else 0.0
            rows[name] = {**{k: v[k] for k in ("net", "t", "maxdd", "cost", "funding")}, "diff_pct_yr": round(float(dd.mean()) * 365 * 100, 1), "paired_t": round(pt, 2),
                          "wins": bool(v["net"] > b["net"] and pt >= 2)}
        res["sets"][which] = rows
    for name in ORDER[1:]:
        if all(res["sets"][w].get(name, {}).get("wins") for w in ("hl", "bn")):
            res["adopted"].append(name)
    json.dump(res, open(os.path.join(out_dir, "compare.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cfg, which, out = sys.argv[1:4]; out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    compare(out) if which == "compare" else run_set(cfg, which, out)
