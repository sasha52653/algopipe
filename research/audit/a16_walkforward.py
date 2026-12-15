"""Would retuning have saved the claims that failed confirmation? A claim's main prediction is judged on the sealed
months with its formula and parameters fixed on development. Here the same claims are judged with their parameters
RETUNED as time passes, by a rule fixed before any result was seen:

  THE TUNER. The variants are the ones the claim declared (its grid x its holds), nothing added. At the start of each
  calendar month, each variant is scored on its own trades of the trailing LOOKBACK days that had ALREADY ENDED (entry
  + hold before the month starts): the t of its mean net return per trade, in the predicted direction, after costs and
  funding, clustered by day. A variant needs 15 such trades on 8 separate days. The best-scored variant is traded for
  that month (A: always; B: only if its trailing mean is above zero, else nothing is traded that month). No variant
  eligible: nothing is traded. LOOKBACK is 182 days; 91 and 365 are reported beside it and choose nothing.

  THE VERDICT. The stitched trades whose entry falls in the sealed window (the confirmation window of the tree), judged as
  the gate judges: mean net > 0 and t (clustered by day) at or above the claim's confirmation bar. Beside it: the fixed
  median variant there (what the gate measured), and the stitched trades on development after the first lookback.

Only timing tests (each trade is one entry bar held h bars, so trades can be assigned to months). The claims are closed:
reading the sealed months again changes nothing for them, and no new claim is opened by this script.
Usage: a16_walkforward.py CONFIG.json TREE_DIR OUT.json"""
import json, math, os, sys, tempfile
import numpy as np, pandas as pd
from pilot.loop import Pilot, load_config, dev_window
from pilot import mech as M, mech_council as MC
from bt.util import to_ns, BAR_NS

DAY = 86400 * 10**9
LOOKS = (182, 91, 365)
MIN_N, MIN_DAYS = 15, 8


def tstat(time, v):
    """(n, mean bps, t clustered by day) of trades entered at `time` earning v."""
    if len(v) < 2:
        return {"n": int(len(v)), "net": round(float(v.mean()) * 1e4, 1) if len(v) else None, "t": None}
    m = float(v.mean()); g = pd.Series(v - m).groupby(time // DAY).sum(); se = math.sqrt(float((g ** 2).sum())) / len(v)
    return {"n": int(len(v)), "net": round(m * 1e4, 1), "t": round(m / se, 2) if se > 0 else None, "days": int(len(g))}


def months(t0, t1):
    out = []; d = pd.Timestamp(t0, unit="ns").to_period("M").to_timestamp()
    while d.value < t1:
        nx = (d + pd.offsets.MonthBegin(1)); out.append((d.value, nx.value)); d = nx
    return out


def walk(var, look, t0, t1, need_positive):
    """The stitched trades: (time, net, which variant) month by month, and how many months traded."""
    T, V, W, traded, n_m = [], [], [], 0, 0
    for s, e in months(t0, t1):
        n_m += 1; best, bk = None, None
        for k, (tm, v, hold_ns) in var.items():
            sel = (tm >= s - look * DAY) & (tm + hold_ns < s)
            if sel.sum() < MIN_N or len(np.unique(tm[sel] // DAY)) < MIN_DAYS:
                continue
            r = tstat(tm[sel], v[sel])
            if r["t"] is not None and (best is None or r["t"] > best):
                best, bk = r["t"], k
        if bk is None or (need_positive and best <= 0):
            continue
        tm, v, _ = var[bk]; sel = (tm >= s) & (tm < e)
        if sel.any():
            traded += 1; T.append(tm[sel]); V.append(v[sel]); W += [bk] * int(sel.sum())
    if not T:
        return np.array([], np.int64), np.array([]), [], 0, n_m
    return np.concatenate(T), np.concatenate(V), W, traded, n_m


def main(cfg_path, tree_dir, out):
    cfg = load_config(cfg_path); tmp = tempfile.mkdtemp(prefix="a16-")
    cfg["out"] = os.path.join(tmp, "out"); cfg["tree"] = dict(cfg["tree"], path=os.path.join(tmp, "tree"), closed_from=[]); cfg["campaign"] = "audit-a16"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); co = MC.MechCouncil(P, cfg["council"], "brief", cfg["model"]["key_file"])
    claims = json.load(open(os.path.join(os.path.expanduser(tree_dir), "claims.json")))["claims"]
    rows = []
    for c in claims.values():
        m = next(p for p in c["predictions"].values() if p["kind"] == "main")
        if "confirmation" not in c or m["test"] != "timing" or m["bar"] not in P.bars or m["bar"] not in co.g_conf or m["expect"] not in ("high", "low"):
            continue
        bar = m["bar"]; cf = co.g_conf[bar]; p = dict(m, id="x" + "".join(ch for ch in c["id"] if ch.isalnum())[:10])
        P.use(bar); dw = dev_window(P.tcfg)
        key = "_net_low" if m["expect"] == "low" else "_net"; var = {}
        for part in (co.measure([p], detail=True)[p["id"]], co.measure([p], cf, detail=True)[p["id"]]):
            for r in part:
                if "_time" not in r:
                    continue
                k = json.dumps([r["combo"], r["hold"]], sort_keys=True); a = var.setdefault(k, [[], [], int(r["hold"]) * BAR_NS[bar]])
                a[0].append(np.asarray(r["_time"], np.int64)); a[1].append(np.asarray(r[key], float))
        P.use(bar); P.keep_panels(set())
        var = {k: (np.concatenate(a[0]), np.concatenate(a[1]), a[2]) for k, a in var.items()}
        var = {k: (t[np.argsort(t, kind="stable")], v[np.argsort(t, kind="stable")], h) for k, (t, v, h) in var.items()}
        if not var:
            rows.append({"claim": c["id"], "name": c["name"][:90], "error": "no variant could be measured"}); continue
        c0, c1, d0 = to_ns(cf["from"]), to_ns(cf["to"]), min(t[0] for t, _, _ in var.values() if len(t))
        seal = lambda t: (t >= c0) & (t < c1)
        fixed = {k: tstat(t[seal(t)], v[seal(t)]) for k, (t, v, _) in var.items()}
        devt = {k: tstat(t[t < c0], v[t < c0]) for k, (t, v, _) in var.items()}
        ft = sorted(x["t"] for x in fixed.values() if x["t"] is not None)
        bestdev = max((k for k in devt if devt[k]["t"] is not None), key=lambda k: devt[k]["t"], default=None)
        alone = (c.get("replication") or {}).get("state") != "holds"
        need = float(co.ms["confirm_t_alone" if alone else "confirm_t"])
        rec = {"claim": c["id"], "name": c["name"][:90], "status": c["status"], "bar": bar, "variants": len(var), "expect": m["expect"],
               "gate": {k: c["confirmation"].get(k) for k in ("state", "med_t", "med_net")}, "need_t": need,
               "dev_median_t": (m.get("result") or {}).get("med_t"), "first_trade": str(pd.Timestamp(d0, unit="ns"))[:10],
               "sealed_fixed_median_t": round(float(np.median(ft)), 2) if ft else None,
               "sealed_fixed_best_dev_variant": fixed.get(bestdev), "sealed_fixed_each": fixed, "walk": {}}
        for look in LOOKS:
            for name, pos in (("A", False), ("B", True)):
                t, v, w, traded, n_m = walk(var, look, d0 + look * DAY, c1, pos)
                s = seal(t); d = t < c0
                ms_, me_ = months(c0, c1)[0][0], c1
                rec["walk"][f"{look}{name}"] = {"sealed": tstat(t[s], v[s]), "dev_oos": tstat(t[d], v[d]),
                                                "sealed_months_traded": int(len(np.unique(pd.to_datetime(t[s]).to_period("M")))) if s.any() else 0,
                                                "sealed_variants_used": int(len({w[i] for i in np.flatnonzero(s)}))}
        a = rec["walk"]["182A"]["sealed"]; b = rec["walk"]["182B"]["sealed"]
        ok = lambda r: r["t"] is not None and r["net"] is not None and r["net"] > 0 and r["t"] >= need
        rec["passes_182A"], rec["passes_182B"] = ok(a), ok(b)
        rows.append(rec); print(c["id"], "gate", rec["gate"], "| 182A", a, "| 182B", b, flush=True)
    json.dump({"config": cfg_path, "tree": tree_dir, "claims": rows}, open(out, "w"), indent=1, default=str); print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
