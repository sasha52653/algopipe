"""New kinds of data: perp premium index, spot markets, Crypto Fear & Greed.
Developed on Binance 2021-06..2024-08 against E0 (current model); rules in out/newdata_protocol.json, frozen before fitting.

  python3 newdata.py protocol
  python3 newdata.py prep          # features aligned to the existing rows -> rows_nd.npz, rows_hl_nd.npz
  python3 newdata.py fit NAME      # development fit -> out/nd_{NAME}.npz
  python3 newdata.py evaldev       # -> out/results_newdata_dev.json
  python3 newdata.py confirm WHERE / evalconfirm   # adopted families on binance | hl -> out/results_newdata_confirm.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, improve as I, tails as T

HERE = os.path.dirname(os.path.abspath(__file__))
HOUR = I.HOUR
RN, RHN = f"{B.BH}/rows_nd.npz", f"{B.BH}/rows_hl_nd.npz"
FAMILIES = {"N1_premium": ["prem"], "N2_spot": ["spot"], "N3_fng": ["fng"], "N4_all": ["prem", "spot", "fng"]}


def _read(path, cols, idx):
    if not os.path.exists(path) or os.path.getsize(path) < 100:
        return None
    df = pd.read_csv(path, index_col=0); df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated()][cols].reindex(idx)


def feats(P, where):
    mp = {k: v["symbol"] for k, v in json.load(open(f"{HERE}/data/bnc/map.json")).items() if v}
    sym = {a: (a if where == "binance" else mp.get(a)) for a in P.assets}
    r = lambda x, n: x.rolling(n, min_periods=max(2, n // 2))
    F = {}
    # --- premium index (perp vs index, Binance) ---
    d = {c: {} for c in ("p_c", "p_h", "p_l")}
    for a, s in sym.items():
        df = _read(f"{B.BH}/prem/{s}.csv", list(d), P.idx) if s else None
        if df is not None:
            for c in d:
                d[c][a] = df[c]
    pc, ph, pl = (pd.DataFrame(d[c], index=P.idx).reindex(columns=P.assets) for c in ("p_c", "p_h", "p_l"))
    p1, p3, p7 = r(pc, 6).mean(), r(pc, 18).mean(), r(pc, 42).mean()
    F["prem_c"], F["prem_1d"], F["prem_3d"] = pc, p1, p3
    F["prem_chg"] = p1 - p3
    F["prem_rng_1d"] = r(ph - pl, 6).mean()
    F["prem_z7"] = (p1 - p7) / r(pc, 42).std()
    # --- spot market (Binance spot vs Binance perp) ---
    d = {c: {} for c in ("s_qv", "s_tbq", "pv", "ptb")}
    for a, s in sym.items():
        if not s:
            continue
        sp = _read(f"{B.BH}/spot/{s}.csv", ["s_qv", "s_tbq"], P.idx)
        pk = _read(f"{B.BH}/klines/{s}.csv", ["close", "volume", "taker_buy_volume"], P.idx)
        if pk is not None:
            d["pv"][a] = pk["close"] * pk["volume"]; d["ptb"][a] = pk["close"] * pk["taker_buy_volume"]
            if sp is not None:
                d["s_qv"][a] = sp["s_qv"]; d["s_tbq"][a] = sp["s_tbq"]
    sqv, stb, pv, ptb = (pd.DataFrame(d[c], index=P.idx).reindex(columns=P.assets) for c in ("s_qv", "s_tbq", "pv", "ptb"))
    has = pv.notna()
    F["has_spot"] = (r(sqv, 42).sum() > 0).astype(float).where(has)
    s1, s7, v1, v7 = r(sqv, 6).sum(), r(sqv, 42).sum(), r(pv, 6).sum(), r(pv, 42).sum()
    F["spot_share_1d"] = (s1 / (s1 + v1)).where(has)
    F["spot_share_chg"] = (np.log((s1 + 1) / (s7 / 7 + 1)) - np.log((v1 + 1) / (v7 / 7 + 1))).where(s7 > 0)
    tbi_s1, tbi_s3 = 2 * r(stb, 6).sum() / s1 - 1, 2 * r(stb, 18).sum() / r(sqv, 18).sum() - 1
    tbi_p1 = 2 * r(ptb, 6).sum() / v1 - 1
    F["spot_tbi_1d"], F["spot_tbi_3d"] = tbi_s1, tbi_s3
    F["spot_minus_perp_tbi"] = tbi_s1 - tbi_p1
    el = P.elig
    for k in list(F):
        F[k] = F[k].replace([np.inf, -np.inf], np.nan)
        if k != "has_spot":
            F["xr_" + k] = F[k].where(el).rank(axis=1, pct=True) - 0.5
    # --- Fear & Greed (market-wide; value for day D used from D+1 00:00 UTC) ---
    g = pd.read_csv(f"{B.BH}/fng.csv"); g.index = pd.to_datetime(g["date"], utc=True) + pd.Timedelta(days=1)
    g = g["fng"].astype(float).groupby(level=0).last().reindex(g.index.union(P.idx)).ffill().reindex(P.idx)
    one = pd.DataFrame(1.0, index=P.idx, columns=P.assets)
    F["fng"] = one.mul(g, axis=0)
    F["fng_chg7"] = one.mul(g - g.shift(42), axis=0)
    return F, {}


def cmd_prep():
    rb = T._binance(feats); I.save(RN, {"X": rb["X"], "names": rb["names"]})
    t = I.load(I.RV2)["t"]; dev = (t >= I.DEV_FROM.value) & (t < I.DEV_TO.value)
    for j, n in enumerate(rb["names"]):
        if not n.startswith("xr_"):
            print("binance", n, "coverage dev", round(float(np.isfinite(rb["X"][dev, j]).mean()), 3), "recent", round(float(np.isfinite(rb["X"][~dev & (t >= I.DEV_TO.value), j]).mean()), 3), flush=True)
    rh = T._hl(feats); I.save(RHN, {"X": rh["X"], "names": rh["names"]})
    for j, n in enumerate(rh["names"]):
        if not n.startswith("xr_"):
            print("hl", n, "coverage", round(float(np.isfinite(rh["X"][:, j]).mean()), 3), flush=True)


def cols_for(names, fams):
    pre = {"prem": ("prem_", "xr_prem_"), "spot": ("spot_", "xr_spot_", "has_spot"), "fng": ("fng",)}
    return [i for i, n in enumerate(names) if any(n.startswith(p) for f in fams for p in pre[f])]


def assemble(where, fams):
    r = I.load(I.RV2 if where == "binance" else I.RH2)
    X = [r["X"][:, :64]]
    if fams:
        nd = I.load(RN if where == "binance" else RHN); X.append(nd["X"][:, cols_for(list(nd["names"].astype(str)), fams)])
    r["X"] = np.hstack(X).astype(np.float32)
    return r


def cmd_fit(name):
    r = assemble("binance", FAMILIES[name]); y = r["y18"].astype(float)
    m = (r["t"] >= I.DEV_FROM.value) & (r["t"] < I.DEV_TO.value)
    test = {k: r[k][m] for k in ("X", "t", "sym")}
    t0 = time.time()
    pred = T.walk(r, y, test, "reg", L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, 60))
    np.savez(f"{HERE}/out/nd_{name}.npz", t=test["t"], sym=test["sym"], pred=pred)
    print(name, "done", r["X"].shape[1], "features", round(time.time() - t0), "s", flush=True)


def cmd_evaldev():
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5))); del W; gc.collect()
    Fd = B.binance_funding(P)
    a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
    sigs = {}
    for name, path in [("E0_current", "imp_E0_baseline")] + [(n, f"nd_{n}") for n in FAMILIES]:
        if os.path.exists(f"{HERE}/out/{path}.npz"):
            z = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False); sigs[name] = L.to_wide(P, z["t"], z["sym"], z["pred"])
    out = T.compare(P, Fd, a0, a1, sigs, I.segments)
    e0 = out["E0_current"]
    out["decisions"] = {n: bool(out[n]["dIC_t"] >= 2.0 and out[n]["top5_net"] >= e0["top5_net"]) for n in FAMILIES if n in out}
    json.dump(out, open(f"{HERE}/out/results_newdata_dev.json", "w"), indent=1); print("DECISIONS", out["decisions"], flush=True)


def spec():
    if os.environ.get("ND_FORCE"):                       # extra test outside the protocol (spec in out/newdata_extra_spec.json)
        return os.environ["ND_FORCE"]
    d = json.load(open(f"{HERE}/out/results_newdata_dev.json")); ok = [n for n, v in d["decisions"].items() if v]
    return max(ok, key=lambda n: d[n]["top5_net"]) if ok else None


def cmd_confirm(where):
    n = spec()
    if not n:
        print("nothing adopted", flush=True); return
    rb = assemble("binance", FAMILIES[n]); yb = rb["y18"].astype(float)
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: rb[k][rb["t"] >= a] for k in ("X", "t", "sym")}; train, y, days = rb, yb, 60
    else:
        rh = assemble("hl", FAMILIES[n]); a, z = L.hl_t0()
        test = {k: rh[k][rh["t"] >= a] for k in ("X", "t", "sym")}
        train = {"X": np.concatenate([rb["X"], rh["X"]]), "t": np.concatenate([rb["t"], rh["t"]])}
        y = np.concatenate([yb, rh["y18"].astype(float)]); days = 30
    pred = T.walk(train, y, test, "reg", L.blocks_from(a, z, days))
    np.savez(f"{HERE}/out/ndc_{where}.npz", t=test["t"], sym=test["sym"], pred=pred); print("confirm", where, n, "done", flush=True)


def cmd_evalconfirm():
    res = {"adopted": spec()}
    W = B.load_binance(); zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    zn = np.load(f"{HERE}/out/ndc_binance.npz", allow_pickle=False)
    res["binance_2024_2026"] = T.compare(P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx),
                                         {"current": L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), "new": L.to_wide(P, zn["t"], zn["sym"], zn["pred"])})
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False); zn = np.load(f"{HERE}/out/ndc_hl.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = T.compare(P, Fd, t0, len(P.idx), {"current": L.to_wide(P, z["t"], z["sym"], z["pred"]), "new": L.to_wide(P, zn["t"], zn["sym"], zn["pred"])})
    r1, r2 = res["binance_2024_2026"], res["hyperliquid_2025_2026"]
    if os.environ.get("ND_FORCE"):
        res["neutral_passes"] = bool(all(r["new"]["neutral_net"] > r["current"]["neutral_net"] and r["new"]["neutral_d_t"] > 0 for r in (r1, r2)))
        res["top5_passes"] = bool(all(r["new"]["top5_net"] >= r["current"]["top5_net"] for r in (r1, r2)))
        out = f"{HERE}/out/results_newdata_extra.json"
    else:
        res["confirmed"] = bool(all(r["new"]["top5_net"] >= r["current"]["top5_net"] and r["new"]["dIC_t"] > 0 for r in (r1, r2)))
        out = f"{HERE}/out/results_newdata_confirm.json"
    json.dump(res, open(out, "w"), indent=1); print("RESULT", {k: v for k, v in res.items() if k.endswith(("passes", "confirmed"))}, flush=True)


def cmd_protocol():
    json.dump({
        "frozen_at": "2026-11-27, before any fit or feature inspection",
        "development": "Binance 2021-06-01..2024-08-01, same rows, target (y18), LightGBM settings and walk-forward as E0 (3 seeds, refit every 60 days)",
        "variants": {
            "N1_premium": "+ perp premium index vs spot index (Binance premiumIndexKlines 4h): last, 1d/3d means, 1d-3d change, 1d intrabar range, 7d z-score, plus cross-sectional ranks",
            "N2_spot": "+ Binance spot market: has_spot, spot share of spot+perp volume (1d), spot share change vs 7d, spot taker imbalance 1d/3d, spot minus perp taker imbalance, plus ranks",
            "N3_fng": "+ Crypto Fear & Greed (alternative.me), level lagged one day and 7-day change (market-wide; usable only through interactions)",
            "N4_all": "all three families"},
        "decision_rule": "rule_F: adopted if paired IC gain t >= 2 AND top-5 net %/yr >= E0; if several pass, the one with the highest top-5 net goes to confirmation",
        "confirmation": "only if one passes: Binance 2024-08..2026-11 (60-day refits) and HL 2025-03..2026-11 (pooled, 30-day refits); confirmed if top-5 net >= current and IC gain > 0 on both",
        "hl_mapping": "HL coins use the mapped Binance symbol's premium/spot data (data/bnc/map.json); unmapped coins get NaN",
    }, open(f"{HERE}/out/newdata_protocol.json", "w"), indent=1)
    print("protocol frozen")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"protocol": cmd_protocol, "prep": cmd_prep, "fit": cmd_fit, "evaldev": cmd_evaldev, "confirm": cmd_confirm, "evalconfirm": cmd_evalconfirm}[cmd](*a)
