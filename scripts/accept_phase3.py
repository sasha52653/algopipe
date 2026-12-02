"""Phase 3 acceptance: strategies written only as JSON files reproduce the research.
Needs the research workspace (RESEARCH_DIR, default /home/claude/hl), the frozen paper model (PAPER_DIR, default
/home/claude/hlpaper) and the store with snapshot 'research-2026-11-30'.
  python3 scripts/accept_phase3.py -> research/phase3_acceptance.json; exit 0 if all checks hold.

  1. portable64 features: maximum absolute difference 0 against the research features (Binance dev window, HL)
  2. model reference: the frozen model C bundle applied through the module = the same boosters on research features
  3. listing short (strat4 test 4, selected d1_30_btc_stop40) on its three windows
  4. carry, short HL perp / long Binance spot, BTC, ETH, BTC+ETH (hlcarry)
  5. residual reversal as a formula (strat4 test 3, two development settings)
Research conventions are used where they differ from module defaults (float32 Binance panels, funding at the stamped
time), as in phase 2."""
import gc, json, os, sys, glob
import numpy as np, pandas as pd

R = os.environ.get("RESEARCH_DIR", "/home/claude/hl"); PAPER = os.environ.get("PAPER_DIR", "/home/claude/hlpaper")
sys.path.insert(0, R); os.chdir(R)
import study as S, neutral as N, bpanel as B, blong as L, improve as I, strat4 as T4, feats2 as FX       # research code (read-only)
from bt.data.store import Store
from bt.data import panel as P
from bt.features import Context
from bt.features.library import portable64, matrix
from bt.strategy.build import universe_mask
from bt import api, models

store = Store(os.environ.get("BT_STORE", "/home/claude/btstore")); SNAP = "research-2026-11-30"
PART = sys.argv[1] if len(sys.argv) > 1 else None          # binance | hyperliquid: one venue per process (memory)
if PART is None:                                           # run both parts in fresh processes, then combine
    import subprocess
    here = os.path.abspath(__file__)
    dst = os.path.join(os.path.dirname(here), "..", "research")
    for part in ("binance", "hyperliquid"):                # a part file left by an earlier run never stands in for a crashed part
        if os.path.exists(os.path.join(dst, f"phase3_{part}.json")):
            os.remove(os.path.join(dst, f"phase3_{part}.json"))
        subprocess.run([sys.executable, here, part], check=False)
    missing = [p for p in ("binance", "hyperliquid") if not os.path.exists(os.path.join(dst, f"phase3_{p}.json"))]
    if missing:
        print(json.dumps({"passed": False, "summary": f"part(s) {', '.join(missing)} crashed"})); sys.exit(1)
    parts = [json.load(open(os.path.join(dst, f"phase3_{p}.json"))) for p in ("binance", "hyperliquid")]
    allc = {**parts[0]["checks"], **parts[1]["checks"]}
    res = {"binance": parts[0]["out"], "hyperliquid": parts[1]["out"], "checks": allc, "passed": all(allc.values()), "summary": f"{sum(allc.values())}/{len(allc)}"}
    json.dump(res, open(os.path.join(dst, "phase3_acceptance.json"), "w"), indent=1, default=str)
    for p in ("binance", "hyperliquid"):
        os.remove(os.path.join(dst, f"phase3_{p}.json"))
    print(json.dumps({"checks": allc, "passed": res["passed"], "summary": res["summary"]}, indent=1)); sys.exit(0 if res["passed"] else 1)
EXEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "specs", "exec", "research.json")))
iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%d %H:%M")
T34 = json.load(open("out/results_strat4_t34.json")); CARRY = json.load(open("out/carry/results_hl.json"))
out, checks = {}, {}


def cmp(a, b):
    fa, fb = np.isfinite(a), np.isfinite(b)
    d = float(np.nanmax(np.abs(np.where(fa & fb, a - b, 0.0)))) if (fa & fb).any() else 0.0
    return d, int((fa != fb).sum())


def per_bar(res, ref_nf):
    mb = res["ledger"].bars; nf = mb[mb["phase"] == "measure"]["net"].to_numpy()
    return {"bars": [len(nf), len(ref_nf)], "max_abs_diff_per_bar_net": float(np.max(np.abs(nf - ref_nf))) if len(nf) == len(ref_nf) else None}


def uni_hl():
    return {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 7, "exclude": ["hl:perp:BTC"]}


def uni_bn():
    return {"venue": "binance", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 30, "min_active_share": 0.95, "active_days": 30,
            "top_n_by_adv": 100, "exclude": ["binance:perp:BTCUSDT"]}


def listing_strategy(venue, dv_min):
    return {"schema": "strategy/1", "name": f"listing short {venue}", "bar": "4h",
            "universe": {"venue": venue, "kind": "perp", "min_age_days": 1, "max_age_days": 30, "min_dollar_volume_24h": dv_min},
            "signal": {"type": "none"},
            "portfolio": {"type": "basket", "side": "short", "gross": 0.5, "weight": "equal", "hold_bars": 1,
                          "exclude_after_rise": {"pct": 0.40, "bars": 18}, "hedge": {"instrument": "factor", "ratio": 1.0}}}


def reversal_strategy(uni, k, H, book):
    pf = {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "weight": "equal", "hold_bars": H, "min_names": 15} if book == "top5" else \
         {"type": "bucket_neutral", "share_per_side": 0.2, "weight": "inverse_vol", "neutral_to": ["dollar", "btc", "alt"], "gross": 1.0, "hold_bars": H}
    return {"schema": "strategy/1", "name": f"reversal k{k} H{H} {book}", "bar": "4h", "universe": uni,
            "signal": {"type": "expression", "expr": f"-sum(resid_lret2, {k}) / (sigma * sqrt({k}))",
                       "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]}, "portfolio": pf}


def save_part():
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", f"phase3_{PART}.json")
    json.dump({"out": out, "checks": {k: bool(v) for k, v in checks.items()}}, open(dst, "w"), indent=1, default=str)


# ------------------------------------------------------------------------------------------------ Binance windows
if PART == "hyperliquid":
    wins = []
else:
    W = B.load_binance()
    first = W["close"].notna().idxmax(); t00 = W["close"].index[0]
    first_ts = {a: (None if first[a] == t00 else first[a]) for a in W["close"].columns}
    wins = [("binance_2021_2024", I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5), I.DEV_FROM, I.DEV_TO)]
    z = np.load("out/predL_bcont.npz", allow_pickle=False); end = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    wins.append(("binance_2024_2026", L.F1_TO - pd.Timedelta(days=45), end, L.F1_TO, None))
for name, p0, p1, d0, d1 in wins:
    RP = N.extend(B.BPanel(W, p0, p1)); Fd = B.binance_funding(RP)
    a0 = int(RP.idx.get_indexer([d0])[0]); a1 = int(RP.idx.get_indexer([d1])[0]) if d1 is not None else len(RP.idx)
    ds = {"schema": "data/1", "snapshot": SNAP, "venue": "binance", "bar": "4h", "tables": ["bars", "funding"], "from": iso(RP.idx[0]), "to": iso(RP.idx[-1]),
          "factor": "binance:perp:BTCUSDT", "precision": "float32", "funding_time_round": "none"}
    pn = P.build(store, ds); col = {n: i for i, n in enumerate(pn.instruments)}; ix = [col["binance:perp:" + a] for a in RP.assets]
    r = {}
    if name == "binance_2021_2024":
        RF = B.portable_features(RP, RP.flow["volume"], RP.flow["taker_buy_volume"], RP.flow["count"])
        cx = Context(pn, universe_mask({"universe": uni_bn()}, pn), "binance:perp:BTCUSDT")
        M = matrix(cx, portable64())
        diffs = {n: cmp(M[n][:, ix], RF[n].values) for n in M}
        r["features"] = {"n": len(M), "max_abs_diff": max(d for d, _ in diffs.values()), "nan_pattern_mismatches": sum(m for _, m in diffs.values())}
        checks["features_binance"] = r["features"]["max_abs_diff"] == 0 and r["features"]["nan_pattern_mismatches"] == 0
        del RF, M, cx; gc.collect()
        for key in ("k3_H6_top5", "k1_H3_neutral"):
            k, H, bk = int(key.split("_")[0][1:]), int(key.split("_")[1][1:]), key.split("_")[2]
            Wt = N.book_top5(RP, T4.reversal_signal(RP, k)) if bk == "top5" else N.book_bucketed(RP, T4.reversal_signal(RP, k))
            ro, rnf, _ = T4.run(RP, Wt, H, a0, a1, Fd)
            res = api.run(reversal_strategy(uni_bn(), k, H, bk), ds, EXEC, store, iso(RP.idx[a0 + H]), iso(RP.idx[a1]), runs=None, panel=pn)
            pb = per_bar(res, rnf); m = res["metrics"]
            r[f"reversal_{key}"] = dict(pb, module_net=round(m["net"], 1), research_net=ro["net"], stored=T34["test3"]["dev_grid"][key]["net"])
            checks[f"reversal_{key}"] = pb["max_abs_diff_per_bar_net"] is not None and pb["max_abs_diff_per_bar_net"] < 1e-12 and round(m["net"], 1) == ro["net"] == T34["test3"]["dev_grid"][key]["net"]
    Wt, _, _ = T4.listing_book(RP, first_ts, 1, 30, "btc", 0.40, 5e6)
    ro, rnf, _ = T4.run(RP, Wt, 1, a0, a1, Fd)
    res = api.run(listing_strategy("binance", 5e6), ds, EXEC, store, iso(RP.idx[a0 + 1]), iso(RP.idx[a1]) if a1 < len(RP.idx) else None, runs=None, panel=pn)
    stored = T34["test4"]["dev_grid"]["d1_30_btc_stop40"] if name == "binance_2021_2024" else T34["test4"][name]
    pb = per_bar(res, rnf); m = res["metrics"]
    r["listing"] = dict(pb, module={"net": round(m["net"], 1), "sharpe": round(m["sharpe"], 2), "maxdd": round(m["maxdd"], 1)},
                        research={"net": ro["net"], "sharpe": ro["sharpe"], "maxdd": ro["maxdd"]}, stored_net=stored["net"])
    checks[f"listing_{name}"] = pb["max_abs_diff_per_bar_net"] is not None and pb["max_abs_diff_per_bar_net"] < 1e-12 and round(m["net"], 1) == stored["net"]
    out[name] = r; print(name, json.dumps(r), flush=True)
    del RP, pn; gc.collect()
if PART == "binance":
    save_part(); sys.exit(0)

# ------------------------------------------------------------------------------------------------ Hyperliquid
RP = N.extend(S.Panel("native", "4h")); Fd, _ = N.load_funding(RP)
kl, _ = FX._load("klines", RP); v, tb, cnt = (FX.wide(kl, c, RP) for c in B.FLOW_SRC)
RF = B.portable_features(RP, v, tb, cnt)
flow_last = max(d.index[d["volume"].notna()].max() for d in kl.values())       # the research Binance flow files end here
ds = {"schema": "data/1", "snapshot": SNAP, "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"], "from": iso(RP.idx[0]), "to": iso(RP.idx[-1]),
      "factor": "hl:perp:BTC", "flow_from": "bn", "funding_time_round": "none",
      "extra": [{"venue": "binance", "kind": "perp", "tables": ["bars", "funding"], "join": "asset", "as": "bn"},
                {"venue": "binance", "kind": "spot", "tables": ["spot"], "join": "asset", "as": "spot", "trade": True}]}
pn = P.build(store, ds); mv = pn.main_view(); col = {n: i for i, n in enumerate(mv.instruments)}; ix = [col["hl:perp:" + a] for a in RP.assets]
cx = Context(mv, universe_mask({"universe": uni_hl()}, mv), "hl:perp:BTC")
M = matrix(cx, portable64())
keep = RP.idx <= flow_last
diffs = {n: cmp(M[n][:, ix][keep], RF[n].values[keep]) for n in M}
h = {"features": {"n": len(M), "compared_through": str(flow_last), "max_abs_diff": max(d for d, _ in diffs.values()),
                  "nan_pattern_mismatches": sum(m for _, m in diffs.values()),
                  "note": "the research Binance flow files end at compared_through; the store has three more bars"}}
checks["features_hyperliquid"] = h["features"]["max_abs_diff"] == 0 and h["features"]["nan_pattern_mismatches"] == 0
# model reference: frozen model C, three boosters
import lightgbm as lgb
mid = models.put(store, [f"{PAPER}/model/modelC_seed{s}.txt" for s in (0, 1, 2)], {"set": "portable64"}, "model C frozen for the paper test (fit_final.py)")
mine = models.predict(store, mid, cx)[:, ix]
names = json.load(open(f"{PAPER}/model/modelC_meta.json"))["features"]
boosters = [lgb.Booster(model_file=f"{PAPER}/model/modelC_seed{s}.txt") for s in (0, 1, 2)]
el = RP.elig.values; ti, ai = np.nonzero(el & keep[:, None])
X = np.column_stack([RF[n].values[ti, ai] for n in names]).astype(np.float64); X[~np.isfinite(X)] = np.nan
ref = np.mean([b.predict(X, num_threads=1) for b in boosters], axis=0)
h["model"] = {"model_id": mid, "rows": len(ref), "max_abs_diff": float(np.max(np.abs(mine[ti, ai] - ref))), "column_order_equal": [c[0] for c in portable64()] == names}
checks["model_predictions"] = h["model"]["max_abs_diff"] == 0 and h["model"]["column_order_equal"]
h["model_strategy_runs"] = api.run({"schema": "strategy/1", "name": "HL top-5, frozen model C", "bar": "4h", "universe": uni_hl(),
                                    "signal": {"type": "model", "model_id": mid, "post": [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}]},
                                    "portfolio": {"type": "top_bottom", "n_long": 5, "n_short": 5, "gross": 1.0, "hold_bars": 18}},
                                   ds, EXEC, store, iso(RP.idx[-200]), None, runs=None, panel=pn)["metrics"]["bars"] > 0
del M, RF; gc.collect()
# listing short
f = RP.close.notna().idxmax(); hl_first = {a: (None if f[a] == RP.idx[0] else f[a]) for a in RP.assets}
t0 = np.nonzero(RP.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * RP.bpd
Wt, _, _ = T4.listing_book(RP, hl_first, 1, 30, "btc", 0.40, 1e6); ro, rnf, _ = T4.run(RP, Wt, 1, t0, len(RP.idx), Fd)
res = api.run(listing_strategy("hyperliquid", 1e6), ds, EXEC, store, iso(RP.idx[t0 + 1]), None, runs=None, panel=pn)
pb = per_bar(res, rnf); m = res["metrics"]
h["listing"] = dict(pb, module={"net": round(m["net"], 1), "sharpe": round(m["sharpe"], 2), "maxdd": round(m["maxdd"], 1)},
                    research={"net": ro["net"], "sharpe": ro["sharpe"], "maxdd": ro["maxdd"]}, stored_net=T34["test4"]["hyperliquid_2025_2026"]["net"])
checks["listing_hyperliquid_2025_2026"] = pb["max_abs_diff_per_bar_net"] is not None and pb["max_abs_diff_per_bar_net"] < 1e-12 and round(m["net"], 1) == ro["net"]
# carry
CEXEC = {"schema": "execution/1", "name": "carry research", "fill": {"type": "taker_flat", "slippage_bps": 0.0},
         "fees": {"hl:perp": {"taker_bps": 4.5}, "binance:spot": {"taker_bps": 10.0}, "default": {"taker_bps": 4.5}}, "funding": {"enabled": True}}
when = ("and(sum(dollar_volume, 42, 30) / 7 > 5e6, sum(field('spot.quote_volume'), 42, 30) / 7 > 5e6, "
        "notna(field('funding')), notna(field('bn.funding')), notna(field('spot.close')))")
h["carry"] = {}
for nm, coins in (("BTC", ["BTC"]), ("ETH", ["ETH"]), ("BTC_ETH", ["BTC", "ETH"])):
    s = {"schema": "strategy/1", "name": f"carry {nm}: short HL perp, long Binance spot", "bar": "4h",
         "universe": {"venue": "hyperliquid", "kind": "perp", "include": [f"hl:perp:{c}" for c in coins]}, "signal": {"type": "none"},
         "portfolio": {"type": "pair", "join": "spot", "main_side": -1.0, "partner_side": 1.0, "size": 1.0, "hold_bars": 1, "when": when}}
    res = api.run(s, ds, CEXEC, store, iso(RP.idx[2]), None, runs=None, panel=pn); m = res["metrics"]; ref = CARRY[f"hl_static_{nm}"]
    mine_ = {"net_pct_yr": round(m["net"], 1), "fund_pct_yr": round(m["funding"], 1), "basis_pct_yr": round(m["gross"], 1), "cost_pct_yr": round(-m["cost"], 1),
             "maxdd_pct": round(m["maxdd"], 1), "sharpe_daily": round(m["sharpe_daily"], 2)}
    h["carry"][nm] = {"module": mine_, "research": {k: ref[k] for k in ("net_pct_yr", "fund_pct_yr", "basis_pct_yr", "cost_pct_yr", "maxdd_pct", "sharpe")}}
    checks[f"carry_{nm}"] = all(abs(mine_[k] - ref[k]) <= 0.1 + 1e-9 for k in ("net_pct_yr", "fund_pct_yr", "basis_pct_yr", "cost_pct_yr", "maxdd_pct"))
out["hyperliquid"] = h; print("hyperliquid", json.dumps(h, default=str), flush=True)
save_part(); sys.exit(0)
out["checks"] = checks; out["passed"] = bool(all(checks.values())); out["summary"] = f"{sum(checks.values())}/{len(checks)}"
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "phase3_acceptance.json")
json.dump(out, open(dst, "w"), indent=1, default=str)
print(json.dumps({"checks": checks, "passed": out["passed"], "summary": out["summary"]}, indent=1)); sys.exit(0 if out["passed"] else 1)
