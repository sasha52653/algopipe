"""One-shot confirmation of the combined model, built mechanically from the development decisions.

  python3 confirm.py spec      # print the combined spec implied by out/results_improve_dev.json
  python3 confirm.py fit WHERE # WHERE = binance | hl  -> out/conf_{WHERE}_{part}.npz
  python3 confirm.py eval      # compare with the current model on both confirmation windows

  Extra, labelled test of one named variant outside the decision rules (spec fixed in EXTRA, written before fitting):
  python3 confirm.py fit WHERE --extra e2c   -> out/extra_e2c_{WHERE}_{part}.npz
  python3 confirm.py eval --extra e2c        -> out/results_extra_e2c.json
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, bpanel2 as B2, blong as L, improve as I

HERE = os.path.dirname(os.path.abspath(__file__))
HOUR = I.HOUR
EXTRA = {"e2c": dict(fund=True, pos=False, target="ynet18", kind="reg", top200=False, blend=False, veto=False, decisions={})}
EXTRA_NAME = None          # set from the command line
PREFIX, RESULTS = "conf", "results_confirm.json"


def spec():
    if EXTRA_NAME:
        return dict(EXTRA[EXTRA_NAME])
    dec = json.load(open(f"{HERE}/out/results_improve_dev.json"))["decisions"]
    dev = json.load(open(f"{HERE}/out/results_improve_dev.json"))
    fund_choice = None
    if dec.get("E2a_funding") and dec.get("E2c_net_target"):
        fund_choice = "E2c_net_target" if dev["E2c_net_target"]["top5_net"] > dev["E2a_funding"]["top5_net"] else "E2a_funding"
    elif dec.get("E2a_funding"):
        fund_choice = "E2a_funding"
    elif dec.get("E2c_net_target"):
        fund_choice = "E2c_net_target"
    kind = "reg"
    if dec.get("E4a_bigger") and dec.get("E4b_ranking"):
        kind = "big" if dev["E4a_bigger"]["ic"] >= dev["E4b_ranking"]["ic"] else "rank"
    elif dec.get("E4a_bigger"):
        kind = "big"
    elif dec.get("E4b_ranking"):
        kind = "rank"
    return dict(fund=fund_choice is not None, pos=bool(dec.get("E2b_positioning")),
                target="ynet18" if fund_choice == "E2c_net_target" else "y18", kind=kind,
                top200=bool(dec.get("E5_top200")), blend=bool(dec.get("E3_blend")), veto=bool(dec.get("E1_squeeze")),
                decisions=dec)


def columns(names, sp):
    names = list(names); cols = list(range(64))
    if sp["fund"]:
        cols += [i for i, n in enumerate(names) if "fund_" in n]
    if sp["pos"]:
        cols += [i for i, n in enumerate(names) if n.startswith(("oi_", "ls_", "top_vs", "taker_ratio", "xr_oi_", "xr_ls_", "xr_top_vs", "xr_taker_ratio"))]
    return cols


def is_baseline(sp):
    return not (sp["fund"] or sp["pos"] or sp["top200"] or sp["blend"] or sp["veto"]) and sp["target"] == "y18" and sp["kind"] == "reg"


def rows(where, sp):
    """Binance or HL rows with every column the spec may need (base, funding, age, positioning) and all targets."""
    if sp["top200"] and (sp["fund"] or sp["pos"] or sp["veto"] or sp["blend"] or sp["target"] != "y18"):
        raise SystemExit("top-200 combined with extended features/targets needs extended top-200 rows: not built")
    if where == "binance" and sp["top200"]:
        return I.load(I.R200)
    r = I.load(I.RV2 if where == "binance" else I.RH2)
    if sp["top200"]:                    # HL side of a top-200 model: base columns only, to line up with the top-200 Binance rows
        r["X"] = r["X"][:, :64]; r["names"] = r["names"][:64]
    if sp["pos"]:
        p = I.load(I.RPOS if where == "binance" else I.RHPOS)
        r["X"] = np.hstack([r["X"], p["X"]]); r["names"] = np.concatenate([r["names"], p["names"]])
    return r


def cmd_fit(where):
    sp = spec()
    if is_baseline(sp):
        print("nothing adopted: the combined model is the current model, no fit needed", flush=True); return
    rb = rows("binance", sp)
    cols = columns(rb["names"], sp)
    parts = [("main", sp["target"], sp["kind"], 19)]
    if sp["blend"]:
        parts += [("h24", "y6", sp["kind"], 7), ("h7d", "y42", sp["kind"], 43)]
    if sp["veto"]:
        parts += [("squeeze", "sq18", "clf", 19)]
    if where == "binance":
        a, z = L.F1_TO.value, int(rb["t"].max()) + 4 * HOUR
        test = {k: v[rb["t"] >= a] for k, v in rb.items() if k != "names"}
        train = rb; blocks = L.blocks_from(a, z, 60)
    else:
        rh = rows("hl", sp)
        assert list(rh["names"]) == list(rb["names"]), "venue feature lists differ"
        a, z = L.hl_t0()
        test = {k: v[rh["t"] >= a] for k, v in rh.items() if k != "names"}
        keys = ["X", "t"] + [p[1] for p in parts]
        train = {k: np.concatenate([rb[k], rh[k]]) for k in keys}
        blocks = L.blocks_from(a, z, 30)
    for name, ykey, kind, purge in parts:
        c = cols if name != "squeeze" else I.colsets(rb["names"])["base+fund+age"]
        t0 = time.time()
        pred = I.walk_forward(train, test, c, ykey, kind, purge, blocks)
        np.savez(f"{HERE}/out/{PREFIX}_{where}_{name}.npz", t=test["t"], sym=test["sym"], pred=pred)
        print(where, name, "done", int(np.isfinite(pred).sum()), round(time.time() - t0), "s", flush=True)


def evaluate(P, Fd, t0, T, combined, current, veto=None, b=6):
    _, resx2 = N.targets2(P, 18)
    bars = list(range(t0, T - 18, 18)); h = len(bars) // 2
    from scipy.stats import rankdata

    def icb(Sg):
        o = []
        for t in bars:
            ok = np.isfinite(Sg[t]) & np.isfinite(resx2[t])
            o.append(np.corrcoef(rankdata(Sg[t, ok]), rankdata(resx2[t, ok]))[0, 1] if ok.sum() >= 15 else np.nan)
        return np.array(o)
    out = {}; ref = {}
    for lab, Sg, vt in (("current", current, None), ("combined", combined, veto)):
        x = icb(Sg); r = {"ic": np.nanmean(x), "ic_t": np.nanmean(x) / np.nanstd(x) * np.sqrt(np.isfinite(x).sum()),
                          "ic_h1": np.nanmean(x[:h]), "ic_h2": np.nanmean(x[h:])}
        if lab == "combined":
            d = x - ref["ic"]; r["dIC"] = np.nanmean(d); r["dIC_t"] = np.nanmean(d) / np.nanstd(d) * np.sqrt(np.isfinite(d).sum())
        else:
            ref["ic"] = x
        bk = ({"top5": N.book_top5(P, Sg), "neutral": N.book_bucketed(P, Sg)} if vt is None else
              dict(zip(("top5", "neutral"), I.veto_books(P, Sg, vt))))
        for bn, Wt in bk.items():
            st, nf = L.book_stats(P, Wt, t0, T, Fd)
            r[f"{bn}_net"], r[f"{bn}_sharpe"], r[f"{bn}_maxdd"], r[f"{bn}_fund"] = st["net"], st["sharpe"], st["maxdd"], st["fund"]
            idx = P.idx[t0 + 18:T]
            r[f"{bn}_by_half"] = {k: round(float(v * 100), 1) for k, v in pd.Series(nf, index=[f"{d.year}H{1 if d.month <= 6 else 2}" for d in idx]).groupby(level=0).sum().items()}
            if lab == "current":
                ref[bn] = nf
            else:
                dd = N.day(nf, b) - N.day(ref[bn], b); r[f"{bn}_d_net"] = dd.mean() * 365 * 100; r[f"{bn}_d_t"] = dd.mean() / dd.std() * np.sqrt(len(dd))
        out[lab] = {k: (round(float(v), 4) if not isinstance(v, dict) else v) for k, v in r.items()}
    return out


def combined_signal(P, where, sp):
    z = np.load(f"{HERE}/out/{PREFIX}_{where}_main.npz", allow_pickle=False)
    main = L.to_wide(P, z["t"], z["sym"], z["pred"])
    if sp["blend"]:
        mats = [main]
        for p in ("h24", "h7d"):
            z = np.load(f"{HERE}/out/{PREFIX}_{where}_{p}.npz", allow_pickle=False); mats.append(L.to_wide(P, z["t"], z["sym"], z["pred"]))
        main = I.rank_mix(P, mats)
    veto = None
    if sp["veto"]:
        z = np.load(f"{HERE}/out/{PREFIX}_{where}_squeeze.npz", allow_pickle=False); veto = L.to_wide(P, z["t"], z["sym"], z["pred"])
    return N.bucket_demean(P, main), veto


def cmd_eval():
    sp = spec(); res = {"spec": {k: v for k, v in sp.items() if k != "decisions"}}
    if EXTRA_NAME:
        res["extra_test"] = json.load(open(f"{HERE}/out/extra_{EXTRA_NAME}_spec.json"))
    if is_baseline(sp):
        res["note"] = "no change passed its development rule; the current model stands and no confirmation fit was run"
        json.dump(res, open(f"{HERE}/out/{RESULTS}", "w"), indent=1); print(res["note"], flush=True); return
    # Binance, Aug 2024 to now
    W = B.load_binance()
    zc = np.load(f"{HERE}/out/predL_bcont.npz", allow_pickle=False)
    end = pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    Fd = B.binance_funding(P)
    cur = N.bucket_demean(P, L.to_wide(P, zc["t"], zc["sym"], zc["pred"]))
    comb, veto = combined_signal(P, "binance", sp)
    a0 = int(P.idx.get_indexer([L.F1_TO])[0])
    res["binance_2024_2026"] = evaluate(P, Fd, a0, len(P.idx), comb, cur, veto)
    print("BINANCE", json.dumps(res["binance_2024_2026"]), flush=True)
    del P; gc.collect()
    # Hyperliquid, Mar 2025 to now
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    cur = N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))
    comb, veto = combined_signal(P, "hl", sp)
    res["hyperliquid_2025_2026"] = evaluate(P, Fd, t0, T, comb, cur, veto)
    print("HL", json.dumps(res["hyperliquid_2025_2026"]), flush=True)
    json.dump(res, open(f"{HERE}/out/{RESULTS}", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if "--extra" in sys.argv:
        EXTRA_NAME = sys.argv[sys.argv.index("--extra") + 1]
        PREFIX, RESULTS = f"extra_{EXTRA_NAME}", f"results_extra_{EXTRA_NAME}.json"
        assert os.path.exists(f"{HERE}/out/extra_{EXTRA_NAME}_spec.json"), "write the extra test's spec and criterion before fitting"
    if c == "spec":
        print(json.dumps(spec(), indent=1))
    elif c == "fit":
        cmd_fit(sys.argv[2])
    else:
        cmd_eval()
