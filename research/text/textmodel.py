"""Text inputs for model C (embed_protocol.json): builds the ext:text and ext:textp (placebo) tables on a copy of the research
snapshot, runs the variants through round 5's harness, compares. Usage: textmodel.py table|run|compare OUT_DIR [NAMES]"""
import gc, json, os, subprocess, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import improve2 as I2, improve4 as I4, improve5 as I5
import costs as C_, features as F
from pilot.loop import Pilot
from bt import api, labels as LB
from bt.data.store import Store
from bt.util import canonical_json, sha256_bytes, sha256_file

CFG = "pilots/council_tf_11.json"; SID = "research-20261222-text"; H4 = 4 * 3600 * 10**9; ROOT = os.path.expanduser("~/algopipe-research/btstore")
PCS = [f"pc{j}" for j in range(8)]; CNT = ["n24", "n72", "age", "surp"]; ALL = PCS + CNT; ORDER = ("T1_text", "T3_placebo", "T2_counts", "T4_text_only")
COL = lambda table, fs: [[f"{table}_{f}", "expr", {"expr": f"ext(name='{table}', field='{f}')"}] for f in fs]


def table(out):
    d = pd.read_parquet(f"{out}/posts.parquet").explode("coins").rename(columns={"coins": "coin"}).reset_index(drop=True)
    av = d.published.astype("datetime64[ns]").astype("int64").to_numpy() + 300 * 10**9; b0 = -(-av // H4) * H4
    n = len(d); k = np.tile(np.arange(18), n); i = np.repeat(np.arange(n), 18); T = b0[i] + k * H4; age = (T - av[i]) / 3.6e12; keep = age < 72; i, T, age = i[keep], T[keep], age[keep]
    w = 0.5 ** (age / 24); x = pd.DataFrame({"coin": d.coin.to_numpy()[i], "time": T, "w": w, "n72": 1.0, "n24": (age < 24) * 1.0, "age": age})
    for p in PCS: x[p] = d[p].to_numpy(float)[i] * w
    g = x.groupby(["coin", "time"]); r = g[["w", "n72", "n24"] + PCS].sum(); r["age"] = g["age"].min(); r = r.reset_index()
    for p in PCS: r[p] /= r["w"]
    grid = np.arange(r.time.min(), r.time.max() + H4, H4); dense = r.pivot(index="time", columns="coin", values="n72").reindex(grid).fillna(0.0)
    base = dense.rolling(180, min_periods=1).mean(); ti = pd.Index(grid).get_indexer(r.time); ci = dense.columns.get_indexer(r.coin)
    r["surp"] = np.log1p(r.n72) - np.log1p(base.to_numpy()[ti, ci]); r["n24"] = np.log1p(r.n24); r["n72"] = np.log1p(r.n72)
    st = Store(f"{out}/stage"); lo, hi = pd.Timestamp("2021-12-01").value, pd.Timestamp("2026-12-01").value; snap = f"{ROOT}/snapshots/{SID}"
    if not os.path.exists(snap): subprocess.run(["cp", "-al", f"{ROOT}/snapshots/{F.SNAP}", snap], check=True)
    man = json.load(open(f"{ROOT}/snapshots/{F.SNAP}.json"))
    for name, shift in (("text", 0), ("textp", 1080 * H4)):
        q = r.assign(time=r.time + shift); q = q[(q.time >= lo) & (q.time <= hi)]
        l = pd.concat([pd.DataFrame({"time": q.time.to_numpy(np.int64), "instrument": q.coin.to_numpy(object), "field": f, "value": q[f].to_numpy(float), "avail_time": q.time.to_numpy(np.int64)}) for f in ALL], ignore_index=True)
        print(name, "coin-bars", len(q), "rows", len(l), st.write(f"ext_{name}", "ext", None, l), flush=True)
        meta = {"description": "masked news embeddings and post counts, 72h window" + (", 180 days late (placebo)" if shift else ""), "kind": "snapshot", "key": "asset", "venue": "any", "fields": ALL,
                "point_in_time": True, "license": "public posts", "draft": "research/text/textmodel.py", "max_age_hours": 4.0}
        p = f"{snap}/meta/ext_{name}.json"; json.dump(meta, open(p, "w"), indent=1); man["meta"][f"ext_{name}.json"] = sha256_file(p)
    for rel in st.files():
        dst = f"{snap}/{rel}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst): os.remove(dst)
        os.link(f"{out}/stage/{rel}", dst); man["files"][rel] = {"sha256": sha256_file(dst), "rows": pq.ParquetFile(dst).metadata.num_rows}
    man.update(id=SID, note=f"{F.SNAP} plus ext_text, ext_textp", n_files=len(man["files"]), n_rows=sum(f["rows"] for f in man["files"].values()),
               content_hash=sha256_bytes(canonical_json({"files": man["files"], "meta": man["meta"]}).encode()))
    json.dump(man, open(f"{ROOT}/snapshots/{SID}.json", "w"), sort_keys=True, indent=1); print("TABLE DONE", flush=True)


def pilot(name):
    c = I2.config(CFG, "hl"); c["name"] = c["campaign"] = f"modelc-text-{name}"; c["out"] = f"~/algopipe-runs/pilots/modelc-text-{name}"
    tb = {"T3_placebo": "ext:textp", "base": None}.get(name, "ext:text")
    if tb:
        for k in ("hl_dev", "bn_dev"): c["data"][k] = dict(c["data"][k], snapshot=SID, tables=["bars", "funding", tb])
    P = Pilot(c, None, log=lambda m: print(m, flush=True)); P.use("4h"); P.refit = dict(P.refit, seeds=list(range(16))); return P


def spec(P, name):
    s = I4.variant(json.load(open(I5.REF)), "k1_combined", I2.listing_times(P)); ms = s["signal"]["model_spec"]
    if name == "T4_text_only": ms["features"] = {"columns": COL("text", ALL)}
    elif name != "base": ms["features"] = dict(ms["features"], columns=COL("textp" if name == "T3_placebo" else "text", CNT if name == "T2_counts" else ALL))
    return P.ml_fill(s)


def ic_series(cx, sig, times):
    z = LB.resid2_fwd(cx, 18, vol_scaled=True, demean_within={"feature": "vol_bucket", "params": {"n": 5}}, clip=4, net_of_funding=True)
    m = (times >= pd.Timestamp(I2.SET["hl"]["w0"]).value) & (times < pd.Timestamp(I2.END).value); a, b = pd.DataFrame(np.where(cx.universe, sig, np.nan))[m], pd.DataFrame(z)[m]
    ok = a.notna() & b.notna(); r = a.where(ok).rank(axis=1).corrwith(b.where(ok).rank(axis=1), axis=1); return pd.Series(r.where(ok.sum(axis=1) >= 20).to_numpy(), index=times[m])


def run(out, names):
    edges = json.load(open(os.path.expanduser("~/algopipe-research/modelc/improve5/spread_tercile_edges.json")))
    for name in ("base",) + tuple(names):
        if os.path.exists(f"{out}/{name}.json"): continue
        P = pilot(name); s = spec(P, name); print(name, "columns", len(s["signal"]["model_spec"]["features"]["columns"]), flush=True)
        P.sess.panels.clear(); P.sess.ctx.clear(); gc.collect(); sig = np.asarray(P.ml_signal(s), float); pn, mv, cx = I5.context(P, s); times, inst = np.asarray(mv.times, np.int64), list(mv.instruments)
        T, _ = C_.depth_tables(P.store.root, times, inst); o = api.backtest(s, P.datas[P.dk], P.ex, P.store, I2.SET["hl"]["w0"], I2.END, panel=pn, signal=sig)
        series, extra, _ = I5.measured(o["ledger"], T, times, inst, edges)
        ics = ic_series(cx, sig, times); ics.to_frame("ic").to_parquet(f"{out}/{name}_ic.parquet")
        m = (times >= pd.Timestamp(I2.SET["hl"]["w0"]).value) & (times < pd.Timestamp(I2.END).value)
        if name not in ("base", "T3_placebo"):
            v = np.asarray(cx.get("ext.text.n72") if "ext.text.n72" in getattr(mv, "fields", {}) else mv["ext.text.n72"], float); extra["universe_share_with_news"] = round(float(np.isfinite(v[m][cx.universe[m]]).mean()), 3)
        try:
            import lightgbm as lgb
            from bt.validation import prediction_path
            pc = json.load(open(prediction_path(P.store, s, P.dk, P.refit, P.datas))); g = 0; nm = [c[0] for c in s["signal"]["model_spec"]["features"]["columns"]]
            for fit in [b["fit"] for b in pc["blocks"] if b.get("fit")]:
                dd = os.path.join(P.store.root, "models", "fits", fit); g = g + sum(lgb.Booster(model_file=os.path.join(dd, f)).feature_importance("gain") for f in sorted(os.listdir(dd)) if f.endswith(".txt"))
            extra["gain_share"] = {n: round(float(x / g.sum()), 4) for n, x in zip(nm, g) if n.startswith("text")}; extra["gain_share_text_total"] = round(sum(extra["gain_share"].values()), 4)
        except Exception as e: extra["gain_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        print(name, extra, flush=True); I5.save(out, name, o, series, extra, P, s, sig, cx, mv); del P, pn, mv, cx, o, sig; gc.collect()
    print("RUN DONE", flush=True)


def compare(out):
    g = {n: json.load(open(f"{out}/{n}.json")) for n in ("base",) + ORDER if os.path.exists(f"{out}/{n}.json")}; b = g["base"]; ib = pd.read_parquet(f"{out}/base_ic.parquet").ic
    r5 = json.load(open(os.path.expanduser("~/algopipe-research/modelc/improve5/base.json"))); res = {"base_matches_round5": bool(np.allclose(b["daily_100000"], r5["daily_100000"]))}
    sel = lambda r: {"daily_net": r["daily_100000"], "days": r["days_100000"]}; keys = ("net_pct_yr", "t", "sharpe", "vol_pct", "maxdd_pct", "by_year")
    for n, r in g.items():
        ic = pd.read_parquet(f"{out}/{n}_ic.parquet").ic; row = {k: r["measured_100000"][k] for k in keys} | {"ic": round(float(ic.mean()), 4), "ic_t": round(I4.nwt(ic, 18), 2)}
        row |= {k: r.get(k) for k in ("turnover_per_day", "universe_share_with_news", "gain_share_text_total", "gain_share", "gain_error") if r.get(k) is not None}
        if n != "base":
            d = ic - ib; row |= {"vs_base": I4.against(sel(r), sel(b)), "ic_diff": round(float(d.mean()), 5), "ic_diff_t": round(I4.nwt(d, 18), 2)}
        res[n] = row
    if "T1_text" in res and "T3_placebo" in res:
        t, v = res["T1_text"], res["T1_text"]["vs_base"]; c1 = t["sharpe"] > res["base"]["sharpe"]; c2 = v["maxdd_at_reference_vol"] <= v["reference_maxdd"]; c3 = v["nw_t_equal_vol"] >= 2; c4 = t["sharpe"] > res["T3_placebo"]["sharpe"]
        res["verdict"] = {"sharpe_higher": bool(c1), "dd_ok": bool(c2), "t_ok": bool(c3), "beats_placebo": bool(c4), "result": "PASS" if c1 and c2 and c3 and c4 else "PROMISING" if c1 and c2 and c4 and t["ic_diff_t"] >= 2 else "FAIL"}
    json.dump(res, open(f"{out}/compare.json", "w"), indent=1); print(json.dumps(res, indent=1), "\nCOMPARE DONE")


if __name__ == "__main__":
    out = os.path.expanduser(sys.argv[2])
    {"table": lambda: table(out), "compare": lambda: compare(out), "run": lambda: run(out, sys.argv[3].split(",") if len(sys.argv) > 3 else ORDER)}[sys.argv[1]]()
