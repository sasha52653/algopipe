"""combo_protocol.json, amendment 3: news x jump x volume on posts whose volume was never looked at. Usage: combo4.py EMBED_DIR"""
import io, os, sys, json, time, urllib.request, urllib.error, zipfile
from concurrent.futures import ThreadPoolExecutor
E = os.path.expanduser(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/combo_test.py").read(); exec(src.split('print("== PART 1')[0]); exec("rk = " + src.split("\nrk = ")[1].split("\ns = np.clip")[0]); exec(src[src.index("b_ = N.panel("):src.index("sh = lambda v")].rstrip("; ")); sh = lambda v: round(float(v.mean() / (v.std() + 1e-12) * 365 ** .5), 2)
import glob, pyarrow.parquet as pq
from bt.data.panel import asset_of
MIN = F.MIN; CV = os.path.expanduser("~/algopipe-research/events/klines_vol"); os.makedirs(CV, exist_ok=True); s = np.clip(S["news"], -2, 2); adv = np.exp(R.p_adv.to_numpy()); pm = -(-pub // MIN) * MIN; asset = R.asset.to_numpy()
b0 = pd.concat([pq.read_table(x, columns=["instrument"]).to_pandas().drop_duplicates() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); b0 = b0[~b0.instrument.str.contains("BUSD|USDC$|_")].drop_duplicates("instrument", keep="last"); sym = {asset_of(i, {}): i.split(":")[2] for i in b0.instrument}
def fetch(job):
    s_, day = job; f = f"{CV}/{s_}-{day}.parquet"
    if os.path.exists(f): return
    for k in range(5):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{s_}/1m/{s_}-1m-{day}.zip", timeout=30).read())); t_ = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 7, 10], dtype=str); t_ = t_[t_[0].str.isdigit()]; r_ = pd.DataFrame({"open_ms": t_[0].astype("int64"), "qv": t_[7].astype(float), "tb": t_[10].astype(float)}); break
        except urllib.error.HTTPError as x:
            if x.code == 404: r_ = pd.DataFrame({"open_ms": np.array([], np.int64), "qv": np.array([], float), "tb": np.array([], float)}); break
            time.sleep(2 ** k)
        except Exception: time.sleep(2 ** k)
    else: raise RuntimeError(job)
    r_.to_parquet(f + ".tmp"); os.replace(f + ".tmp", f)
panel = pd.read_parquet(f"{D}/rich.parquet").x_vol8.to_numpy(float); need = use & big & (~np.isfinite(panel) | (np.arange(len(y)) % 25 == 0)); ix = np.flatnonzero(need); ds = lambda t_: f"{pd.Timestamp(t_):%Y-%m-%d}"; jobs = sorted({(sym[asset[i]], ds(q)) for i in ix for q in (pm[i] - 5 * MIN, pm[i] + 3 * MIN - 1)}); print("posts", len(ix), "symbol-days", len(jobs), flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(fetch, jobs))
new = np.full(len(y), np.nan); im = new.copy()
for i in ix:
    k = pd.concat([pd.read_parquet(f"{CV}/{sym[asset[i]]}-{d}.parquet") for d in sorted({ds(pm[i] - 5 * MIN), ds(pm[i] + 3 * MIN - 1)})]); m = (k.open_ms >= (pm[i] - 5 * MIN) // 10**6) & (k.open_ms < (pm[i] + 3 * MIN) // 10**6)
    if m.sum() == 8: q = k.qv[m].sum(); new[i] = np.log((q + 1) / (adv[i] * 8 / 1440 + 1)); im[i] = 2 * k.tb[m].sum() / q - 1 if q > 0 else np.nan
both = np.isfinite(new) & np.isfinite(panel); print("check against the panel on", int(both.sum()), "posts: median gap", round(float(np.median(np.abs(new[both] - panel[both]))), 4), "corr", round(float(np.corrcoef(new[both], panel[both])[0, 1]), 4)); vb = np.where(np.isfinite(panel), panel, new); J = use & big & np.isfinite(vb) & np.isfinite(s); out = {}
def test(nm, m, rank=True):
    d = rk(vb, m); X = np.c_[np.ones(m.sum()), s[m], d[m], (s * d)[m]]; G = np.linalg.pinv(X.T @ X); be = G @ X.T @ y[m]; u = pd.DataFrame(X * (y[m] - X @ be)[:, None]).groupby(dy[m]).sum().to_numpy(); t_ = float((be / np.sqrt(np.diag(G @ (u.T @ u) @ G)))[-1]); h = d > 0; th = [np.nanmin(np.where(m & (d > c), d, np.nan)) for c in (-1, -1 / 3, 1 / 3)]
    third = [sp(s[m & (d > a_) & (d <= b_)], y[m & (d > a_) & (d <= b_)]) for a_, b_ in ((-1.01, -1 / 3), (-1 / 3, 1 / 3), (1 / 3, 1.01))]; o = {"n": int(m.sum()), "t": round(t_, 2), "IC light": sp(s[m & ~h], y[m & ~h]), "IC heavy": sp(s[m & h], y[m & h]), "IC by third": third, "profit light / heavy, bps": [round(float((s * y * vol * 6 ** .5 * 1e4)[m & q].mean()), 1) for q in (~h, h)], "heavy t": tt(s, m & h), "light t": tt(s, m & ~h)}; out[nm] = o; print(nm, o, flush=True); return o
seen = J & np.isfinite(panel); test("found sample (panel, 2023-26)", seen); A_, B_ = J & (yr <= 2022), J & (yr >= 2023) & ~np.isfinite(panel); a = test("CLEAN A: 2021-22", A_); b = test("CLEAN B: 2023-26 outside the panel", B_); c = test("CLEAN A+B", A_ | B_); test("everything", J); [test(f"  {Y}", J & (yr == Y)) for Y in YRS]
ok = [a["t"] > 0 and b["t"] > 0, c["t"] >= 1.65, a["IC heavy"] > a["IC light"] and b["IC heavy"] > b["IC light"]]; out["checks"] = [bool(x) for x in ok]; out["verdict"] = "HOLDS" if all(ok) else "DOES NOT HOLD"; print("== ", out["checks"], out["verdict"], flush=True)
cut = float(np.median(vb[seen])); hv = np.isfinite(vb) & (vb >= cut); cur = np.where(big & use, s, 0); print("\nbooks | cut", round(cut, 2), "= volume", round(np.exp(cut), 1), "x usual; share of jump posts above it: 2021-22", round(float(hv[A_].mean()), 2), "2023-26", round(float(hv[J & (yr >= 2023)].mean()), 2)); hlc = R.on_hl.to_numpy().astype(bool)
for nm, z in (("current rule", cur), ("heavy volume only", np.where(hv, cur, 0)), ("light volume only", np.where(hv, 0, cur))): v, n = book(z); w = (yd <= 2022); print(f"  Binance {nm:18s} posts {n} Sharpe {sh(v)} t {round(N.I4.nwt(v, 3), 2)} years {[sh(v[yd == Y]) for Y in YRS]} | 2021-22 {sh(v[w])} | Hyperliquid coins 2024-26 {sh(book(z, hlc)[0][yd >= 2024])}", flush=True); out["binance " + nm] = [n, sh(v), sh(v[w])]
rsrc = open(f"{here}/../newsbook/reference.py").read().split("def show(")[0]; sys.argv = ["x", E, "/dev/null"]; r_ = {"__name__": "ref"}; exec(rsrc, r_); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; ixr = np.flatnonzero((pub >= F.W0) & (pub < F.END) & np.isfinite(s0) & R.asset.isin(r_["names"]).to_numpy()); jh = np.nan_to_num(r_["jump"]); wf = np.clip(s0[ixr], -2, 2); base_ = np.abs(jh) >= 2; hvr = hv[ixr]; kn = np.isfinite(vb[ixr]); V_ = {}; print("  volume known for", round(float(kn[base_].mean()), 2), "of the Hyperliquid jump posts (the rest are left out of both)")
for nm, m in (("current rule", base_ & kn), ("heavy volume only", base_ & kn & hvr), ("light volume only", base_ & kn & ~hvr)): g1, c1, f_, *_ = r_["book"](m, z=wf); v = g1 + c1 + f_; V_[nm] = v; x = V_["current rule"]; out["HL " + nm] = {"posts": int(m.sum()), "sharpe": r_["sh"](v), "t": round(N.I4.nwt(v, 3), 2), "years": [r_["sh"](v[r_["yr"] == Y]) for Y in (2024, 2025, 2026)], "vs current t": round(N.I4.nwt(v / v.std() - x / x.std(), 3), 2)}; print("  Hyperliquid quotes,", nm, out["HL " + nm], flush=True)
np.save(f"{E}/combo_vol8.npy", vb); json.dump(out, open(f"{E}/combo4.json", "w"), indent=1, default=str); print("COMBO4 DONE")
