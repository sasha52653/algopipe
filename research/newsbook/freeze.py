"""Train the final news net once, as the walk-forward does at its last step (every row since 2021, stocks removed), and write model/.
The net is refitted here with the code of fusion.net_fit so its weights can be saved; its outputs must equal net_fit's own.
Usage: freeze.py EMBED_DIR MODEL_DIR"""
import glob, hashlib, json, os, shutil, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import Net

E, M = map(os.path.expanduser, sys.argv[1:3]); D = f"{E}/bge_target"; os.makedirs(M, exist_ok=True); torch.set_num_threads(4)
R = pd.read_parquet(f"{D}/rows.parquet"); X = np.load(f"{D}/e.npy").astype(float); t = R.entry.to_numpy(); vol = R.vol.to_numpy(); uniq = lambda pat: {i for f in glob.glob(f"{N.RAW}/{pat}") for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()}
hip = {i.split(":")[-1] for i in uniq("hyperliquid_api/bars/4h/*.parquet") if i.startswith("hl:hip3:")}; main = {asset_of(i, {}) for i in uniq("hyperliquid_s3/bars/4h/*.parquet")}; stock = np.isin(R.asset.to_numpy(), list(hip - main - {"ANT", "BOT"})) & (R["pub"].to_numpy() >= pd.Timestamp("2025-06-01").value)
y0 = np.clip(R.r_3_24h.to_numpy(float) / (vol * 6 ** .5), -4, 4); tr = np.flatnonzero(np.isfinite(y0) & ~stock & (t + N.DAY <= F.END)); mu, sd = X[tr].mean(0), X[tr].std(); Z = (X - mu) / sd; y = y0 - y0[tr].mean(); cut = np.quantile(t[tr], .8); A, B = tr[t[tr] + N.DAY <= cut], tr[t[tr] > cut]; te = tr[-300:]
ref_pv, ref_p = F.net_fit(None, Z, y, A, B, tr, te); T = lambda a: torch.tensor(np.asarray(a, np.float32)); Xt, Yt = T(Z), T(y)
class Mod(torch.nn.Module):                                                 # fusion.net_fit's Net for one block
    def __init__(s):
        super().__init__(); L = torch.nn; s.b = L.ModuleList([L.Sequential(L.Dropout(.3), L.Linear(768, 24), L.GELU(), L.Dropout(.3))]); s.h = L.Sequential(L.Linear(24, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 1))
    def forward(s, ix): return s.h(torch.cat([f(Xt[ix]) for f in s.b], 1))[:, 0]
def go(ix, ep, seed, val=None):
    torch.manual_seed(seed); m = Mod(); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); g = torch.Generator().manual_seed(seed); ix = torch.tensor(ix); L = []
    for _ in range(ep):
        m.train(); q = ix[torch.randperm(len(ix), generator=g)]
        for k in range(0, len(q), 256): i = q[k:k + 256]; o.zero_grad(); ((m(i) - Yt[i]) ** 2).mean().backward(); o.step()
        if val is not None:
            m.eval()
            with torch.no_grad(): p = m(torch.tensor(val)); L.append((float(((p - Yt[val]) ** 2).mean()), p.numpy()))
    return m, L
pv, out, ep = [], {"mu": mu, "sd": sd, "seeds": 5}, []
for s in range(5):
    _, L = go(A, 12, s, B); e = int(np.argmin([l for l, _ in L])); ep.append(e + 1); pv.append(L[e][1]); m, _ = go(tr, e + 1, s); d = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    out |= {f"w1_{s}": d["b.0.1.weight"], f"b1_{s}": d["b.0.1.bias"], f"w2_{s}": d["h.0.weight"], f"b2_{s}": d["h.0.bias"], f"w3_{s}": d["h.3.weight"], f"b3_{s}": d["h.3.bias"]}
pv = np.mean(pv, 0); out |= {"m": pv.mean(), "s": pv.std() + 1e-9}; np.savez(f"{M}/net.npz", **out); mine = Net(f"{M}/net.npz")(X[te]); ref = (ref_p - ref_pv.mean()) / (ref_pv.std() + 1e-9); gap = float(np.abs(mine - ref).max()); print("rows", len(tr), "validation rows", len(B), "epochs", ep, "| largest gap to fusion.net_fit:", gap); assert gap < 1e-4
for f in ("model.onnx", "tokenizer.json"): shutil.copy2(f"{E}/bge/{f}", f"{M}/{f}")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); allz = Net(f"{M}/net.npz")(X[tr])
json.dump({"trained_on": {"rows": len(tr), "from": str(pd.Timestamp(t[tr].min())), "to": str(pd.Timestamp(t[tr].max()))}, "epochs": ep, "score mean and sd on training rows": [round(float(allz.mean()), 3), round(float(allz.std()), 3)], "sha256": {f: sha(f"{M}/{f}") for f in ("net.npz", "model.onnx", "tokenizer.json")}}, open(f"{M}/manifest.json", "w"), indent=1); print(open(f"{M}/manifest.json").read(), "\nFREEZE DONE")
