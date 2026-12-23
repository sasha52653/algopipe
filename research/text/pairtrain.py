"""Trains encoders on price reactions (pair_protocol.json); runs on a GPU. Usage: pairtrain.py pairs.parquet OUT_DIR MODEL NAME SEEDS LABEL   (LABEL react|past24)"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
BLOCKS = [pd.Timestamp(x).value for x in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-11-25")]; H = 60 * 60 * 10**9; EP = 4
torch.backends.cuda.matmul.allow_tf32 = True


class Net(torch.nn.Module):
    def __init__(s, name):
        super().__init__(); s.enc = AutoModel.from_pretrained(name).float(); d = s.enc.config.hidden_size; s.drop = torch.nn.Dropout(.1); s.head = torch.nn.Linear(d, 1); L = s.enc.encoder.layer
        for q in s.enc.embeddings.parameters(): q.requires_grad = False
        for k in range(len(L) // 2):
            for q in L[k].parameters(): q.requires_grad = False
    def forward(s, ids, mask): return s.head(s.drop(s.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float()))[:, 0]


def batches(ix, post, ln, rg, size=32, shuffle=True):
    """Whole posts together, of similar length."""
    g = pd.Series(ix).groupby(post[ix]).apply(list).tolist(); k = np.array([max(ln[i] for i in q) for q in g]) + (rg.uniform(-12, 12, len(g)) if shuffle else 0); out, cur = [], []
    for j in np.argsort(k):
        if len(cur) + len(g[j]) > size: out.append(cur); cur = []
        cur = cur + g[j]
    out.append(cur); return [out[j] for j in (rg.permutation(len(out)) if shuffle else range(len(out)))]


def main(path, out, model, name, seeds, label):
    D = pd.read_parquet(path); post = D.post.to_numpy(); pub = D["pub"].to_numpy(); raw = D[label].to_numpy(float); y = D.react_rel.to_numpy(float) if label == "react" else np.clip(D.past24 / (D.vol * 6 ** .5), -6, 6).to_numpy(float); gap = np.nanmedian(np.abs(raw)); ok = np.isfinite(raw) & np.isfinite(y)
    tk = AutoTokenizer.from_pretrained(model); enc = tk(D.text.tolist(), truncation=True, max_length=128)["input_ids"]; ln = np.array([len(e) for e in enc]); pad = tk.pad_token_id; dev = "cuda"; os.makedirs(out, exist_ok=True)
    def tens(b):
        n = max(ln[i] for i in b); ids = torch.full((len(b), n), pad); m = torch.zeros((len(b), n), dtype=torch.long)
        for k, i in enumerate(b): ids[k, :ln[i]] = torch.tensor(enc[i]); m[k, :ln[i]] = 1
        return ids.to(dev), m.to(dev)
    def loss(s, b):
        t = torch.tensor(y[b], dtype=torch.float32, device=dev); r = torch.tensor(raw[b], dtype=torch.float32, device=dev); p = torch.tensor(post[b], device=dev); L = torch.nn.functional.huber_loss(s, t / 2, delta=1.0); i, j = torch.triu_indices(len(b), len(b), 1, device=dev); k = (p[i] == p[j]) & (r[i] != r[j]); i, j = i[k], j[k]
        if len(i): w = torch.clamp((r[i] - r[j]).abs() / gap, max=3.0); L = L + 1.0 * (w * torch.nn.functional.softplus(-torch.sign(r[i] - r[j]) * (s[i] - s[j]) * 2)).sum() / len(b)
        return L
    def fit(tr, seed, epochs, val=None):
        torch.manual_seed(seed); rg = np.random.default_rng(seed); net = Net(model).to(dev); P = [q for n, q in net.enc.named_parameters() if q.requires_grad]; opt = torch.optim.AdamW([{"params": P, "lr": 2e-5}, {"params": net.head.parameters(), "lr": 2e-4}], weight_decay=.01, fused=True); n = len(batches(tr, post, ln, rg)); tot = n * EP; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / (.06 * tot)) * max(0.0, 1 - k / tot)); hist = []
        for e in range(epochs):
            net.train()
            for b in batches(tr, post, ln, rg):
                with torch.autocast(dev, dtype=torch.bfloat16): s = net(*tens(b))
                l = loss(s.float(), b); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                if sch.last_epoch < tot: sch.step()
            if val is not None: s = score(net, val); hist.append(vloss(s, val))
        return net, hist
    def score(net, ix):
        net.eval(); s = np.zeros(len(D), np.float32)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for b in batches(ix, post, ln, np.random.default_rng(0), 128, False): s[b] = net(*tens(b)).float().cpu().numpy()
        return s[ix]
    def vloss(s, ix):
        f = torch.zeros(len(D)); f[ix] = torch.tensor(s); return float(np.mean([loss(f[b].to(dev), b).item() for b in batches(ix, post, ln, np.random.default_rng(0), 128, False)]))
    S = np.full((len(D), len(seeds)), np.nan, np.float32); log = []
    for k in range(6):
        a, z = BLOCKS[k], BLOCKS[k + 1]; tr = np.flatnonzero(ok & (pub + 2 * H < a)); te = np.flatnonzero((pub >= a) & (pub < z)); cut = np.quantile(pub[tr], .85); A, B = tr[pub[tr] + 2 * H < cut], tr[pub[tr] >= cut]
        for q, sd in enumerate(seeds):
            t0 = time.time(); _, h = fit(A, sd, EP, B); e = int(np.argmin(h)) + 1; net, _ = fit(tr, sd, e); s = score(net, te); S[te, q] = (s - s.mean()) / s.std(); log.append({"block": k, "seed": sd, "train": len(tr), "val_loss": [round(v, 4) for v in h], "epochs": e, "secs": round(time.time() - t0)}); print(name, log[-1], flush=True)
            del net; torch.cuda.empty_cache(); np.save(f"{out}/{name}.npy", S)
    json.dump(log, open(f"{out}/{name}.json", "w")); print(name, "TRAIN DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv; main(a[1], a[2], a[3], a[4], [int(v) for v in a[5].split(",")], a[6])
