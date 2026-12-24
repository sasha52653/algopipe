"""tune24_protocol.json, on a GPU. Usage: tune24.py DATA.npz TEXTS.json OUT_DIR SEEDS(comma) [MODEL]
DATA: M (market inputs, nan allowed), y, ok, T, sample (row numbers) and sample_e (their embeddings by the encoder in use now)."""
import json, os, sys, time
import numpy as np, torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
DAY = 86400 * 10**9; Q = 90 * DAY; W0, END = 1704067200 * 10**9, 1795564800 * 10**9; EP, BS, KEEP = 5, 64, 6; torch.backends.cuda.matmul.allow_tf32 = True; dev = "cuda" if torch.cuda.is_available() else "cpu"; AC = lambda: torch.autocast(dev, dtype=torch.bfloat16)


class Net(nn.Module):
    def __init__(s, layers, nz, mu, sd):
        super().__init__(); q = lambda k: nn.Sequential(nn.Dropout(.3), nn.Linear(k, 24), nn.GELU(), nn.Dropout(.3)); s.layers = layers; s.a, s.b = q(nz), q(mu.numel()); s.h = nn.Sequential(nn.Linear(48, 24), nn.GELU(), nn.Dropout(.3), nn.Linear(24, 1)); s.register_buffer("mu", mu); s.register_buffer("sd", sd)
    def text(s, h, m):
        bias = torch.zeros(m.shape, dtype=h.dtype, device=h.device).masked_fill(~m, torch.finfo(h.dtype).min)[:, None, None, :]
        for l in s.layers: h = l(h, attention_mask=bias); h = h[0] if isinstance(h, tuple) else h
        v = h[:, 0].float(); return v / v.norm(dim=1, keepdim=True)
    def head(s, e, z): return s.h(torch.cat([s.a(z), s.b((e - s.mu) / s.sd)], 1))[:, 0]


def main(data, texts, out, seeds, model="BAAI/bge-base-en-v1.5"):
    t0 = time.time(); os.makedirs(out, exist_ok=True); D = np.load(data); X = json.load(open(texts)); y, ok, T, M = D["y"].astype(np.float32), D["ok"], D["T"], D["M"].astype(np.float64); n = len(y); say = lambda *a: print(*a, f"| {time.time() - t0:.0f} s", flush=True); tk = AutoTokenizer.from_pretrained(model); ids = tk(X, truncation=True, max_length=128)["input_ids"]; ln = np.array([len(i) for i in ids]); off = np.r_[0, np.cumsum(ln)]; enc = AutoModel.from_pretrained(model).to(dev).eval(); L = enc.encoder.layer; top0 = {k: v.detach().clone() for k, v in L[KEEP:].state_dict().items()}; H = torch.zeros((int(off[-1]), enc.config.hidden_size), dtype=torch.float16 if dev == "cuda" else torch.float32, device=dev); order = np.argsort(ln)
    pad = lambda b: (lambda w: (torch.tensor([ids[i] + [tk.pad_token_id] * (w - ln[i]) for i in b], device=dev), torch.arange(w, device=dev)[None] < torch.tensor(ln[b], device=dev)[:, None]))(int(ln[b].max()))
    grab = lambda b: (lambda w: (lambda m: (H[(torch.tensor(off[b], device=dev)[:, None] + torch.arange(w, device=dev)[None]).clamp(max=len(H) - 1)] * m[..., None], m))(torch.arange(w, device=dev)[None] < torch.tensor(ln[b], device=dev)[:, None]))(int(ln[b].max()))
    E = torch.zeros((n, enc.config.hidden_size), device=dev); base = Net(L[KEEP:], M.shape[1], torch.zeros(1), torch.ones(1))
    with torch.no_grad():
        for k in range(0, n, 256):                                             # the lower layers never change: their output is kept
            b = order[k:k + 256]; i, m = pad(b)
            with AC(): h = enc(input_ids=i, attention_mask=m.long(), output_hidden_states=True)
            H[torch.cat([torch.arange(off[j], off[j] + ln[j]) for j in b]).to(dev)] = h.hidden_states[KEEP][m].to(H.dtype); v = h.last_hidden_state[:, 0].float(); E[torch.tensor(b, device=dev)] = v / v.norm(dim=1, keepdim=True)
        k = D["sample"]; h, m = grab(k)
        with AC(): v = base.text(h.to(torch.bfloat16), m)
        say("rows", n, "tokens", int(off[-1]), "| kept layers against the whole encoder, largest gap", round(float((v - E[torch.tensor(k, device=dev)]).abs().max()), 4), "| against the embeddings in use, largest gap", round(float(np.abs(E[torch.tensor(k, device=dev)].cpu().numpy() - D["sample_e"]).max()), 4), "smallest likeness", round(float((E[torch.tensor(k, device=dev)].cpu().numpy() * D["sample_e"]).sum(1).min()), 5))
    def run(tuned, tr, sd, epochs, Z, mu, sg, val=None):
        torch.manual_seed(sd); rg = np.random.default_rng(sd); L[KEEP:].load_state_dict(top0); net = Net(L[KEEP:], M.shape[1], mu, sg).to(dev); heads = [p for k, p in net.named_parameters() if not k.startswith("layers")]; [p.requires_grad_(tuned) for p in L[KEEP:].parameters()]; opt = torch.optim.AdamW([{"params": heads, "lr": 1e-3, "weight_decay": .05}] + ([{"params": list(L[KEEP:].parameters()), "lr": 2e-5, "weight_decay": .01}] if tuned else [])); tot = EP * (len(tr) // BS); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / (.06 * tot)) * max(.02, 1 - k / tot)); ym = float(y[tr].mean()); hist = []
        for _ in range(epochs):
            net.train(); q = tr[rg.permutation(len(tr))]; bs = [c[np.argsort(ln[c])][j:j + BS] for i in range(0, len(q), BS * 50) for c in [q[i:i + BS * 50]] for j in range(0, len(c), BS)]
            for j in rg.permutation(len(bs)):
                b = bs[j]; bt = torch.tensor(b, device=dev); t = torch.tensor(y[b] - ym, device=dev)
                if tuned:
                    h, m = grab(b)
                    with AC(): e = net.text(h.to(torch.bfloat16), m)
                else: e = E[bt]
                l = ((net.head(e, Z[bt]) - t) ** 2).mean(); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            if val is not None: p = pred(net, tuned, val, Z); hist.append((float(np.mean((p - (y[val] - ym)) ** 2)), p))
        return net, hist
    def pred(net, tuned, ix, Z):
        net.eval(); o = np.zeros(len(ix), np.float32); od = np.argsort(ln[ix])
        with torch.no_grad():
            for k in range(0, len(ix), 512):
                w = od[k:k + 512]; b = ix[w]; bt = torch.tensor(b, device=dev)
                if tuned:
                    h, m = grab(b)
                    with AC(): e = net.text(h.to(torch.bfloat16), m)
                else: e = E[bt]
                o[w] = net.head(e, Z[bt]).float().cpu().numpy()
        return o
    for sd in seeds:
        for kind in ("control", "tuned"):
            f = f"{out}/{kind}_{sd}.npy"
            if os.path.exists(f): continue
            S = np.full(n, np.nan, np.float32)
            for a0 in range(W0, END, Q):
                tr = np.flatnonzero(ok & (T + DAY <= a0)); te = np.flatnonzero((T >= a0) & (T < min(a0 + Q, END))); q = np.quantile(T[tr], .8); A, V = tr[T[tr] + DAY <= q], tr[T[tr] > q]; zm, zs = np.nanmean(M[tr], 0), np.nanstd(M[tr], 0); Z = torch.tensor(np.nan_to_num(np.clip((M - zm) / np.where(zs > 0, zs, 1), -5, 5)), dtype=torch.float32, device=dev); et = E[torch.tensor(tr, device=dev)]; mu, sg = et.mean(0), et.std(); _, h = run(kind == "tuned", A, sd, EP, Z, mu, sg, V); e = int(np.argmin([l for l, _ in h])); net, _ = run(kind == "tuned", tr, sd, e + 1, Z, mu, sg); p = pred(net, kind == "tuned", te, Z); S[te] = (p - h[e][1].mean()) / (h[e][1].std() + 1e-9); say(kind, sd, "train", len(tr), "passes", e + 1, "check error", [round(l, 4) for l, _ in h], "guess the mean", round(float(np.var(y[V])), 4))
            np.save(f, S)
    say("ALL DONE")


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")], *sys.argv[5:])
