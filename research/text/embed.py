"""Masked news embeddings (embed_protocol.json). Runs in its own venv (onnxruntime, tokenizers). Usage: embed.py TEXT_DIR OUT_DIR"""
import json, os, re, sys, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textsrc import NAMES
HF = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
NAME_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, NAMES), key=len, reverse=True)) + r")\b", re.I)


def mask(text, coins, numbers=True):
    t = re.sub(r"https?://\S+|www\.\S+|t\.me/\S+", " ", text); t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"(?:\b[A-Z][\w'.-]*\s+){1,3}\(\$?[A-Z0-9]{2,15}\)", "the coin ", t)                      # Cow Protocol (COW)
    t = re.sub(r"\$[A-Za-z][A-Za-z0-9]{1,14}\b", "the coin", t)
    for c in coins:
        t = re.sub(rf"\b(?:1000+|1M)?{re.escape(c)}(?:/?(?:USDT|USDC|USD|KRW|BTC|ETH|BUSD|PERP))?\b", "the coin", t)
    t = NAME_RE.sub("the coin", t); t = re.sub(r"\d[\d.,:/%-]*", "#", t) if numbers else t; t = re.sub(r"(?:the coin[\s,&]*(?:and )?){2,}", "the coin ", t)
    return re.sub(r"\s+", " ", t).strip()


def encode(texts, out, dim=384, cls=False):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{out}/tokenizer.json"); tk.enable_truncation(128); tk.enable_padding()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; s = ort.InferenceSession(f"{out}/model.onnx", so, providers=["CPUExecutionProvider"])
    need = {i.name for i in s.get_inputs()}; order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), dim), np.float32)
    for k in range(0, len(texts), 64):
        ix = order[k:k + 64]; e = tk.encode_batch([texts[i] for i in ix]); ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e])
        h = s.run(None, {a: b for a, b in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a in need})[0]
        v = h[:, 0] if cls else (h * m[..., None]).sum(1) / m.sum(1, keepdims=True); E[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
        if k % 25600 == 0: print(k, flush=True)
    return E


def full(text_dir, out):
    """Every usable post with its whole embedding (news_protocol.json): all.parquet and all.npy."""
    d = pd.read_parquet(f"{text_dir}/items.parquet"); d = d[d.time_ok & ~d.edited.fillna(False).astype(bool)].copy()
    f = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip(); d = d[~f.str.contains(r"[\uac00-\ud7a3]")]; f = f[d.index]
    d["masked"] = [mask(t[:1500], c) for t, c in zip(f, d.coins)]; d["head"] = [mask(t.split("\n")[0][:240], c).lower() + "|" + ",".join(sorted(c)) for t, c in zip(f, d.coins)]
    d = d[d.masked.str.len() >= 20].sort_values("published"); d = d[~(d.groupby("head").published.diff() < pd.Timedelta("24h"))].reset_index(drop=True)
    print("posts", len(d), flush=True); np.save(f"{out}/all.npy", encode(list(d.masked), out)); d[["published", "source", "coins", "masked"]].to_parquet(f"{out}/all.parquet"); print("EMBED DONE", flush=True)


def bge(text_dir, out):
    """Coin-tagged posts through bge-base-en-v1.5 (fusion_protocol.json): numbers kept, names masked."""
    b = f"{out}/bge"; os.makedirs(b, exist_ok=True); u = "https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/main/"
    for f, p in (("tokenizer.json", "tokenizer.json"), ("onnx/model.onnx", "model.onnx")):
        if not os.path.exists(f"{b}/{p}"): urllib.request.urlretrieve(u + f, f"{b}/{p}.tmp"); os.replace(f"{b}/{p}.tmp", f"{b}/{p}")
    d = pd.read_parquet(f"{text_dir}/items.parquet"); d = d[d.time_ok & ~d.edited.fillna(False).astype(bool) & d.coins.str.len().between(1, 5) & (d.published < "2026-11-26")].copy(); d = d[[list(c) != ["BTC"] for c in d.coins]]
    f = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip(); d = d[~f.str.contains(r"[\uac00-\ud7a3]")]; f = f[d.index]
    d["masked"] = [mask(t[:1200], c, False) for t, c in zip(f, d.coins)]; d["head"] = [mask(t.split("\n")[0][:240], c).lower() + "|" + ",".join(sorted(c)) for t, c in zip(f, d.coins)]
    d = d[d.masked.str.len() >= 20].sort_values("published"); d = d[~(d.groupby("head").published.diff() < pd.Timedelta("24h"))].reset_index(drop=True); print("posts", len(d), flush=True)
    np.save(f"{b}/e.npy", encode(list(d.masked), b, 768, True)); d[["published", "source", "kind", "coins", "masked"]].to_parquet(f"{b}/posts.parquet"); print("BGE DONE", flush=True)


def mask_for(text, coins, target):
    """The post from one coin's side: 'this coin', 'another coin', BTC visible."""
    who = lambda c: "this coin" if c == target else "Bitcoin" if c == "BTC" else "another coin"
    t = re.sub(r"https?://\S+|www\.\S+|t\.me/\S+", " ", text); t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"(?:\b[A-Z][\w'.-]*\s+){1,3}\(\$?([A-Z0-9]{2,15})\)", lambda m: who(m.group(1)) + " ", t)
    for c in sorted(coins, key=len, reverse=True):
        t = re.sub(rf"(?<![A-Za-z0-9])[$#]?(?:1000+|1M)?{re.escape(c)}(?:/?(?:USDT|USDC|USD|KRW|BTC|ETH|BUSD|PERP))?(?![A-Za-z0-9])", who(c), t)
    t = re.sub(r"\$[A-Za-z][A-Za-z0-9]{1,14}\b", "another coin", t); t = NAME_RE.sub(lambda m: who(NAMES[m.group(1).lower()]), t)
    return re.sub(r"\s+", " ", t).strip()


def target(text_dir, out):
    """One embedding per row of rows.parquet (target_protocol.json) into OUT/bge_target."""
    b, o = f"{out}/bge", f"{out}/bge_target"; os.makedirs(o, exist_ok=True); p = pd.read_parquet(f"{b}/posts.parquet"); R = pd.read_parquet(f"{b}/rows.parquet")
    d = pd.read_parquet(f"{text_dir}/items.parquet"); d = d[d.time_ok & d.coins.str.len().between(1, 5) & (d.published < "2026-11-26")]; f = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip()
    raw = {(s, t, tuple(c)): x for s, t, c, x in zip(d.source, d.published, d.coins, f)}; txt = [raw.get((s, t, tuple(c))) for s, t, c in zip(p.source, p.published, p.coins)]; print("posts", len(p), "raw text missing", sum(x is None for x in txt), flush=True)
    T = [mask_for(txt[i][:1200], p.coins[i], a) if txt[i] else p.masked[i] for i, a in zip(R.post, R.asset)]; m = p.coins.str.len().to_numpy()[R.post] > 1
    for i in np.flatnonzero(m)[[100, 3000, 9000, 15000]]: print("  ", R.asset[i], "|", T[i][:160])
    u, inv = np.unique(np.array(T, dtype=object).astype(str), return_inverse=True); print("rows", len(T), "unique texts", len(u), flush=True); np.save(f"{o}/e.npy", encode(list(u), b, 768, True)[inv])
    R.assign(post=np.arange(len(R)), multi=m).to_parquet(f"{o}/rows.parquet"); print("TARGET DONE", flush=True)


def main(text_dir, out):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    os.makedirs(out, exist_ok=True)
    for f, p in (("tokenizer.json", "tokenizer.json"), ("onnx/model.onnx", "model.onnx")):
        if not os.path.exists(f"{out}/{p}"): urllib.request.urlretrieve(HF + f, f"{out}/{p}.tmp"); os.replace(f"{out}/{p}.tmp", f"{out}/{p}")
    d = pd.read_parquet(f"{text_dir}/items.parquet"); n0 = len(d); nc = d.coins.str.len()
    d = d[d.time_ok & ~d.edited.fillna(False).astype(bool) & nc.between(1, 5)].copy()
    full = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip(); d = d[~full.str.contains(r"[\uac00-\ud7a3]")]; full = full[d.index]
    d["masked"] = [mask(t[:1500], c) for t, c in zip(full, d.coins)]
    d["head"] = [mask(t.split("\n")[0][:240], c).lower() + "|" + ",".join(sorted(c)) for t, c in zip(full, d.coins)]
    d = d[d.masked.str.len() >= 20].sort_values("published"); gap = d.groupby("head").published.diff(); d = d[~(gap < pd.Timedelta("24h"))].reset_index(drop=True)
    print("items", n0, "used", len(d), flush=True)
    for x in d.masked.sample(8, random_state=1): print("  ", x[:150])
    tk = Tokenizer.from_file(f"{out}/tokenizer.json"); tk.enable_truncation(128); tk.enable_padding()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; s = ort.InferenceSession(f"{out}/model.onnx", so, providers=["CPUExecutionProvider"])
    need = {i.name for i in s.get_inputs()}; order = np.argsort(d.masked.str.len().values); E = np.zeros((len(d), 384), np.float32)
    for k in range(0, len(d), 64):
        ix = order[k:k + 64]; e = tk.encode_batch([d.masked[i] for i in ix]); ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e])
        h = s.run(None, {a: b for a, b in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a in need})[0]
        v = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True); E[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
        if k % 12800 == 0: print(k, flush=True)
    fit = (d.published < pd.Timestamp("2024-10-01")).values; mu = E[fit].mean(0); w, V = np.linalg.eigh(np.cov((E[fit] - mu).T)); V = V[:, ::-1][:, :8]
    print("PCA variance share", round(float(w[::-1][:8].sum() / w.sum()), 3), "fit posts", int(fit.sum()))
    Z = (E - mu) @ V / np.sqrt(w[::-1][:8])
    for j in range(8):
        for lab, i in (("hi", np.argmax(Z[:, j])), ("lo", np.argmin(Z[:, j]))): print(f"  pc{j} {lab}: {d.masked[i][:110]}")
    o = d[["published", "source", "coins"]].copy()
    for j in range(8): o[f"pc{j}"] = Z[:, j].astype(np.float32)
    o.to_parquet(f"{out}/posts.parquet"); print("EMBED DONE", flush=True)


if __name__ == "__main__":
    {"full": full, "bge": bge, "target": target}.get(sys.argv[3] if len(sys.argv) > 3 else "", main)(*map(os.path.expanduser, sys.argv[1:3]))
