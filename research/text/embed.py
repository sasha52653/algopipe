"""Masked news embeddings (embed_protocol.json). Runs in its own venv (onnxruntime, tokenizers). Usage: embed.py TEXT_DIR OUT_DIR"""
import json, os, re, sys, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textsrc import NAMES
HF = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
NAME_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, NAMES), key=len, reverse=True)) + r")\b", re.I)


def mask(text, coins):
    t = re.sub(r"https?://\S+|www\.\S+|t\.me/\S+", " ", text); t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"(?:\b[A-Z][\w'.-]*\s+){1,3}\(\$?[A-Z0-9]{2,15}\)", "the coin ", t)                      # Cow Protocol (COW)
    t = re.sub(r"\$[A-Za-z][A-Za-z0-9]{1,14}\b", "the coin", t)
    for c in coins:
        t = re.sub(rf"\b(?:1000+|1M)?{re.escape(c)}(?:/?(?:USDT|USDC|USD|KRW|BTC|ETH|BUSD|PERP))?\b", "the coin", t)
    t = NAME_RE.sub("the coin", t); t = re.sub(r"\d[\d.,:/%-]*", "#", t); t = re.sub(r"(?:the coin[\s,&]*(?:and )?){2,}", "the coin ", t)
    return re.sub(r"\s+", " ", t).strip()


def encode(texts, out):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{out}/tokenizer.json"); tk.enable_truncation(128); tk.enable_padding()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; s = ort.InferenceSession(f"{out}/model.onnx", so, providers=["CPUExecutionProvider"])
    need = {i.name for i in s.get_inputs()}; order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), 384), np.float32)
    for k in range(0, len(texts), 64):
        ix = order[k:k + 64]; e = tk.encode_batch([texts[i] for i in ix]); ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e])
        h = s.run(None, {a: b for a, b in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a in need})[0]
        v = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True); E[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
        if k % 25600 == 0: print(k, flush=True)
    return E


def full(text_dir, out):
    """Every usable post with its whole embedding (news_protocol.json): all.parquet and all.npy."""
    d = pd.read_parquet(f"{text_dir}/items.parquet"); d = d[d.time_ok & ~d.edited.fillna(False).astype(bool)].copy()
    f = (d.title.fillna("") + "\n" + d.text.fillna("")).str.strip(); d = d[~f.str.contains(r"[\uac00-\ud7a3]")]; f = f[d.index]
    d["masked"] = [mask(t[:1500], c) for t, c in zip(f, d.coins)]; d["head"] = [mask(t.split("\n")[0][:240], c).lower() + "|" + ",".join(sorted(c)) for t, c in zip(f, d.coins)]
    d = d[d.masked.str.len() >= 20].sort_values("published"); d = d[~(d.groupby("head").published.diff() < pd.Timedelta("24h"))].reset_index(drop=True)
    print("posts", len(d), flush=True); np.save(f"{out}/all.npy", encode(list(d.masked), out)); d[["published", "source", "coins", "masked"]].to_parquet(f"{out}/all.parquet"); print("EMBED DONE", flush=True)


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
    (full if sys.argv[3:] == ["full"] else main)(*map(os.path.expanduser, sys.argv[1:3]))
