"""Embeddings of every training and test text by another encoder, in the order present, new, coins ending in B, month. Stops and resumes; idle around 4-hour closes.
Usage: large_embed.py EMBED_DIR MODEL_DIR OUT.npy   (encoder's venv)"""
import json, os, sys, time, numpy as np, pandas as pd
E, M, OUT = map(os.path.expanduser, sys.argv[1:4]); X = os.path.expanduser("~/algopipe-research/text_more/test"); t0 = time.time()
texts = np.r_[pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]).text.to_numpy(), pd.read_parquet(f"{X}/rows.parquet", columns=["text"]).text.to_numpy(), pd.read_parquet(f"{X}_b/rows.parquet", columns=["text"]).text.to_numpy(), pd.read_parquet(os.path.expanduser("~/algopipe-news4/month/month_rows.parquet"), columns=["text"]).text.to_numpy()].astype(str)
u, inv = np.unique(texts, return_inverse=True); import onnxruntime as ort; from tokenizers import Tokenizer
tk = Tokenizer.from_file(f"{M}/tokenizer.json"); tk.enable_truncation(128); tk.enable_padding(); so = ort.SessionOptions(); so.intra_op_num_threads = 4; s = ort.InferenceSession(f"{M}/model.onnx", so, providers=["CPUExecutionProvider"]); need = {i.name for i in s.get_inputs()}; order = np.argsort([len(t) for t in u]); part = OUT + ".part.npy"; st = OUT + ".done"
dim = s.get_outputs()[0].shape[-1]; Ev = np.lib.format.open_memmap(part, mode="r+" if os.path.exists(st) else "w+", dtype=np.float32, shape=(len(u), dim)); k0 = int(open(st).read()) if os.path.exists(st) else 0; print("rows", len(texts), "texts", len(u), "dim", dim, "from", k0, flush=True)
quiet = lambda: (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 46) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime())
for k in range(k0, len(u), 32):
    while quiet(): time.sleep(20)
    ix = order[k:k + 32]; e = tk.encode_batch([u[i] for i in ix]); ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e]); h = s.run(None, {a: b for a, b in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a in need})[0]; v = h[:, 0]; Ev[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
    if (k // 32) % 50 == 49: Ev.flush(); open(st, "w").write(str(k + 32)); print(k + 32, f"{time.time() - t0:.0f} s", flush=True)
np.save(OUT, np.asarray(Ev)[inv].astype(np.float16)); print("EMBED DONE", f"{time.time() - t0:.0f} s")
