"""ml_protocol.json. Usage: ml.py posts|prep EMBED_DIR ; ml.py embed EMBED_DIR MODEL_DIR (encoder's venv). Training and book: tg4.py with DIR2=text_more3 EMB=ml."""
import os, re, sys, time
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; O3 = os.path.expanduser("~/algopipe-research/text_more3")
if MODE_ in ("posts", "prep"):
    s = open(f"{here}/news_more.py").read(); a = 'O = os.path.expanduser("~/algopipe-research/text_more")'; b = 's, t, full = x["source"], x["published_ms"] * 10**6, (x["text"] or "").strip()'; c0 = s.index('        if re.search("['); c1 = s.index('no("Korean or too short", s); continue') + len('no("Korean or too short", s); continue'); assert s.count(a) == 1 and s.count(b) == 1 and c1 - c0 < 200
    ZH = {"比特币": "BTC", "以太坊": "ETH", "索拉纳": "SOL", "瑞波币": "XRP", "狗狗币": "DOGE", "币安币": "BNB"}
    def cjk(t):
        for k, v in ZH.items(): t = t.replace(k, f" {v} ")
        return re.sub(r"(?<=[\u3400-\u9fff\uac00-\ud7a3])(?=[A-Za-z0-9$(])|(?<=[A-Za-z0-9)])(?=[\u3400-\u9fff\uac00-\ud7a3])", " ", t)
    ZHM = re.compile(r"突破|跌破|涨超|跌超|涨幅|跌幅|爆仓|资金费率|多空比|恐慌|贪婪|净流入|净流出|转入|转出|市值|焦点关注|行情")
    s = s[:c0] + '        if len(mask(full[:1200], c, False)) < 8 or ZHM.search(full.split("\\n")[0][:80]): no("too short or a Chinese price line", s); continue' + s[c1:]
    s = s.replace(a, 'O = os.path.expanduser("~/algopipe-research/text_more3")').replace(b, 's, t, full = x["source"], x["published_ms"] * 10**6, cjk(((x.get("title") or "") + "\\n" + (x["text"] or "")).strip())').replace("os.path.abspath(__file__)", repr(f"{here}/news_more.py")); d_ = 'it = it[it.time_ok & it.coins.str.len().between(1, 5)]'; assert s.count(d_) == 1; s = s.replace(d_, d_[:-1] + ' & ~it.source.str.contains("upbit")]'); exec(s); sys.exit()                      # the Upbit notices are in the present collection: they must not count as their own repeats
import numpy as np, pandas as pd, onnxruntime as ort; from tokenizers import Tokenizer
E = os.path.expanduser(E_); M = os.path.expanduser(sys.argv[3]); OUT = os.path.expanduser("~/algopipe-research/text_more/test"); os.makedirs(f"{E}/ml", exist_ok=True); t0 = time.time(); tk = Tokenizer.from_file(f"{M}/tokenizer.json"); tk.enable_truncation(128); tk.enable_padding(pad_id=1, pad_token="<pad>"); so = ort.SessionOptions(); so.intra_op_num_threads = 4; ses = ort.InferenceSession(f"{M}/model.onnx", so, providers=["CPUExecutionProvider"]); need = {i.name for i in ses.get_inputs()}
quiet = lambda: (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 46) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime())
def enc(texts, out):
    if os.path.exists(out): return print("there:", out)
    u, inv = np.unique(np.asarray(texts).astype(str), return_inverse=True); order = np.argsort([len(t) for t in u]); V = np.zeros((len(u), 768), np.float32); print(out, "rows", len(texts), "texts", len(u), flush=True)
    for k in range(0, len(u), 64):
        while quiet(): time.sleep(20)
        ix = order[k:k + 64]; e = tk.encode_batch(["query: " + u[i] for i in ix]); ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e]); h = ses.run(None, {a_: b_ for a_, b_ in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a_ in need})[0]; v = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True); V[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
        if (k // 64) % 100 == 99: print(k + 64, f"{time.time() - t0:.0f} s", flush=True)
    np.save(out, V[inv]); print("saved", out, f"{time.time() - t0:.0f} s", flush=True)
PP = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["row", "text"]); assert (PP["row"].to_numpy() == np.arange(len(PP))).all() or PP["row"].is_monotonic_increasing; enc(PP.text.to_numpy(), f"{E}/ml/present.npy"); enc(pd.read_parquet(f"{OUT}/rows.parquet", columns=["text"]).text.to_numpy(), f"{OUT}/e_ml.npy")
if os.path.exists(f"{O3}/test/rows.parquet"): enc(pd.read_parquet(f"{O3}/test/rows.parquet", columns=["text"]).text.to_numpy(), f"{O3}/test/e_ml.npy")
print("EMBED DONE")
