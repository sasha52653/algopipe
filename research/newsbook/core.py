"""The live rule of protocol.json as plain functions and one engine. live.py feeds it from the server, replay.py from the archive.
Times are integers in minutes since the epoch unless a name says _ms."""
import csv, json, math, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "text"))

H4, DAY = 240, 1440; NC = 400; FIELDS = ("mid", "bid", "ask", "vlm", "funding"); MID, BID, ASK, VLM, FUND = range(5)
SCALE, JUMP, HOLD, CAP, FEE, HEDGE_FEE, FLOOR = 0.25, 2.0, 1440, 2.0, 4.5e-4, 5e-4, 1e6
KOREAN = re.compile(r"[\uac00-\ud7a3]")
ceil_min = lambda ms: -(-ms // 60_000)


def dump(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def add_line(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def lines(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


class Snaps:
    """One quote per coin per minute: DIR/YYYYMMDD.f4 is a (1440, NC, 5) float32 array, coins.json the column order (append-only)."""
    def __init__(self, d):
        self.d = d; os.makedirs(d, exist_ok=True); self.maps = {}; self.p = os.path.join(d, "coins.json"); self.load()

    def load(self):
        self.coins = json.load(open(self.p)) if os.path.exists(self.p) else []; self.col = {c: i for i, c in enumerate(self.coins)}

    def columns(self, names):
        new = [c for c in names if c not in self.col]
        if new:
            for c in new:
                self.col[c] = len(self.coins); self.coins.append(c)
            if len(self.coins) > NC:
                raise RuntimeError("more coins than columns")
            dump(self.p, self.coins)

    def day(self, t, create=False):
        k = t // DAY
        if k not in self.maps:
            f = os.path.join(self.d, f"{np.datetime64(int(k), 'D')}".replace("-", "") + ".f4")
            if not os.path.exists(f):
                if not create:
                    return None
                a = np.memmap(f + ".tmp", np.float32, "w+", shape=(DAY, NC, 5)); a[:] = np.nan; a.flush(); del a; os.replace(f + ".tmp", f)
            if len(self.maps) > 6:
                self.maps.pop(min(self.maps))
            self.maps[k] = np.memmap(f, np.float32, "r+" if create else "r", shape=(DAY, NC, 5))
        return self.maps[k]

    def write(self, t, rows):
        self.columns(rows); m = self.day(t, True); a = np.full((NC, 5), np.nan, np.float32)
        for c, v in rows.items():
            a[self.col[c]] = v
        m[t % DAY] = a; m.flush()

    def at(self, t):
        m = self.day(t)
        if m is None:
            return None
        a = np.array(m[t % DAY], float); return a if np.isfinite(a[:, MID]).any() else None

    def near(self, t, tries, now):
        """The snapshot at t, or the first available of t + tries; None if there is none up to now."""
        for d in (0,) + tuple(tries):
            if t + d <= now:
                a = self.at(t + d)
                if a is not None:
                    return a, t + d
        return None, None


class Closes:
    """Mids at the 4-hour closes (closes.jsonl); volatility = standard deviation of the last 180 simple returns, at least 36."""
    def __init__(self, path, snaps):
        self.path, self.s, self.m = path, snaps, {}
        for x in lines(path):
            self.m[x["t"]] = x["mid"]

    def add(self, t, mids, log=True):
        self.m[t] = mids
        if log:
            add_line(self.path, {"t": t, "mid": mids})

    def vol(self, coin, t):
        """Volatility known at the last close at or before t."""
        T = t // H4 * H4; p = np.array([self.m.get(T - H4 * k, {}).get(coin) or np.nan for k in range(186, -1, -1)], float)   # 6 extra so a gap at the window's edge is carried too
        gap = 0
        for i in range(1, len(p)):                                       # a missing snapshot keeps the last price, for up to 6 closes
            gap = 0 if np.isfinite(p[i]) else gap + 1
            if 0 < gap <= 6:
                p[i] = p[i - 1]
        p = p[-181:]; r = np.clip(p[1:] / p[:-1] - 1, -.9, 3); r = r[np.isfinite(r)]; return float(r.std(ddof=1)) if len(r) >= 36 and r.std() > 0 else None


def market(a, b, k=MID):
    """Equal-weighted return from snapshot a to b over the coins with enough volume at a."""
    r = np.clip(b[:, MID] / a[:, MID] - 1, -.9, 3); ok = (np.nan_to_num(a[:, VLM]) >= FLOOR) & np.isfinite(r); return float(r[ok].mean()), ok


class Net:
    """The frozen news net in numpy: 768 -> 24 -> 24 -> 1, GELU, 5 seeds averaged, standardised by its validation scores."""
    def __init__(self, path):
        z = np.load(path); self.z = {k: z[k] for k in z.files}

    def __call__(self, e):
        z = self.z; x = (np.atleast_2d(e).astype(float) - z["mu"]) / z["sd"]; g = lambda v: v * .5 * (1 + np.vectorize(math.erf)(v / 2 ** .5)); p = 0
        for s in range(int(z["seeds"])):
            h = g(x.astype(np.float32) @ z[f"w1_{s}"].T + z[f"b1_{s}"]); h = g(h @ z[f"w2_{s}"].T + z[f"b2_{s}"]); p = p + (h @ z[f"w3_{s}"].T + z[f"b3_{s}"])[:, 0]
        return (p / int(z["seeds"]) - z["m"]) / z["s"]


class Scorer:
    def __init__(self, model_dir):
        self.d = model_dir; self.net = Net(f"{model_dir}/net.npz"); self.tk = None

    def embed(self, text):
        if self.tk is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            self.tk = Tokenizer.from_file(f"{self.d}/tokenizer.json"); self.tk.enable_truncation(128); so = ort.SessionOptions(); so.intra_op_num_threads = 2
            self.s = ort.InferenceSession(f"{self.d}/model.onnx", so, providers=["CPUExecutionProvider"]); self.need = {i.name for i in self.s.get_inputs()}
        e = self.tk.encode(text); ids = np.array([e.ids]); m = np.array([e.attention_mask])
        v = self.s.run(None, {a: b for a, b in {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)}.items() if a in self.need})[0][:, 0][0]; return v / np.linalg.norm(v)

    def __call__(self, text):
        return float(self.net(self.embed(text))[0])


def read_post(p, uni):
    """A raw collector line -> (coins, headline key, text) or the reason it is dropped."""
    from embed import mask
    from textsrc import coins_in
    full = ((p.get("title") or "") + "\n" + (p.get("text") or "")).strip(); coins = coins_in(full, p["source"].split(":")[0], uni)
    if not 1 <= len(coins) <= 5:
        return "no coin" if not coins else "more than 5 coins"
    if coins == ["BTC"]:
        return "BTC only"
    if KOREAN.search(full):
        return "Korean"
    if len(mask(full[:1200], coins, False)) < 20:
        return "too short"
    return coins, mask(full.split("\n")[0][:240], coins).lower() + "|" + ",".join(sorted(coins)), full


class Engine:
    """State in DIR: state.json (pending posts, headlines, positions), posts.jsonl (one line per post and coin), decisions.jsonl, ledger.csv."""
    LEDGER = ["time", "gross", "hedge", "funding", "cost", "net", "net_test_costs", "net_btc_hedge", "size", "coins"]

    def __init__(self, d, snaps, closes, score, adv, universe, log=print):
        self.d, self.s, self.c, self.score, self.adv, self.uni, self.log = d, snaps, closes, score, adv, universe, log; p = f"{d}/state.json"
        self.st = json.load(open(p)) if os.path.exists(p) else {"pending": [], "heads": {}, "traded": [], "pos": {}, "close": None, "btc": 0.0, "start": None}

    def save(self):
        dump(f"{self.d}/state.json", self.st)

    # ------------------------------------------------------------ posts
    def take(self, p):
        """A post as first seen; it is judged once its third minute has passed."""
        self.st["pending"].append({k: p.get(k) for k in ("source", "id", "published_ms", "first_seen_ms", "title", "text", "edited")})

    def judge(self, now):
        self.tag = getattr(self, "tag", None); due = [p for p in self.st["pending"] if ceil_min(p["published_ms"]) + 3 <= now]; due.sort(key=lambda p: p["published_ms"])
        for p in due:
            t0 = ceil_min(p["published_ms"]); a, ta = self.s.near(t0 - 5, (-1, 1, -2), now); b, tb = self.s.near(t0 + 3, (1, -1, 2), now)
            if b is None and now < t0 + 8:                                # give a late snapshot a few minutes
                continue
            self.st["pending"].remove(p); base = {"source": p["source"], "id": p["id"], "published_ms": p["published_ms"], "seen_ms": p["first_seen_ms"], "judged": now, "uni": self.tag}; x = read_post(p, self.uni)
            if p["first_seen_ms"] - p["published_ms"] > 3_600_000 and not isinstance(x, str):
                x = "seen too late"
            if isinstance(x, str):
                add_line(f"{self.d}/posts.jsonl", base | {"drop": x}); continue
            coins, head, full = x; last = self.st["heads"].get(head); self.st["heads"][head] = max(p["published_ms"], last or 0)
            if last is not None and p["published_ms"] - last < 86_400_000:
                add_line(f"{self.d}/posts.jsonl", base | {"drop": "repeat"}); continue
            for c in coins:
                if c != "BTC":
                    self.judge_coin(base | {"coin": c, "coins": coins, "prices_at": [ta, tb]}, p, full, a, b)
        cut = now * 60_000 - 2 * 86_400_000; self.st["heads"] = {h: t for h, t in self.st["heads"].items() if t > cut}

    def judge_coin(self, o, p, full, a, b):
        from embed import mask_for
        c = o["coin"]; k = self.s.col.get(c); vol = self.c.vol(c, p["published_ms"] // 60_000)
        if k is None or a is None or b is None or not (np.isfinite(a[k, MID]) and np.isfinite(b[k, MID])) or vol is None:
            add_line(f"{self.d}/posts.jsonl", o | {"drop": "not on Hyperliquid" if k is None or (a is not None and not np.isfinite(a[k, MID])) else "no price or volatility"}); return
        o["vol"] = vol; o["jump"] = (b[k, MID] / a[k, MID] - 1 - market(a, b)[0]) / (vol * (8 / 240) ** .5); o["text"] = mask_for(full[:1200], o["coins"], c); o["score"] = self.score(o["text"])
        if abs(o["jump"]) >= JUMP:
            o["adv"] = self.adv(c, p)
            if o["adv"] is None:
                o["drop"] = "Binance volume unknown"
            elif o["adv"] < FLOOR:
                o["drop"] = "too little volume"
            else:
                T = -(-(p["published_ms"] + 180_000) // (H4 * 60_000)) * H4; T = max(T, self.st["close"] + H4) if self.st["close"] is not None else T
                o["entry"] = T; self.st["traded"].append({"coin": c, "z": float(np.clip(o["score"], -2, 2)), "entry": T})
        add_line(f"{self.d}/posts.jsonl", o)

    # ------------------------------------------------------------ 4-hour closes
    def close_due(self, now):
        """The close to decide now: the latest one, one minute after it, unless it is decided or more than 30 minutes old."""
        T = (now - 1) // H4 * H4; return T if (self.st["close"] is None or T > self.st["close"]) and now - T <= 30 else None

    def decide(self, T, now):
        st = self.st; a, ta = self.s.near(T, (1, -1, 2, 3, -2), now); q, tq = self.s.near(T + 1, (1, 2, 3, 4, 5), now)
        if a is None or q is None:
            return False
        s = self.s; self.c.add(T, {c: float(f"{a[i, MID]:.8g}") for c, i in s.col.items() if np.isfinite(a[i, MID])})
        st["traded"] = [x for x in st["traded"] if x["entry"] + HOLD > T]; live = {}
        for x in st["traded"]:
            if x["entry"] <= T:
                live.setdefault(x["coin"], []).append(x["z"])
        new = {}
        for c, z in live.items():
            v = self.c.vol(c, T)
            if v and np.isfinite(a[s.col[c], MID]):
                new[c] = SCALE * float(np.mean(z)) * min(.01 / v, CAP)
        old = st["pos"]; P0 = st["close"]; row = dict.fromkeys(self.LEDGER[1:], 0.0); ret = {}
        if P0 is not None and old:
            h, _ = s.near(P0, (1, -1, 2, 3, -2), now); m, el = market(h, a); net = sum(old.values()); btc = a[s.col["BTC"], MID] / h[s.col["BTC"], MID] - 1; fund = np.zeros(NC)
            for t in range(P0 + 60, T + 1, 60):
                f, _ = s.near(t - 1, (-1, -2, 1), now)
                if f is not None:
                    fund += np.nan_to_num(f[:, FUND])
            for c, w in old.items():
                i = s.col[c]; ret[c] = a[i, MID] / h[i, MID] - 1 if np.isfinite(a[i, MID]) and np.isfinite(h[i, MID]) else 0.0; row["gross"] += w * ret[c]; row["funding"] -= w * fund[i]
            row["hedge"] = -net * m; row["funding"] += net * float(fund[el].mean()); btc_leg = -net * btc + net * fund[s.col["BTC"]] - (row["hedge"] + net * float(fund[el].mean()))
        else:
            m = btc = btc_leg = 0.0
        slip = test = fee = 0.0; fills = {}
        for c in sorted(set(old) | set(new)):
            i = s.col[c]; d = new.get(c, 0.0) - old.get(c, 0.0) * (1 + ret.get(c, 0.0))
            if abs(d) < 1e-12:
                continue
            px = q[i, ASK if d > 0 else BID]; px = px if np.isfinite(px) else q[i, MID]; ref = a[i, MID]; ok = np.isfinite(px) and np.isfinite(ref)
            half = (a[i, ASK] / a[i, BID] - 1) / 2; slip += d * (px / ref - 1) if ok else abs(d) * 25e-4; test += abs(d) * (min(half, .02) if np.isfinite(half) else 25e-4); fee += abs(d) * FEE; fills[c] = [round(d, 8), float(px) if ok else None]
        n0, n1 = sum(old.values()), sum(new.values()); hf = HEDGE_FEE * abs(n1 - n0 * (1 + m)); row["cost"] = -(fee + slip + hf); pnl = row["gross"] + row["hedge"] + row["funding"]
        row["net"] = pnl + row["cost"]; row["net_test_costs"] = pnl - fee - test - hf; row["net_btc_hedge"] = pnl + btc_leg - fee - slip - HEDGE_FEE * abs(n1 - n0 * (1 + btc)); row["size"] = sum(map(abs, new.values())); row["coins"] = len(new)
        add_line(f"{self.d}/decisions.jsonl", {"T": T, "decided": now, "prices_at": [ta, tq], "pos": new, "fills": fills}); f = f"{self.d}/ledger.csv"; fresh = not os.path.exists(f)
        with open(f, "a", newline="") as h_:
            w = csv.writer(h_); fresh and w.writerow(self.LEDGER); w.writerow([str(np.datetime64(T, "m")).replace("T", " ")] + [f"{row[k]:.10g}" for k in self.LEDGER[1:]])
        st["pos"], st["close"] = new, T; return True

    def tick(self, now):
        self.judge(now); T = self.close_due(now)
        if T is not None:
            self.decide(T, now)
