"""Account cohorts by rule: the council defines groups of Hyperliquid accounts, the replay tracks each group's position.

A cohort is a rule over account statistics, re-applied every day at 00:00 UTC to what was known before that day, so
membership is causal: "the 20 accounts with the best 24-hour mark-out among those trading over $1M a day" names
different accounts as the months pass, and never uses a later result to pick them. (A fixed list of addresses chosen
with hindsight is not offered: its development results would be meaningless.)

Statistics of an account (half-life 60 days where it says "weighted"):
  pnl60      weighted realised profit, USD            pnl_all    realised profit since first seen, USD
  vol60      weighted daily traded notional, USD      taker      share of that notional that took liquidity (0..1)
  edge       pnl60 / vol60, in basis points           win        weighted share of active days with a realised profit
  mark       weighted 24-hour mark-out, USD: what its trades of a day were worth a day later (bought before a rise > 0)
  mark_edge  mark per traded notional, basis points   liq60      weighted notional of its own positions liquidated, USD
  gross      value of its open positions now, USD     n_pos      number of open positions
  long_share long value / gross (0..1)                conc       largest position / gross (0..1)
  upnl       unrealised profit of its open positions / gross (entry prices as reconstructed)
  age        days since first seen                    idle       days since its last trade

A cohort: {"name": "<a-z0-9_>", "where": "<condition over the statistics, optional>",
           "top": {"by": "<statistic>", "n": <1..5000>} or "bottom": {...} (optional: the n highest / lowest among those passing "where")}

Tables, at every 4-hour boundary (instrument = Hyperliquid perp):
ext:hl_cnet   (snapshot)  <name> = (cohort longs - cohort shorts) / (all longs + all shorts) in the coin
ext:hl_cflow  (interval)  <name> = change of the cohort's net position over the 4 hours / the coin's open interest at their start
Usage: cohorts.py DAYS_DIR STORE COHORTS.json [--directory YYYYMMDD OUT.json] [--to YYYYMMDD] [--dry]"""
from __future__ import annotations
import ast, bisect, glob, json, os, re, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B

H_NS = 3600 * 10**9; D_NS = 24 * H_NS; STEP = 4 * H_NS
STATS = ("pnl60", "pnl_all", "vol60", "taker", "edge", "win", "mark", "mark_edge", "liq60", "gross", "n_pos", "long_share", "conc", "upnl", "age", "idle")
MAX_COHORTS = 48
DECAY = 0.5 ** (1.0 / 60.0)
TABLES = {"hl_cnet": ("snapshot", "Hyperliquid account cohorts defined by the council: each cohort's net position as a share of the coin's open interest, every 4 hours", 5.0),
          "hl_cflow": ("interval", "Hyperliquid account cohorts: change in each cohort's net position over 4 hours, as a share of the coin's open interest", None)}
_OK = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
       ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Name, ast.Load, ast.Constant)


def parse_rule(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or len(expr) > 400:
        raise ValueError("a condition is a short text")
    tree = ast.parse(expr.strip(), mode="eval")
    for n in ast.walk(tree):
        if not isinstance(n, _OK):
            raise ValueError(f"not allowed in a condition: {type(n).__name__} (use comparisons, and/or/not, + - * /, numbers and statistics)")
        if isinstance(n, ast.Name) and n.id not in STATS:
            raise ValueError(f"unknown statistic {n.id!r}; the statistics are: {', '.join(STATS)}")
        if isinstance(n, ast.Constant) and (isinstance(n.value, bool) or not isinstance(n.value, (int, float))):
            raise ValueError("only numbers are allowed as constants")
    return tree


def eval_rule(node, env: dict):
    if isinstance(node, ast.Expression):
        return eval_rule(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = eval_rule(node.operand, env)
        return ~np.asarray(v, bool) if isinstance(node.op, ast.Not) else -v
    if isinstance(node, ast.BoolOp):
        vs = [np.asarray(eval_rule(v, env), bool) for v in node.values]; out = vs[0]
        for v in vs[1:]:
            out = (out & v) if isinstance(node.op, ast.And) else (out | v)
        return out
    if isinstance(node, ast.BinOp):
        a, b = eval_rule(node.left, env), eval_rule(node.right, env)
        with np.errstate(invalid="ignore", divide="ignore"):
            return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b if isinstance(node.op, ast.Mult) else a / b
    if isinstance(node, ast.Compare):
        left = eval_rule(node.left, env); out = None
        for op, c in zip(node.ops, node.comparators):
            right = eval_rule(c, env)
            with np.errstate(invalid="ignore"):
                r = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}[type(op)](left, right)
            out = r if out is None else out & r; left = right
        return out
    raise ValueError("bad condition")


def check_cohort(c, taken=()) -> str | None:
    if not isinstance(c, dict):
        return "a cohort is an object"
    n = c.get("name")
    if not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,23}", n):
        return "\"name\": 3 to 24 lower-case letters, digits and underscores, starting with a letter"
    if n in taken:
        return f"the name {n!r} is taken"
    if c.get("where") is None and not c.get("top") and not c.get("bottom"):
        return f"{n}: give \"where\", \"top\" or \"bottom\""
    if c.get("top") and c.get("bottom"):
        return f"{n}: \"top\" or \"bottom\", not both"
    if c.get("where") is not None:
        try:
            parse_rule(c["where"])
        except (ValueError, SyntaxError) as e:
            return f"{n}: {str(e)[:200]}"
    for k in ("top", "bottom"):
        t = c.get(k)
        if t is not None and (not isinstance(t, dict) or t.get("by") not in STATS or not isinstance(t.get("n"), int) or isinstance(t.get("n"), bool) or not 1 <= t["n"] <= 5000):
            return f"{n}: \"{k}\" is {{\"by\": <statistic>, \"n\": 1..5000}}"
    return None


class CState(B.State):
    def __init__(self, k: int):
        super().__init__()
        u = len(self.score); self.k = k
        for a in ("pnl_all", "mark", "mvol", "wins", "days", "liq", "day_liq", "day_mark", "day_mvol"):
            setattr(self, a, np.zeros(u))
        self.last = np.zeros(u, np.int64)
        self.member = np.zeros((k, u), bool); self.gL = np.zeros((k, B.MAXC)); self.gS = np.zeros((k, B.MAXC))

    def _grow_users(self, n):
        if n <= len(self.score):
            return
        m = max(n, 2 * len(self.score))
        for a in ("score", "vol", "tvol", "day_pnl", "day_vol", "day_tvol", "pnl_all", "mark", "mvol", "wins", "days", "liq", "day_liq", "day_mark", "day_mvol"):
            x = getattr(self, a); b = np.zeros(m); b[:len(x)] = x; setattr(self, a, b)
        for a, fill in (("first", np.iinfo(np.int64).max), ("last", 0)):
            x = getattr(self, a); b = np.full(m, fill, np.int64); b[:len(x)] = x; setattr(self, a, b)
        mm = np.zeros((self.k, m), bool); mm[:, :self.member.shape[1]] = self.member; self.member = mm


def roll_day(st: CState):
    """Yesterday's sums into the weighted statistics."""
    nu = len(st.users); act = st.day_vol[:nu] > 0
    st.score[:nu] = st.score[:nu] * DECAY + st.day_pnl[:nu]; st.pnl_all[:nu] += st.day_pnl[:nu]
    st.vol[:nu] = st.vol[:nu] * DECAY + st.day_vol[:nu]; st.tvol[:nu] = st.tvol[:nu] * DECAY + st.day_tvol[:nu]
    st.liq[:nu] = st.liq[:nu] * DECAY + st.day_liq[:nu]
    st.mark[:nu] = st.mark[:nu] * DECAY + st.day_mark[:nu]; st.mvol[:nu] = st.mvol[:nu] * DECAY + st.day_mvol[:nu]
    st.wins[:nu] = st.wins[:nu] * DECAY + (act & (st.day_pnl[:nu] > 0)); st.days[:nu] = st.days[:nu] * DECAY + act
    for a in ("day_pnl", "day_vol", "day_tvol", "day_liq", "day_mark", "day_mvol"):
        getattr(st, a)[:nu] = 0.0


def stats(st: CState, day_ns: int) -> dict:
    nu = len(st.users); ns = st.ns; uid = st.s_uid[:ns]; p = st.pos[:ns]; px = np.nan_to_num(st.px[st.s_cid[:ns]])
    val = np.abs(p) * px
    gross = np.bincount(uid, weights=val, minlength=nu)[:nu]; lng = np.bincount(uid, weights=np.where(p > 0, val, 0.0), minlength=nu)[:nu]
    npos = np.bincount(uid, weights=(p != 0).astype(float), minlength=nu)[:nu]
    big = np.zeros(nu); np.maximum.at(big, uid, val)
    un = np.bincount(uid, weights=np.where(np.isfinite(st.entry[:ns]) & (p != 0), p * (px - np.nan_to_num(st.entry[:ns])), 0.0), minlength=nu)[:nu]
    vol = st.vol[:nu]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = {"pnl60": st.score[:nu].copy(), "pnl_all": st.pnl_all[:nu].copy(), "vol60": vol * (1 - DECAY),          # the weighted mean per day
             "taker": np.where(vol > 0, st.tvol[:nu] / vol, np.nan), "edge": np.where(vol > 0, st.score[:nu] / vol * 1e4, np.nan),
             "win": np.where(st.days[:nu] > 0, st.wins[:nu] / st.days[:nu], np.nan), "mark": np.where(st.mvol[:nu] > 0, st.mark[:nu], np.nan),
             "mark_edge": np.where(st.mvol[:nu] > 0, st.mark[:nu] / st.mvol[:nu] * 1e4, np.nan), "liq60": st.liq[:nu].copy(),
             "gross": gross, "n_pos": npos, "long_share": np.where(gross > 0, lng / gross, np.nan), "conc": np.where(gross > 0, big / gross, np.nan),
             "upnl": np.where(gross > 0, un / gross, np.nan),
             "age": np.where(st.first[:nu] < day_ns, (day_ns - st.first[:nu]) / D_NS, 0.0), "idle": np.where(st.last[:nu] > 0, (day_ns - st.last[:nu]) / D_NS, np.inf)}
    s["_known"] = (st.first[:nu] < day_ns) & ((vol > 0) | (gross > 0))
    return s


def membership(cohorts: list[dict], rules: list, s: dict) -> np.ndarray:
    nu = len(s["gross"]); m = np.zeros((len(cohorts), nu), bool)
    for i, (c, r) in enumerate(zip(cohorts, rules)):
        ok = s["_known"].copy()
        if r is not None:
            ok &= np.asarray(eval_rule(r, s), bool)
        t = c.get("top") or c.get("bottom")
        if t:
            v = np.where(ok & np.isfinite(s[t["by"]]), s[t["by"]], np.nan)
            idx = np.flatnonzero(np.isfinite(v))
            if len(idx) > t["n"]:
                o = np.argpartition(-v[idx] if c.get("top") else v[idx], t["n"] - 1)[:t["n"]]; idx = idx[o]
            ok = np.zeros(nu, bool); ok[idx] = True
        m[i] = ok
    return m


def directory(st: CState, s: dict, top: int = 12) -> dict:
    live = s["_known"] & (s["idle"] <= 60)
    out = {"accounts_seen": int(s["_known"].sum()), "active_last_60_days": int(live.sum()), "with_open_positions": int((s["gross"] > 0).sum()), "quantiles": {}, "leaders": {}}
    for k in STATS:
        v = s[k][live & np.isfinite(s[k])]
        if len(v):
            out["quantiles"][k] = {str(q): float(f"{np.quantile(v, q / 100):.4g}") for q in (1, 10, 50, 90, 99, 99.9)}
    names = sorted(st.users, key=st.users.get)
    row = lambda i: {"id": names[i][:10], **{k: float(f"{s[k][i]:.4g}") for k in ("vol60", "pnl60", "taker", "mark_edge", "gross", "n_pos", "age") if np.isfinite(s[k][i])}}
    for k in ("vol60", "pnl60", "gross", "mark"):
        v = np.where(live, s[k], -np.inf); out["leaders"][k] = [row(int(i)) for i in np.argsort(-v)[:top]]
    out["leaders"]["pnl60_worst"] = [row(int(i)) for i in np.argsort(np.where(live, s["pnl60"], np.inf))[:top]]
    return out


def run(days_dir: str, store_root: str | None, cohorts: list[dict], to="99999999", dry=False, log=print, sink: dict | None = None,
        directory_at: str | None = None, directory_out: str | None = None) -> dict:
    from bt.data.importers import hl_id
    taken = set()
    for c in cohorts:
        err = check_cohort(c, taken)
        if err:
            raise ValueError(err)
        taken.add(c["name"])
    if len(cohorts) > MAX_COHORTS:
        raise ValueError(f"at most {MAX_COHORTS} cohorts a pass")
    K = len(cohorts); names = [c["name"] for c in cohorts]; rules = [parse_rule(c["where"]) if c.get("where") is not None else None for c in cohorts]
    st = CState(K); store = None
    if store_root and not dry and K:
        from bt.data.store import Store
        store = Store(store_root); os.makedirs(os.path.join(store.root, "meta"), exist_ok=True)
        for t, (kind, desc, age) in TABLES.items():
            p = os.path.join(store.root, "meta", f"ext_{t}.json"); old = json.load(open(p)) if os.path.exists(p) else {}
            clash = set(names) & set(old.get("fields", []))
            if clash:
                raise ValueError(f"cohort names already built: {sorted(clash)} (a name is defined once)")
            m = {"description": desc, "kind": kind, "key": "instrument", "venue": "hyperliquid", "fields": list(old.get("fields", [])) + names, "point_in_time": True,
                 "license": "Hyperliquid public node archive", "draft": "built-in (research/hl_accounts/cohorts.py)", "cohorts": {**old.get("cohorts", {}), **{c["name"]: c for c in cohorts}}}
            if age:
                m["max_age_hours"] = age
            json.dump(m, open(p, "w"), indent=1)
    files = sorted(f for f in glob.glob(os.path.join(days_dir, "*.parquet")) if os.path.basename(f)[:8] < to)
    buf = {t: [] for t in TABLES}; tot = {t: 0 for t in TABLES}; sizes = np.zeros(K); nsz = 0
    px_t: list[int] = []; px_v: list[np.ndarray] = []; held = []           # hourly prices; the last days' rows awaiting their mark-out
    coins: list[str] = []; carry = None; acc = np.zeros((K, B.MAXC)); oi0 = np.zeros(B.MAXC); dir_done = None

    def flush(final=False):
        for t in TABLES:
            if buf[t] and (final or sum(len(x) for x in buf[t]) > 2_000_000):
                df = pd.concat(buf[t], ignore_index=True); buf[t] = []; tot[t] += len(df)
                if store is not None:
                    store.write(f"ext_{t}", "ext", None, df)
                if sink is not None:
                    sink.setdefault(t, []).append(df)

    def emit(T: int):
        nonlocal acc, oi0
        nc = len(coins)
        if not nc or not K:
            return
        ins = np.array([hl_id(c) for c in coins], dtype=object); oi = st.L[:nc] + st.S[:nc]; ok = oi > 0
        pn, pf = [], []
        for k, nm in enumerate(names):
            v = np.where(ok, (st.gL[k, :nc] - st.gS[k, :nc]) / np.where(ok, oi, 1.0), np.nan); m = np.isfinite(v)
            if m.any():
                pn.append(pd.DataFrame({"time": T, "instrument": ins[m], "field": nm, "value": v[m], "avail_time": T}))
            f = np.where(oi0[:nc] > 0, acc[k, :nc] / np.where(oi0[:nc] > 0, oi0[:nc], 1.0), 0.0); m = f != 0
            if m.any():
                pf.append(pd.DataFrame({"time": T, "instrument": ins[m], "field": nm, "value": f[m], "avail_time": T}))
        if pn:
            buf["hl_cnet"].append(pd.concat(pn, ignore_index=True))
        if pf:
            buf["hl_cflow"].append(pd.concat(pf, ignore_index=True))
        acc = np.zeros((K, B.MAXC)); oi0 = (st.L + st.S).copy()

    def price_at(t: int):
        i = bisect.bisect_right(px_t, t) - 1
        return px_v[i] if i >= 0 else None
    for fi, f in enumerate(files):
        t0 = time.time(); day = os.path.basename(f)[:8]; day_ns = int(pd.Timestamp(day, tz="UTC").value)
        d = pd.read_parquet(f, columns=["user", "coin", "hour", "pos0", "pos1", "t1", "notional", "taker", "pnl", "liq", "px"])
        d = d[~d["coin"].astype(str).str.startswith("#")]
        if carry is not None:
            d = pd.concat([carry, d], ignore_index=True)
        d["hour_ns"] = d["hour"].astype(np.int64) * 10**6
        carry = d[d["hour_ns"] > day_ns + D_NS].drop(columns="hour_ns"); d = d[d["hour_ns"] <= day_ns + D_NS]
        d = d.sort_values(["hour_ns", "t1"], kind="stable").drop_duplicates(["user", "coin", "hour_ns"], keep="last")
        ucat = d["user"].astype("category"); ccat = d["coin"].astype("category")
        umap = st.ids(list(ucat.cat.categories), st.users); cmap = st.ids(list(ccat.cat.categories), st.coins)
        coins = sorted(st.coins, key=st.coins.get); st._grow_users(len(st.users))
        d["uid"] = umap[ucat.cat.codes.to_numpy()]; d["cid"] = cmap[ccat.cat.codes.to_numpy()]
        fresh = d.groupby("uid")["hour_ns"].min(); u = fresh.index.to_numpy(); st.first[u] = np.minimum(st.first[u], fresh.to_numpy() - H_NS)
        d["slot"] = st.slots(d["uid"].to_numpy(), d["cid"].to_numpy())
        # ---- 00:00: mark-outs that are now a day old, the statistics, the cohorts
        keep = []
        for hd in held:
            due = hd[hd["hour_ns"] + D_NS <= day_ns]
            if len(due):
                for T, g in due.groupby("hour_ns"):
                    p0, p1 = price_at(int(T)), price_at(int(T) + D_NS)
                    if p0 is None or p1 is None:
                        continue
                    c = g["cid"].to_numpy(); a, b = p0[c], p1[c]; okp = np.isfinite(a) & np.isfinite(b) & (a > 0)
                    dp = (g["pos1"] - g["pos0"]).to_numpy()
                    nu = len(st.users)
                    st.day_mark[:nu] += np.bincount(g["uid"].to_numpy()[okp], weights=(dp * (b - a))[okp], minlength=nu)[:nu]
                    st.day_mvol[:nu] += np.bincount(g["uid"].to_numpy()[okp], weights=(np.abs(dp) * a)[okp], minlength=nu)[:nu]
            rest = hd[hd["hour_ns"] + D_NS > day_ns]
            if len(rest):
                keep.append(rest)
        held = keep
        roll_day(st)
        s = stats(st, day_ns)
        if K:
            m = membership(cohorts, rules, s); nu = m.shape[1]; st.member[:, :nu] = m; st.member[:, nu:] = False
            ns = st.ns; p = st.pos[:ns]; uid = st.s_uid[:ns]; cid = st.s_cid[:ns]; l, sh = np.maximum(p, 0), np.maximum(-p, 0)
            for k in range(K):
                mk = m[k, uid]
                st.gL[k] = np.bincount(cid[mk], weights=l[mk], minlength=B.MAXC); st.gS[k] = np.bincount(cid[mk], weights=sh[mk], minlength=B.MAXC)
            sizes += m.sum(1); nsz += 1
        if directory_at and dir_done is None and day >= directory_at:
            dir_done = directory(st, s)
            if directory_out:
                json.dump({"as_of": day, **dir_done}, open(directory_out, "w"), indent=1)
        # ---- the day's hours
        by = {int(T): h for T, h in d.groupby("hour_ns", sort=True)}
        nu = len(st.users)
        for hr in range(1, 25):
            T = day_ns + hr * H_NS; h = by.get(T)
            if h is not None:
                uid = h["uid"].to_numpy(); cid = h["cid"].to_numpy(); sl = h["slot"].to_numpy()
                start = h["pos0"].to_numpy(); new = h["pos1"].to_numpy(); px = h["px"].to_numpy(float)
                old = st.pos[sl]; e_old = st.entry[sl]
                seen = np.abs(old - start) <= 1e-9 * np.maximum(1.0, np.abs(start)) + 1e-12
                e0 = np.where(seen, e_old, px); same = (np.sign(new) == np.sign(start)) & (start != 0); grow = same & (np.abs(new) > np.abs(start))
                e1 = np.where(new == 0, np.nan, np.where(~same, px, np.where(grow, (np.abs(start) * e0 + (np.abs(new) - np.abs(start)) * px) / np.where(new != 0, np.abs(new), 1.0), e0)))
                e1 = np.where(same & ~np.isfinite(e1), px, e1)
                l0, s0, l1, s1 = np.maximum(old, 0), np.maximum(-old, 0), np.maximum(new, 0), np.maximum(-new, 0)
                np.add.at(st.L, cid, l1 - l0); np.add.at(st.S, cid, s1 - s0)
                for k in range(K):
                    mk = st.member[k, uid]
                    if mk.any():
                        np.add.at(st.gL[k], cid[mk], (l1 - l0)[mk]); np.add.at(st.gS[k], cid[mk], (s1 - s0)[mk])
                        np.add.at(acc[k], cid[mk], (new - old)[mk])
                st.pos[sl] = new; st.entry[sl] = e1
                st.day_pnl[:nu] += np.bincount(uid, weights=h["pnl"].to_numpy(float), minlength=nu)[:nu]
                st.day_vol[:nu] += np.bincount(uid, weights=h["notional"].to_numpy(float), minlength=nu)[:nu]
                st.day_tvol[:nu] += np.bincount(uid, weights=h["taker"].to_numpy(float), minlength=nu)[:nu]
                st.day_liq[:nu] += np.bincount(uid, weights=h["liq"].to_numpy(float), minlength=nu)[:nu]
                st.last[uid] = T
                w = np.bincount(cid, weights=np.nan_to_num(px) * np.maximum(h["notional"].to_numpy(float), 1e-9), minlength=B.MAXC)
                ww = np.bincount(cid, weights=np.where(np.isfinite(px), np.maximum(h["notional"].to_numpy(float), 1e-9), 0.0), minlength=B.MAXC)
                st.px = np.where(ww > 0, w / np.where(ww > 0, ww, 1.0), st.px)
            px_t.append(T); px_v.append(st.px.copy())
            if T % STEP == 0:
                emit(T)
        held.append(d[["uid", "cid", "hour_ns", "pos0", "pos1"]])
        if len(px_t) > 24 * 5:                                                # prices older than the mark-out needs
            cut = len(px_t) - 24 * 4; del px_t[:cut]; del px_v[:cut]
        flush()
        if fi % 20 == 0 or fi == len(files) - 1:
            log(f"{time.strftime('%H:%M:%S')} {day}: {len(d)} rows, {len(st.users)} accounts, {time.time() - t0:.1f}s")
            sys.stdout.flush()
    flush(True)
    return {"days": len(files), "rows": tot, "accounts": len(st.users), "cohorts": {n: round(float(z / max(1, nsz)), 1) for n, z in zip(names, sizes)}, "directory": dir_done}


if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    if "--directory" in a:
        i = a.index("--directory"); kw["directory_at"], kw["directory_out"] = a[i + 1], a[i + 2]; del a[i:i + 3]
    if "--to" in a:
        i = a.index("--to"); kw["to"] = a[i + 1]; del a[i:i + 2]
    if "--dry" in a:
        a.remove("--dry"); kw["dry"] = True
    cs = json.load(open(a[2])) if len(a) > 2 and a[2] != "-" else []
    cs = cs["cohorts"] if isinstance(cs, dict) else cs
    r = run(a[0], a[1] if a[1] != "-" else None, cs, **kw)
    print(json.dumps({k: v for k, v in r.items() if k != "directory"}, default=str))
