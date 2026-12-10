"""Account-level positioning features from the account x coin x hour rows (download.py), as external tables.

Positions are carried account by account, hour by hour, in time order. Each day at 00:00 UTC the accounts are sorted
into groups using only what was known before that day:

  smart   the 200 accounts with the highest realised profit (exponentially weighted, 60-day half-life), if positive
  dumb    the 200 with the largest realised loss, if negative
  whale   the 100 largest by the value of their open positions
  small   accounts holding under $10,000 of positions
  maker   among the 300 most active accounts (weighted notional), those taking liquidity on under a quarter of it
  new     accounts first seen in the last 7 days

Tables (instrument = Hyperliquid perp; a row at hour end T is known at T):

ext:hl_acct   (snapshot, hourly) the state after the hour
  net_<group>   (group longs - group shorts) / (all longs + all shorts): the group's net position as a share of the coin's open interest
  basis_long    (price - average entry of open longs) / price: > 0 longs in profit, < 0 longs underwater
  basis_short   (average entry of open shorts - price) / price: > 0 shorts in profit
  heads         log((long holders + 1) / (short holders + 1)): the crowd by headcount
  size_tilt     log(average long size / average short size): big accounts vs the crowd
  oi_seen       the long open interest (in coins) of the accounts seen so far: against the reported open interest, the coverage
ext:hl_aflow  (interval, additive) each hour's change
  flow_<group>  change in the group's net position / the coin's open interest at the hour's start
ext:hl_conc   (snapshot, daily) concentration at 00:00 UTC
  top10_long, top10_short   share of long / short open interest held by the 10 largest holders
  holders   log(number of accounts with a position)

Accounts that hold a position without trading are invisible until their first fill in the archive (25 May 2025 on), so
the first weeks undercount open interest; coverage.py measures how much of the reported open interest is reconstructed.
Usage: build.py DAYS_DIR STORE [--from YYYYMMDD] [--to YYYYMMDD] [--dry]"""
from __future__ import annotations
import glob, json, os, sys, time
import numpy as np, pandas as pd

H_NS = 3600 * 10**9
GROUPS = ("smart", "dumb", "whale", "small", "maker", "new")
HALF_LIFE = 60.0; N_SMART = 200; N_WHALE = 100; SMALL_USD = 1e4; N_ACTIVE = 300; MAKER_TAKER = 0.25; NEW_DAYS = 7
TABLES = {"hl_acct": ("snapshot", [f"net_{g}" for g in GROUPS] + ["basis_long", "basis_short", "heads", "size_tilt", "oi_seen"],
                      "Hyperliquid positioning reconstructed account by account from every fill: each group's net position as a share of open interest, the average entry of open longs and shorts against the price, and the crowd by headcount", 2.0),
          "hl_aflow": ("interval", [f"flow_{g}" for g in GROUPS], "Hyperliquid hourly change in each account group's net position, as a share of the coin's open interest", None),
          "hl_conc": ("snapshot", ["top10_long", "top10_short", "holders"], "Hyperliquid concentration at 00:00 UTC: share of long and short open interest held by the ten largest holders, and the number of holders", 26.0)}
MAXC = 1024


class State:
    def __init__(self):
        self.users = {}; self.coins = {}; self.slot = {}
        n = 1 << 20
        self.pos = np.zeros(n); self.entry = np.full(n, np.nan); self.s_uid = np.zeros(n, np.int64); self.s_cid = np.zeros(n, np.int64); self.ns = 0
        u = 1 << 18
        self.score = np.zeros(u); self.vol = np.zeros(u); self.tvol = np.zeros(u); self.first = np.full(u, np.iinfo(np.int64).max, np.int64)
        self.day_pnl = np.zeros(u); self.day_vol = np.zeros(u); self.day_tvol = np.zeros(u)
        self.member = np.zeros((len(GROUPS), u), bool)
        self.px = np.full(MAXC, np.nan); self.last_seen = np.zeros(MAXC, np.int64)
        self.L = np.zeros(MAXC); self.S = np.zeros(MAXC); self.cL = np.zeros(MAXC); self.cS = np.zeros(MAXC); self.nL = np.zeros(MAXC); self.nS = np.zeros(MAXC)
        self.gL = np.zeros((len(GROUPS), MAXC)); self.gS = np.zeros((len(GROUPS), MAXC))

    def _grow_users(self, n):
        if n <= len(self.score):
            return
        m = max(n, 2 * len(self.score))
        for k in ("score", "vol", "tvol", "day_pnl", "day_vol", "day_tvol"):
            a = getattr(self, k); b = np.zeros(m); b[:len(a)] = a; setattr(self, k, b)
        f = np.full(m, np.iinfo(np.int64).max, np.int64); f[:len(self.first)] = self.first; self.first = f
        mm = np.zeros((len(GROUPS), m), bool); mm[:, :self.member.shape[1]] = self.member; self.member = mm

    def _grow_slots(self, n):
        if n <= len(self.pos):
            return
        m = max(n, 2 * len(self.pos))
        for k, fill in (("pos", 0.0), ("entry", np.nan)):
            a = getattr(self, k); b = np.full(m, fill); b[:len(a)] = a; setattr(self, k, b)
        for k in ("s_uid", "s_cid"):
            a = getattr(self, k); b = np.zeros(m, np.int64); b[:len(a)] = a; setattr(self, k, b)

    def ids(self, values, table) -> np.ndarray:
        out = np.empty(len(values), np.int64)
        for i, v in enumerate(values):
            j = table.get(v)
            if j is None:
                j = table[v] = len(table)
            out[i] = j
        return out

    def slots(self, uid, cid) -> np.ndarray:
        keys = uid * MAXC + cid; out = np.empty(len(keys), np.int64)
        for i, k in enumerate(keys.tolist()):
            j = self.slot.get(k)
            if j is None:
                j = self.slot[k] = self.ns; self.ns += 1
                if self.ns > len(self.pos):
                    self._grow_slots(self.ns)
                self.s_uid[j] = uid[i]; self.s_cid[j] = cid[i]
            out[i] = j
        return out


def contrib(pos, entry):
    l = np.maximum(pos, 0.0); s = np.maximum(-pos, 0.0); e = np.nan_to_num(entry)
    return l, s, l * e, s * e, (pos > 0).astype(float), (pos < 0).astype(float)


def regroup(st: State, day_ns: int):
    """Groups from what was known before the day; group aggregates rebuilt from the full state."""
    nu = len(st.users); d = 0.5 ** (1.0 / HALF_LIFE)
    st.score[:nu] = st.score[:nu] * d + st.day_pnl[:nu]; st.vol[:nu] = st.vol[:nu] * d + st.day_vol[:nu]; st.tvol[:nu] = st.tvol[:nu] * d + st.day_tvol[:nu]
    st.day_pnl[:nu] = 0; st.day_vol[:nu] = 0; st.day_tvol[:nu] = 0
    m = np.zeros((len(GROUPS), nu), bool); sc = st.score[:nu]
    if nu:
        o = np.argsort(-sc)
        top = o[:N_SMART]; m[0, top[sc[top] > 0]] = True
        bot = o[::-1][:N_SMART]; m[1, bot[sc[bot] < 0]] = True
        ns = st.ns; px = np.nan_to_num(st.px[st.s_cid[:ns]])
        gross = np.bincount(st.s_uid[:ns], weights=np.abs(st.pos[:ns]) * px, minlength=nu)[:nu]
        w = np.argsort(-gross)[:N_WHALE]; m[2, w[gross[w] > 0]] = True
        m[3] = (gross > 0) & (gross < SMALL_USD)
        act = np.argsort(-st.vol[:nu])[:N_ACTIVE]; act = act[st.vol[act] > 0]
        m[4, act[st.tvol[act] < MAKER_TAKER * st.vol[act]]] = True
        m[5] = st.first[:nu] >= day_ns - NEW_DAYS * 86400 * 10**9
    st.member[:, :nu] = m
    ns = st.ns; p = st.pos[:ns]; uid = st.s_uid[:ns]; cid = st.s_cid[:ns]
    l, s = np.maximum(p, 0), np.maximum(-p, 0)
    for k in range(len(GROUPS)):
        mk = m[k, uid]
        st.gL[k] = np.bincount(cid[mk], weights=l[mk], minlength=MAXC); st.gS[k] = np.bincount(cid[mk], weights=s[mk], minlength=MAXC)
    conc = {}
    if ns:
        df = pd.DataFrame({"c": cid, "p": p})
        for side, sel, sign in (("long", df["p"] > 0, 1.0), ("short", df["p"] < 0, -1.0)):
            x = df[sel].assign(a=lambda z: sign * z["p"])
            tot = x.groupby("c")["a"].sum(); top10 = x.sort_values("a", ascending=False).groupby("c").head(10).groupby("c")["a"].sum()
            conc[f"top10_{side}"] = (top10 / tot).to_dict()
        conc["holders"] = np.log(df[df["p"] != 0].groupby("c").size()).to_dict()
    return conc


def apply_hour(st: State, h: pd.DataFrame) -> np.ndarray:
    """One hour's rows -> state updated; returns per-coin group flows (len(GROUPS), MAXC)."""
    uid = h["uid"].to_numpy(); cid = h["cid"].to_numpy(); s = h["slot"].to_numpy()
    start = h["pos0"].to_numpy(); new = h["pos1"].to_numpy(); px = h["px"].to_numpy(float)
    old = st.pos[s]; e_old = st.entry[s]
    seen = np.abs(old - start) <= 1e-9 * np.maximum(1.0, np.abs(start)) + 1e-12
    e0 = np.where(seen, e_old, px)                                            # a position first seen (or a gap): its entry is unknown, taken at this price
    same = (np.sign(new) == np.sign(start)) & (start != 0)
    grow = same & (np.abs(new) > np.abs(start))
    e1 = np.where(new == 0, np.nan, np.where(~same, px, np.where(grow, (np.abs(start) * e0 + (np.abs(new) - np.abs(start)) * px) / np.where(new != 0, np.abs(new), 1.0), e0)))
    e1 = np.where(same & ~np.isfinite(e1), px, e1)
    a0 = contrib(old, e_old); a1 = contrib(new, e1)
    flows = np.zeros((len(GROUPS), MAXC)); oi0 = st.L + st.S
    for arr, i in ((st.L, 0), (st.S, 1), (st.cL, 2), (st.cS, 3), (st.nL, 4), (st.nS, 5)):
        np.add.at(arr, cid, a1[i] - a0[i])
    for k in range(len(GROUPS)):
        mk = st.member[k, uid]
        if mk.any():
            np.add.at(st.gL[k], cid[mk], a1[0][mk] - a0[0][mk]); np.add.at(st.gS[k], cid[mk], a1[1][mk] - a0[1][mk])
            f = np.bincount(cid[mk], weights=(new - old)[mk], minlength=MAXC)
            flows[k] = np.where(oi0 > 0, f / np.where(oi0 > 0, oi0, 1.0), 0.0) * (oi0 > 0)
    st.pos[s] = new; st.entry[s] = e1
    st.day_pnl[:len(st.users)] += np.bincount(uid, weights=h["pnl"].to_numpy(float), minlength=len(st.users))[:len(st.users)]
    st.day_vol[:len(st.users)] += np.bincount(uid, weights=h["notional"].to_numpy(float), minlength=len(st.users))[:len(st.users)]
    st.day_tvol[:len(st.users)] += np.bincount(uid, weights=h["taker"].to_numpy(float), minlength=len(st.users))[:len(st.users)]
    w = h.groupby("cid").apply(lambda g: np.average(g["px"], weights=np.maximum(g["notional"], 1e-9)) if np.isfinite(g["px"]).any() else np.nan, include_groups=False)
    st.px[w.index.to_numpy()] = w.to_numpy()
    return flows


def snapshot(st: State, coins: list[str]) -> dict:
    nc = len(coins); L, S = st.L[:nc], st.S[:nc]; oi = L + S; ok = oi > 0; px = st.px[:nc]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {f"net_{g}": np.where(ok, (st.gL[k, :nc] - st.gS[k, :nc]) / oi, np.nan) for k, g in enumerate(GROUPS)}
        eL = np.where(L > 0, st.cL[:nc] / L, np.nan); eS = np.where(S > 0, st.cS[:nc] / S, np.nan)
        out["basis_long"] = (px - eL) / px; out["basis_short"] = (eS - px) / px
        out["heads"] = np.where(ok, np.log((st.nL[:nc] + 1) / (st.nS[:nc] + 1)), np.nan)
        out["size_tilt"] = np.where((st.nL[:nc] > 0) & (st.nS[:nc] > 0) & (L > 0) & (S > 0), np.log((L / st.nL[:nc]) / (S / st.nS[:nc])), np.nan)
    out["oi_seen"] = np.where(L > 0, L, np.nan)
    return out


def write_meta(root: str):
    os.makedirs(os.path.join(root, "meta"), exist_ok=True)
    for name, (kind, fields, desc, age) in TABLES.items():
        m = {"description": desc, "kind": kind, "key": "instrument", "venue": "hyperliquid", "fields": fields, "point_in_time": True,
             "license": "Hyperliquid public node archive", "draft": "built-in (research/hl_accounts/build.py)"}
        if age:
            m["max_age_hours"] = age
        json.dump(m, open(os.path.join(root, "meta", f"ext_{name}.json"), "w"), indent=1)


def run(days_dir: str, store_root: str | None, frm="00000000", to="99999999", dry=False, log=print, sink: dict | None = None) -> dict:
    from bt.data.importers import hl_id
    st = State(); files = sorted(f for f in glob.glob(os.path.join(days_dir, "*.parquet")) if frm <= os.path.basename(f)[:8] < to)
    store = None
    if store_root and not dry:
        from bt.data.store import Store
        store = Store(store_root); write_meta(store.root)
    coins: list[str] = []; buf = {n: [] for n in TABLES}; tot = {n: 0 for n in TABLES}; stats = []
    carry = None

    def flush(final=False):
        for n in TABLES:
            if buf[n] and (final or sum(len(x) for x in buf[n]) > 2_000_000):
                df = pd.concat(buf[n], ignore_index=True); buf[n] = []
                tot[n] += len(df)
                if store is not None:
                    store.write(f"ext_{n}", "ext", None, df)
                if sink is not None:
                    sink.setdefault(n, []).append(df)

    def emit(name, T, vals: dict, nc: int):
        ins = np.array([hl_id(c) for c in coins[:nc]], dtype=object)
        parts = []
        for f, v in vals.items():
            v = np.asarray(v, float)[:nc]; k = np.isfinite(v) & (v != 0 if name == "hl_aflow" else True)
            if k.any():
                parts.append(pd.DataFrame({"time": T, "instrument": ins[k], "field": f, "value": v[k], "avail_time": T}))
        if parts:
            buf[name].append(pd.concat(parts, ignore_index=True))
    for fi, f in enumerate(files):
        t0 = time.time(); day = os.path.basename(f)[:8]; day_ns = int(pd.Timestamp(day, tz="UTC").value)
        d = pd.read_parquet(f, columns=["user", "coin", "hour", "pos0", "pos1", "t1", "notional", "taker", "pnl", "px"])
        d = d[~d["coin"].astype(str).str.startswith("#")]                     # outcome markets (HIP-4): daily binaries, not perps
        if carry is not None:                                                 # rows of this day's first hour that sat in yesterday's file
            d = pd.concat([carry, d], ignore_index=True)
        d["hour_ns"] = d["hour"].astype(np.int64) * 10**6
        last_hour = day_ns + 24 * H_NS
        carry = d[d["hour_ns"] > last_hour].drop(columns="hour_ns"); d = d[d["hour_ns"] <= last_hour]
        d = d.sort_values(["hour_ns", "t1"], kind="stable").drop_duplicates(["user", "coin", "hour_ns"], keep="last")
        ucat = d["user"].astype("category"); ccat = d["coin"].astype("category")
        umap = st.ids(list(ucat.cat.categories), st.users); cmap = st.ids(list(ccat.cat.categories), st.coins)
        coins = sorted(st.coins, key=st.coins.get)
        st._grow_users(len(st.users))
        d["uid"] = umap[ucat.cat.codes.to_numpy()]; d["cid"] = cmap[ccat.cat.codes.to_numpy()]
        fresh = d.groupby("uid")["hour_ns"].min()
        u = fresh.index.to_numpy(); st.first[u] = np.minimum(st.first[u], fresh.to_numpy() - H_NS)
        d["slot"] = st.slots(d["uid"].to_numpy(), d["cid"].to_numpy())
        conc = regroup(st, day_ns)
        nc = len(coins)
        if conc:
            emit("hl_conc", day_ns, {k: np.array([v.get(i, np.nan) for i in range(nc)]) for k, v in conc.items()}, nc)
        stale = (st.last_seen[:nc] > 0) & (st.last_seen[:nc] < day_ns - 30 * 86400 * 10**9)    # a coin without fills for 30 days: delisted
        if stale.any():
            gone = np.isin(st.s_cid[:st.ns], np.flatnonzero(stale))
            st.pos[:st.ns][gone] = 0.0; st.entry[:st.ns][gone] = np.nan
            for arr in (st.L, st.S, st.cL, st.cS, st.nL, st.nS):
                arr[np.flatnonzero(stale)] = 0.0
            st.gL[:, np.flatnonzero(stale)] = 0.0; st.gS[:, np.flatnonzero(stale)] = 0.0; st.last_seen[np.flatnonzero(stale)] = 0
        for T, h in d.groupby("hour_ns", sort=True):
            fl = apply_hour(st, h)
            st.last_seen[np.unique(h["cid"].to_numpy())] = T
            emit("hl_aflow", T, {f"flow_{g}": fl[k] for k, g in enumerate(GROUPS)}, nc)
            emit("hl_acct", T, snapshot(st, coins), nc)
        flush()
        nb = int(st.member[:, :len(st.users)].sum(1)[0])
        stats.append({"day": day, "accounts": len(st.users), "open": int((st.pos[:st.ns] != 0).sum()), "smart": nb})
        if fi % 10 == 0 or fi == len(files) - 1:
            log(f"{time.strftime('%H:%M:%S')} {day}: {len(d)} rows, {len(st.users)} accounts, {stats[-1]['open']} open positions, {time.time() - t0:.1f}s")
    flush(True)
    return {"days": len(files), "rows": tot, "accounts": len(st.users), "coins": len(st.coins), "stats": stats[-1] if stats else None}


if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    for k in ("--from", "--to"):
        if k in a:
            i = a.index(k); kw[{"--from": "frm", "--to": "to"}[k]] = a[i + 1]; del a[i:i + 2]
    if "--dry" in a:
        a.remove("--dry"); kw["dry"] = True
    print(json.dumps(run(a[0], a[1] if len(a) > 1 else None, **kw), default=str))
