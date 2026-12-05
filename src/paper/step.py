"""One paper step, run after each bar close (cron on the VPS):

1. sync the paper store (Hyperliquid and Binance, only rows newer than it holds);
2. freeze it as a snapshot (the decisions name it, so each one can be re-derived from the data it was made from);
3. for every book, run the frozen strategy through bt on the data up to the last closed bar T, with one flat bar added
   after T so the engine books the position it would hold over (T, T + bar]: that position is the decision at T;
4. log the decisions not logged yet (T, and any bars a missed run skipped, marked 'backfilled');
5. replay: the decisions logged earlier must equal the positions the same run gives at those bars now (a difference
   means the data changed after the decision, or a lookahead); the ledger is the run's measured rows since the start;
6. write the ledger, summary.json, README.md and, when something is wrong, ALERT.json.

Positions are weights on a capital of 1.0; P&L uses the execution file's costs and the bars' close-to-close returns and
funding, as in a backtest. The book is taken as already built at the start (no entry cost on the first bar)."""
from __future__ import annotations
import copy, fcntl, json, os, shutil, time
from dataclasses import replace
import numpy as np, pandas as pd
from bt import api, strategy as ST, execution as EX
from bt.data import panel as P, snapshot as snap
from bt.data.store import Store
from bt.util import BAR_NS, to_ns
from . import sync as SY

TOL = 1e-9


def code_id() -> str:
    """A fingerprint of the code that decides (src/bt and src/paper), logged with every decision: the replay alerts only
    on decisions made by the same code (a changed decision under new code is a fix, listed but not an alert)."""
    import hashlib
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); h = hashlib.sha256()
    for pkg in ("bt", "paper"):
        for d, _, fs in sorted(os.walk(os.path.join(root, pkg))):
            for f in sorted(fs):
                if f.endswith(".py") or f.endswith(".json"):
                    h.update(os.path.relpath(os.path.join(d, f), root).encode()); h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:16]


def load_config(path: str) -> dict:
    cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    rel = lambda x: json.load(open(x if os.path.isabs(x) else os.path.join(base, x))) if isinstance(x, str) else x
    cfg["data"] = rel(cfg["data"])
    cfg["books"] = [dict(b, strategy=rel(b["strategy"]), execution=rel(b["execution"])) for b in cfg["books"]]
    for k in ("store", "state"):
        cfg[k] = os.path.abspath(os.path.expanduser(cfg[k]))
    return cfg


def extended(pn: P.Panel) -> P.Panel:
    """The panel with one more bar after its last, a copy of the last row (flat prices): the engine then books, in that
    row, the position decided at the last close. Nothing in that row is used otherwise."""
    bar = BAR_NS[pn.bar]
    f = {k: np.vstack([v, v[-1:]]) for k, v in pn.fields.items()}
    meta = {k: v for k, v in pn.meta.items() if k != "_main_view"}
    return P.Panel(np.append(pn.times, pn.times[-1] + bar), pn.instruments, pn.bar, f, pn.snapshot_id, pn.spec_hash, meta)


def ts(ns: int) -> str:
    return pd.Timestamp(int(ns), tz="UTC").strftime("%Y-%m-%d %H:%M")


class Paper:
    def __init__(self, cfg: dict, log=print):
        self.cfg, self.log = cfg, log
        self.store = Store(cfg["store"]); self.dir = cfg["state"]; os.makedirs(os.path.join(self.dir, "ledger"), exist_ok=True)
        self.bar = cfg["data"]["bar"]; self.B = BAR_NS[self.bar]; self.start = to_ns(cfg["start"])
        self.p_dec = os.path.join(self.dir, "decisions.jsonl"); self.code = code_id()

    # ---------------------------------------------------------------- state
    def decisions(self) -> list[dict]:
        return [json.loads(x) for x in open(self.p_dec)] if os.path.exists(self.p_dec) else []

    # ---------------------------------------------------------------- one step
    def step(self, now_ns: int | None = None, sync: bool = True) -> dict:
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, ".lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)                                # one step at a time
            try:
                return self._step(now_ns or time.time_ns(), sync)
            except Exception as e:                                        # noqa: BLE001 - the error is the alert
                self.alert([f"step failed: {type(e).__name__}: {str(e)[:500]}"], now_ns or time.time_ns())
                raise

    def books(self) -> tuple[list, list]:
        """The config's books, and the strategies the search enrolled (cfg['enroll']: one JSON file each, written when a
        strategy passed its final judgement). Returns (books, skipped notes)."""
        out, skipped = [dict(b, start=b.get("start", self.cfg["start"])) for b in self.cfg["books"]], []
        d = self.cfg.get("enroll")
        if d and os.path.isdir(os.path.expanduser(d)):
            for f in sorted(os.listdir(os.path.expanduser(d))):
                if not f.endswith(".json"):
                    continue
                e = json.load(open(os.path.join(os.path.expanduser(d), f)))
                bar = e["strategy"].get("bar")
                sig = e["strategy"]["signal"]
                if sig["type"] == "model" and not sig.get("model_id"):
                    skipped.append(f"{e['name']}: a learned model needs a frozen bundle before it can be paper traded"
                                   + (f" ({e['freeze_error']})" if e.get("freeze_error") else "")); continue
                if sig.get("model_id") and not os.path.isdir(os.path.join(self.store.root, "models", sig["model_id"])):
                    src = os.path.join(os.path.expanduser(e.get("model_src") or ""), "models", sig["model_id"])
                    if not os.path.isdir(src):
                        skipped.append(f"{e['name']}: its model {sig['model_id']} is not in {src}"); continue
                    shutil.copytree(src, os.path.join(self.store.root, "models", sig["model_id"]))   # (checked against its id on load)
                if bar not in self.cfg.get("bars", ["4h", "1h"]):
                    skipped.append(f"{e['name']}: {bar} books are not paper traded yet"); continue
                out.append({"name": e["name"], "strategy": e["strategy"], "execution": e["execution"], "data": e["data"],
                            "start": ts(-(-to_ns(e["enrolled_at"]) // BAR_NS[bar]) * BAR_NS[bar]), "enrolled": True})
        return out, skipped

    def _step(self, now: int, sync: bool) -> dict:
        t_run = time.time(); notes = []
        books_all, skipped = self.books()
        if sync and any("asset_ctx" in ((b.get("data") or self.cfg["data"]).get("tables") or []) for b in books_all):
            try:                                                          # hourly, whether or not a bar is due
                SY.asset_ctx_hourly(self.store, now, log=self.log)
            except Exception as e:                                        # noqa: BLE001 - a missed hour reads the previous one
                notes.append(f"asset context snapshot failed: {type(e).__name__}: {str(e)[:200]}")
        bar_of = lambda b: (b.get("data") or self.cfg["data"])["bar"]
        due = []                                                           # books with a closed bar not decided yet
        dec = self.decisions(); logged = {(d["book"], d["t"]) for d in dec}
        for b in books_all:
            B = BAR_NS[bar_of(b)]; T = now // B * B
            if T >= to_ns(b["start"]) and (b["name"], ts(T)) not in logged:
                due.append((b, T))
        if not due:
            self.log(f"nothing to decide at {ts(now)}")
            return {"T": ts(now // self.B * self.B), "decided": 0, "mismatches": 0, "by_earlier_code": 0, "notes": notes}
        if sync:
            c = self.cfg.get("sync", {}); since = c.get("since", ts(self.start - 200 * 86400 * 10**9))
            self.log("sync")
            venue = lambda b: (b.get("data") or self.cfg["data"])["venue"]
            hl = any(venue(b) == "hyperliquid" for b, _ in due)            # (their Binance joins: flow and spot at the same bar)
            if hl:
                SY.hyperliquid(self.store, self.bar, since, now, self.log)
            extra = sorted({i.split(":")[2] for b in books_all for i in ((b.get("data") or {}).get("instruments") or []) if i.startswith("binance:perp:")})
            for k, bar in enumerate(sorted(({self.bar} if hl else set()) | {bar_of(b) for b, _ in due if venue(b) == "binance"})):
                # the main bar: every mapped symbol (the research books, enrolled whole-market books); faster bars: the
                # enrolled books' own coins only
                r = SY.binance(self.store, bar, since, c.get("spot", []) if bar == self.bar else [], now, self.log, extra=extra, funding=k == 0,
                               mapped=bar == self.bar)
                if len(r["failed"]) > 10:
                    notes.append(f"binance {bar} sync: {len(r['failed'])} symbols failed (first: {r['failed'][0]})")
        T0 = max(T for _, T in due)
        sid = f"paper-{pd.Timestamp(T0, tz='UTC'):%Y%m%d-%H%M}"
        if os.path.exists(os.path.join(self.store.root, "snapshots", sid + ".json")):
            sid += f"-{int(time.time())}"                                  # a rerun for the same bar: a snapshot of its own
        man = snap.create(self.store, sid, f"paper step for the bar closing {ts(T0)}")
        panels = {}
        new, mism, books = [], [], {}
        for b, T in due:
            name, B = b["name"], BAR_NS[bar_of(b)]; start = to_ns(b["start"])
            tmpl = b.get("data") or self.cfg["data"]
            key = (json.dumps(tmpl, sort_keys=True), T, start)
            if key not in panels:
                ds = dict(copy.deepcopy(tmpl), snapshot=sid, **{"from": ts(start - int(self.cfg.get("warmup_days", 200)) * 86400 * 10**9), "to": ts(T)})
                pn = P.build(self.store, ds)
                last = int(pn.times[-1]); fi = pn.instruments.index(ds["factor"]) if ds.get("factor") in pn.instruments else None
                if last != T or (fi is not None and not np.isfinite(pn["close"][-1, fi])):
                    notes.append(f"data for the {tmpl['bar']} bar closing {ts(T)} is missing (last bar {ts(last)}); decisions use the data that is there")
                panels[key] = (ds, extended(pn), last)
            ds, ext, last = panels[key]
            out = api.backtest(b["strategy"], ds, b["execution"], self.store, ts(min(start + B, last)), None, panel=ext)
            pos = out["ledger"].positions
            pos = pos[pos["weight"].abs() > TOL]
            held = {int(t): dict(zip(g["instrument"], g["weight"].astype(float))) for t, g in pos.groupby("time")}
            target = lambda t, B=B, held=held: held.get(int(t) + B, {})      # the position decided at close t
            # decisions not logged yet: from the start (or the last logged bar) to T
            ts_book = [d["t"] for d in dec if d["book"] == name]
            first = to_ns(max(ts_book)) + B if ts_book else start
            for t in range(first, last + 1, B):
                if (name, ts(t)) in logged:
                    continue
                live = t == last and now - t < 2 * B
                new.append({"t": ts(t), "book": name, "weights": {k: round(v, 10) for k, v in target(t).items()}, "snapshot": sid,
                            "content_hash": man["content_hash"][:16], "logged_at": ts(now), "mode": "live" if live else "backfilled",
                            "code": self.code})
            # replay: earlier decisions against this run
            for d in dec:
                if d["book"] != name or to_ns(d["t"]) > last:
                    continue
                now_w = target(to_ns(d["t"])); keys = set(now_w) | set(d["weights"])
                diff = max((abs(now_w.get(k, 0.0) - d["weights"].get(k, 0.0)) for k in keys), default=0.0)
                if diff > 1e-6:
                    mism.append({"book": name, "t": d["t"], "max_weight_difference": round(diff, 8), "snapshot_then": d["snapshot"],
                                 "same_code": d.get("code") == self.code})
            led = out["ledger"].bars
            led = led[(led["time"] > start) & (led["time"] <= last)]
            cols = [c for c in ("time", "gross", "fees", "slippage", "funding", "net", "turnover", "gross_exposure", "net_exposure") if c in led]
            l2 = led[cols].assign(time=lambda x: [ts(t) for t in x["time"]])
            l2.to_csv(os.path.join(self.dir, "ledger", f"{name.replace('/', '_')}.csv"), index=False)
            books[name] = {"bars": len(l2), "ledger": l2, "now": target(last), "alarms": out.get("alarms", []), "bar": bar_of(b), "B": B}
        T = T0; last = T0
        for b in books_all:                                                # books not due this step: as at their last step
            if b["name"] in books:
                continue
            p = os.path.join(self.dir, "ledger", f"{b['name'].replace('/', '_')}.csv")
            l = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["time", "gross", "fees", "slippage", "funding", "net"])
            mine = [d for d in dec if d["book"] == b["name"]]
            books[b["name"]] = {"bars": len(l), "ledger": l, "now": mine[-1]["weights"] if mine else {}, "bar": bar_of(b), "B": BAR_NS[bar_of(b)]}
        with open(self.p_dec, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        dec += new
        same = [m for m in mism if m["same_code"]]
        if same:
            notes.append(f"replay: {len(same)} logged decisions differ from the same code on the latest data (first: {same[0]})")
        json.dump({"checked_at": ts(now), "snapshot": sid, "mismatches": mism}, open(os.path.join(self.dir, "replay.json"), "w"), indent=1)
        summ = self.report(books, dec, now, T, sid, notes, len(mism) - len(same), skipped)
        self.alert(notes, now)
        self.prune()
        self.log(f"paper step {ts(T)}: {len(new)} decisions logged, replay {'OK' if not same else str(len(same)) + ' mismatches'}, {time.time() - t_run:.0f} s")
        return {"T": ts(T), "decided": len(new), "mismatches": len(same), "by_earlier_code": len(mism) - len(same), "notes": notes,
                "skipped": skipped, "summary": summ}

    # ---------------------------------------------------------------- output
    def alert(self, notes: list, now: int):
        p = os.path.join(self.dir, "ALERT.json")
        if notes:
            json.dump({"at": ts(now), "notes": notes}, open(p, "w"), indent=1)
        elif os.path.exists(p):
            os.remove(p)

    def report(self, books: dict, dec: list, now: int, T: int, sid: str, notes: list, by_old_code: int = 0, skipped=()) -> dict:
        s = {"updated": ts(now), "last_bar": ts(T), "started": ts(self.start), "snapshot": sid, "code": self.code,
             "decisions_by_earlier_code_that_differ": by_old_code, "books": {}}
        L = ["# Paper test: " + self.cfg.get("name", ""), "",
             f"Started {ts(self.start)} UTC. Last bar {ts(T)} UTC (updated {ts(now)}). Positions are decided at each {self.bar} close "
             "from data available then (frozen strategies, bt engine); P&L from close-to-close returns, funding and the execution file's costs.", ""]
        for n in notes:
            L.append(f"> **Alert:** {n}")
        if notes:
            L.append("")
        L += ["| book | bars | net % | gross % | funding % | costs % | ann. % | Sharpe | max DD % |", "|---|---|---|---|---|---|---|---|---|"]
        for name, b in books.items():
            l = b["ledger"]
            if not len(l):
                s["books"][name] = {"bars": 0}; L.append(f"| {name} | 0 | | | | | | | |"); continue
            bpy = 365 * 86400 * 10**9 / b.get("B", self.B)
            eq = l["net"].cumsum().to_numpy(); dd = float((np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq).max())   # peak includes the start
            cost = float((l.get("fees", 0) + l.get("slippage", 0)).sum()) if "fees" in l else float("nan")
            sh = float(l["net"].mean() / l["net"].std() * np.sqrt(bpy)) if len(l) > 1 and l["net"].std() > 0 else None
            x = {"bars": len(l), "net_pct": round(100 * float(l["net"].sum()), 2), "gross_pct": round(100 * float(l["gross"].sum()), 2),
                 "funding_pct": round(100 * float(l["funding"].sum()), 2), "cost_pct": round(100 * cost, 2),
                 "ann_pct": round(100 * float(l["net"].mean()) * bpy, 1), "sharpe": round(sh, 2) if sh is not None else None, "maxdd_pct": round(100 * dd, 2),
                 "positions_now": len(b["now"])}
            s["books"][name] = x
            L.append(f"| {name} | {x['bars']} | {x['net_pct']:+.2f} | {x['gross_pct']:+.2f} | {x['funding_pct']:+.2f} | {x['cost_pct']:.2f} | "
                     f"{x['ann_pct']:+.1f} | {x['sharpe'] if x['sharpe'] is not None else ''} | {x['maxdd_pct']:.2f} |")
        if any(len(b["ledger"]) for b in books.values()):
            d = pd.concat([b["ledger"].assign(book=n) for n, b in books.items() if len(b["ledger"])])
            d = d.assign(day=d["time"].str[:10]).pivot_table(index="day", columns="book", values="net", aggfunc="sum")
            L += ["", "Daily net %:", "", "| day | " + " | ".join(d.columns) + " |", "|---" * (len(d.columns) + 1) + "|"]
            for day, r in d.tail(30).iterrows():
                L.append(f"| {day} | " + " | ".join(f"{100 * v:+.2f}" if np.isfinite(v) else "" for v in r.values) + " |")
        bf = sum(d["mode"] == "backfilled" for d in dec)
        L += ["", f"Decisions logged: {len(dec)} ({bf} backfilled after a missed run)." + (f" {by_old_code} made by earlier code differ "
              "from what the current code decides (see replay.json)." if by_old_code else "") + f" Latest positions ({ts(T)} UTC):", ""]
        for name, b in books.items():
            w = sorted(b["now"].items(), key=lambda kv: -kv[1]); lo = [x for x in w if x[1] > 0][:6]; sh = [x for x in w if x[1] < 0][::-1][:6]
            f = lambda xs: ", ".join(f"{k.split(':')[-1]} {v:+.3f}" for k, v in xs)
            L.append(f"- {name} ({len(w)} positions): " + (f"long {f(lo)}" + ("; " if lo and sh else "") + (f"short {f(sh)}" if sh else "") if w else "flat"))
        if skipped:
            L += ["", "Enrolled but not paper traded:", ""] + [f"- {x}" for x in skipped]
        s["skipped"] = list(skipped)
        open(os.path.join(self.dir, "README.md"), "w").write("\n".join(L) + "\n")
        json.dump(s, open(os.path.join(self.dir, "summary.json"), "w"), indent=1)
        return s

    def prune(self):
        """Keep the newest paper snapshots (each decision names its snapshot; older ones can be rebuilt only from the data,
        which is why the replay check runs at every step)."""
        d = os.path.join(self.store.root, "snapshots"); keep = int(self.cfg.get("keep_snapshots", 12))
        ids = sorted(f[:-5] for f in os.listdir(d) if f.startswith("paper-") and f.endswith(".json"))
        for sid in ids[:-keep]:
            shutil.rmtree(os.path.join(d, sid), ignore_errors=True)
            os.remove(os.path.join(d, sid + ".json"))
