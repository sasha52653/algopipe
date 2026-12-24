"""The live executor of one paper book. Cron runs `tick` every minute; it does nothing until the paper book logs a new decision, then trades the account to it.
Usage: run.py tick|status|verify|halt|flatten|resume|preflight|arm DIR        (DIR/config.json holds the settings; see README.md)"""
from __future__ import annotations
import calendar, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, venue as V

MODE, D = (sys.argv[1], os.path.abspath(os.path.expanduser(sys.argv[2]))) if __name__ == "__main__" else (None, None)
stamp = lambda s: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(s)); epoch = lambda s: calendar.timegm(time.strptime(s[:16], "%Y-%m-%d %H:%M"))


def add(d, name, row):
    with open(f"{d}/{name}", "a") as f: f.write(json.dumps(row) + "\n")


def alert(d, st, key, msg):
    """Each problem is written once until it changes."""
    if st.setdefault("told", {}).get(key) != msg: st["told"][key] = msg; add(d, "alerts.jsonl", {"at": stamp(time.time()), "msg": msg}); print(stamp(time.time()), "ALERT", msg, flush=True)


def save(d, st):
    json.dump(st, open(f"{d}/state.tmp", "w"), indent=1); os.replace(f"{d}/state.tmp", f"{d}/state.json")


def latest(cfg):
    x = None
    for l in open(os.path.expanduser(cfg["decisions"])):
        if f'"{cfg["book"]}"' in l:
            try: r = json.loads(l)
            except ValueError: continue
            if r["book"] == cfg["book"]: x = r
    return x


def tick(d, now=None):
    now = now or time.time(); cfg = json.load(open(f"{d}/config.json")); p = f"{d}/state.json"; st = json.load(open(p)) if os.path.exists(p) else {"start": now, "T": None, "open": False}
    if os.path.exists(p + ".busy"): alert(d, st, "busy", "the last run stopped half-way; positions were read again before going on")
    open(p + ".busy", "w").close()
    try: _tick(d, now, cfg, st); st["fails"] = 0
    except Exception as e:
        st["fails"] = st.get("fails", 0) + 1; print(stamp(now), "failed:", type(e).__name__, str(e)[:200], flush=True)
        if st["fails"] in (10, 60, 240): add(d, "alerts.jsonl", {"at": stamp(now), "msg": f"{st['fails']} runs failed in a row: {type(e).__name__} {str(e)[:200]}"})
    save(d, st); os.remove(p + ".busy")


def _tick(d, now, cfg, st):
    ven = V.Dry(st, cfg) if cfg["mode"] == "dry" else V.Live(st, cfg, d) if cfg["mode"] == "live" else None
    if ven is None: raise RuntimeError("mode must be dry or live")
    if st.setdefault("mode", cfg["mode"]) != cfg["mode"]: raise RuntimeError("this folder was started in another mode; use a new folder")
    m = st.get("last", {}) | V.mids(); minute = int(now // 60); hour = int(now // 3600)
    if st.get("hour") is None: st["hour"] = hour
    if hour > st["hour"] and now % 3600 >= 180:                                  # funding is paid on the hour, on the positions held then
        f = ven.funding(st["hour"] * 3_600_000 + 1_800_000); st["hour"] = hour
        if f: add(d, "funding.jsonl", {"at": stamp(now), "usd": round(f, 6)})
    st["last"] = {c: m[c] for c in ven.positions() if c in m}; eq = ven.equity(m); st.setdefault("start_equity", eq); day = time.strftime("%Y-%m-%d", time.gmtime(now))
    if st.get("day") != day: st["day"], st["day_equity"] = day, eq
    if minute % 240 == 0: st["close_mids"] = {"T": minute * 60, "mids": m}; add(d, "marks.jsonl", {"T": stamp(minute * 60)[:16], "equity": round(eq, 4), "pos": ven.positions()})
    if minute % 5 == 0:
        q = {c: s * m.get(c, 0) for c, s in ven.positions().items()}
        with open(f"{d}/equity.csv", "a") as f: f.write(f"{stamp(now)[:16]},{eq:.4f},{sum(map(abs, q.values())):.2f},{sum(q.values()):.2f}\n")
    if os.path.exists(f"{d}/HALT"): alert(d, st, "halt", "switched off: " + open(f"{d}/HALT").read().strip()); return
    x = latest(cfg); why = None
    if not st.get("closing"):
        why = core.breach(eq, st["day_equity"], st["start_equity"], cfg)
        if why is None and x is not None and now - epoch(x["t"]) > cfg["give_up_hours"] * 3600: why = f"no new decision since {x['t']}"
        if os.path.exists(f"{d}/FLATTEN"): why = "asked to close everything"
        if why: st["closing"] = why; alert(d, st, "closing", "closing everything: " + why)
    if st.get("closing"): target, st["open"], st["tries"] = {}, True, 0
    else:
        if x is None: return
        late = (now - epoch(x["t"])) / 3600
        if late > cfg["stale_hours"]: alert(d, st, "stale", f"the paper book has not decided since {x['t']}; positions are kept")
        if x["t"] != st["T"]:
            w = {k.split(":")[-1]: v for k, v in x["weights"].items() if abs(v) > 1e-9}; bad = core.check_decision(w, x.get("code"), cfg)
            if bad: alert(d, st, "bad", f"decision of {x['t']} not traded: {bad}"); return
            if late > cfg["late_hours"]: alert(d, st, "late", f"decision of {x['t']} came too late to trade"); return
            st.update(T=x["t"], target=w, open=True, tries=0, t_first=now, work=[])
        target = st.get("target", {})
    if not st["open"]: return
    dec = V.meta(); pos = ven.positions(); orders, notes = core.plan(target, pos, eq, m, dec, cfg)
    for n in notes:
        if "no market" in n: alert(d, st, n, n)
    test = ven.name == "live" and not st["live"].get("proved") and orders and not st.get("closing")
    if test: orders = [min(orders, key=lambda o: o["usd"])]                     # the very first real order goes alone, the smallest one
    fills = V.send(ven, orders, dec); st["tries"] = st.get("tries", 0) + 1
    for f in fills: add(d, "fills.jsonl", {"at": stamp(now), "T": st["T"], "mode": ven.name, "close_mid": (st.get("close_mids") or {}).get("mids", {}).get(f["coin"]) if (st.get("close_mids") or {}).get("T") == (epoch(st["T"]) if st["T"] else None) else None, **f})
    left = [f for f in fills if (f["sz"] - f["filled"]) * m[f["coin"]] >= .6 * cfg["min_order"] or (f["reduce"] and f["filled"] < f["sz"])]
    if ven.name == "live" and fills: ven.sync()
    if test:
        f = fills[0]
        if f["filled"] > 0 and f["coin"] in ven.positions(): st["live"]["proved"] = stamp(now); st["tries"] = 0; return         # the rest follows in a minute
        if st["tries"] >= 3: open(f"{d}/HALT", "w").write(f"the first test order did not work: {f.get('note', 'no fill')}\n")
        return
    done = not left; pos = ven.positions(); st["last"] = {c: m[c] for c in pos if c in m}; q = {c: s * m.get(c, 0) for c, s in pos.items()}
    if st.get("closing"):
        if not pos: open(f"{d}/HALT", "w").write(st["closing"] + "\n"); st["open"] = False; alert(d, st, "flat", "everything is closed; trading stays off until `resume`")
        return
    if done or st["tries"] >= cfg["tries"]:
        st["open"] = False; add(d, "runs.jsonl", {"T": st["T"], "at": stamp(now), "tries": st["tries"], "equity": round(eq, 4), "gross": round(sum(map(abs, q.values())) / eq, 4), "net": round(sum(q.values()) / eq, 4), "coins": len(pos), "target_gross": round(sum(map(abs, target.values())), 4), "notes": notes, "left": [{k: f.get(k) for k in ("coin", "sz", "filled", "note")} for f in left]})
        big = [f["coin"] for f in left if (f["sz"] - f["filled"]) * m[f["coin"]] > cfg["alert_left_usd"]]
        if big: alert(d, st, "left", f"decision of {st['T']}: not filled after {st['tries']} tries: {', '.join(big)}")


lines = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def paper(cfg):
    f = os.path.expanduser(cfg["ledger"]); return {r["time"]: float(r["net"]) for r in csv.DictReader(open(f))} if os.path.exists(f) else {}


def status(d):
    cfg, st = json.load(open(f"{d}/config.json")), json.load(open(f"{d}/state.json")); F, M, R = lines(f"{d}/fills.jsonl"), lines(f"{d}/marks.jsonl"), lines(f"{d}/runs.jsonl"); f = [x for x in F if x["filled"] > 0]; usd = sum(x["filled"] * x["px"] for x in f); s = lambda x: 1 if x["buy"] else -1
    slip = sum(s(x) * (x["px"] - x["mid"]) * x["filled"] for x in f); dly = [x for x in f if x.get("close_mid")]; wait = sum(s(x) * (x["mid"] - x["close_mid"]) * x["filled"] for x in dly); fund = sum(x["usd"] for x in lines(f"{d}/funding.jsonl")); eq = [r for r in csv.reader(open(f"{d}/equity.csv"))][-1] if os.path.exists(f"{d}/equity.csv") else None
    M = [x for x in M if x["pos"]]; pp = paper(cfg); both = [(b["T"], b["equity"] / a["equity"] - 1, pp[b["T"]]) for a, b in zip(M, M[1:]) if b["T"] in pp and epoch(b["T"]) - epoch(a["T"]) == 14400]
    print(json.dumps({"mode": cfg["mode"], "since": stamp(st["start"])[:16], "capital": cfg["capital"], "equity": eq and float(eq[1]), "at": eq and eq[0], "net %": round((float(eq[1]) / st["start_equity"] - 1) * 100, 3) if eq else None, "total size": round(float(eq[2]) / float(eq[1]), 3) if eq else None, "long minus short": round(float(eq[3]) / float(eq[1]), 3) if eq else None, "coins": len(R[-1:]) and R[-1]["coins"], "last decision": st["T"], "decisions traded": len(R), "orders filled": len(f), "traded $": round(usd), "fees $": round(sum(x["fee"] for x in f), 2), "spread and depth, bps": round(slip / usd * 1e4, 2) if usd else None, "price move from the close to the fill, bps": round(wait / sum(x["filled"] * x["px"] for x in dly) * 1e4, 2) if dly else None, "funding $": round(fund, 2),
        "4h periods compared with the paper book": len(both), "this % / paper %": [round(sum(b[1] for b in both) * 100, 3), round(sum(b[2] for b in both) * 100, 3)], "largest gap in one period %": round(max((abs(b[1] - b[2]) for b in both), default=0) * 100, 3), "halted": open(f"{d}/HALT").read().strip() if os.path.exists(f"{d}/HALT") else None, "alerts": len(lines(f"{d}/alerts.jsonl")), "verify": json.load(open(f"{d}/verify.json")) if os.path.exists(f"{d}/verify.json") else None}, indent=1))


def verify(d):
    """Rebuild the dry account from its own fills and funding, and check every fill of the last two days against the exchange's one-minute candles."""
    cfg, st = json.load(open(f"{d}/config.json")), json.load(open(f"{d}/state.json")); F = [x for x in lines(f"{d}/fills.jsonl") if x["filled"] > 0]; bad = []; dec = V.meta()
    if cfg["mode"] == "dry":
        cash, pos = float(cfg["capital"]) + sum(x["usd"] for x in lines(f"{d}/funding.jsonl")), {}
        for x in F: s = 1 if x["buy"] else -1; cash -= s * x["filled"] * x["px"] + x["fee"]; pos[x["coin"]] = round(pos.get(x["coin"], 0) + s * x["filled"], dec[x["coin"]][0])
        pos = {c: s for c, s in pos.items() if s != 0}
        if pos != st["pos"]: bad.append(f"positions differ: {sorted(set(pos.items()) ^ set(st['pos'].items()))[:6]}")
        if abs(cash - st["cash"]) > .01: bad.append(f"cash differs by {cash - st['cash']:+.4f}")
    n = 0
    for x in F:
        t = calendar.timegm(time.strptime(x["at"], "%Y-%m-%d %H:%M:%S"))
        if time.time() - t > 2 * 86400: continue
        k = V.info({"type": "candleSnapshot", "req": {"coin": x["coin"], "interval": "1m", "startTime": (t // 60 - 3) * 60000, "endTime": (t // 60 + 3) * 60000}}); n += 1; time.sleep(.15)
        if k and not min(float(c["l"]) for c in k) * .995 <= x["px"] <= max(float(c["h"]) for c in k) * 1.005: bad.append(f"{x['at']} {x['coin']}: price {x['px']} outside the candles")
    T = {x["t"]: x for x in lines(os.path.expanduser(cfg["decisions"])) if x["book"] == cfg["book"]}; R = {x["T"]: x for x in lines(f"{d}/runs.jsonl")}; lost = [t for t in T if R and min(R) < t < stamp(time.time() - 3600)[:16] and t not in R] if not os.path.exists(f"{d}/HALT") else []
    if lost: bad.append(f"decisions not traded: {lost[:5]}")
    out = {"at": stamp(time.time())[:16], "fills checked": n, "decisions traded": len(R), "bad": bad[:20], "n_bad": len(bad)}; json.dump(out, open(f"{d}/verify.json", "w")); print(json.dumps(out)); [add(d, "alerts.jsonl", {"at": out["at"], "msg": "verify: " + b}) for b in bad[:5]]


def arm(d):
    """The user's own last step, at the user's own keyboard."""
    cfg = json.load(open(f"{d}/config.json")); a = cfg["address"]
    if cfg["mode"] != "live": sys.exit("this folder is not a live one")
    try: w = V.agent(cfg)
    except RuntimeError as e: sys.exit(f"Not started: {e}.")
    p = V.preflight(a)
    if p["open positions"] or p["open orders"]: sys.exit("Not started: the account has open positions or orders; close them first.")
    if p["account value"] < cfg["capital"]: sys.exit(f"Not started: the account holds ${p['account value']}, less than ${cfg['capital']}.")
    print(f"Account        {a}  (${p['account value']})\nTrading wallet {w.address}  approved\nThe bot trades with ${cfg['capital']} and REAL orders. It closes everything at -{cfg['day_loss']:.0%} in a day or -{cfg['total_loss']:.0%} in all.")
    if w.address.lower() in [x.lower() for x in cfg.get("exposed", [])]: print("WARNING: this key was posted in a chat. Anyone who has it can trade this account. Better: stop here and make a new one.")
    if input("Type START to begin: ").strip() != "START": sys.exit("Not started.")
    open(f"{d}/ARMED", "w").write(a + "\n"); print("Started. The first $10 test order goes out within a minute if the last decision is fresh, otherwise after the next 4-hour close.")


if __name__ == "__main__":
    if MODE == "tick": tick(D)
    elif MODE == "status": status(D)
    elif MODE == "verify": verify(D)
    elif MODE == "arm": arm(D)
    elif MODE == "preflight": print(json.dumps(V.preflight(json.load(open(f"{D}/config.json"))["address"]), indent=1))
    elif MODE == "halt": open(f"{D}/HALT", "w").write("halted by hand\n"); print("no more orders; positions are kept")
    elif MODE == "flatten": open(f"{D}/FLATTEN", "w").close(); os.path.exists(f"{D}/HALT") and os.remove(f"{D}/HALT"); print("closing everything at the next minute, then off")
    elif MODE == "resume":
        for f in ("HALT", "FLATTEN"): os.path.exists(f"{D}/{f}") and os.remove(f"{D}/{f}")
        st = json.load(open(f"{D}/state.json")); st.pop("closing", None); st["T"] = None; st["day"] = None; st["told"] = {}; st.pop("start_equity", None); save(D, st); print("trading again from the next decision; loss limits count from now")
