"""Where orders go. Dry: public data only, fills simulated against the live order book, no key anywhere. Live: Hyperliquid's official SDK with an agent key, which can trade but not withdraw."""
from __future__ import annotations
import json, os, stat, time, urllib.request
from core import round_px, walk
URL = "https://api.hyperliquid.xyz/info"


def info(body: dict, tries: int = 3):
    for k in range(tries):
        try:
            r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(r, timeout=10).read())
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1 + 2 * k)


def mids() -> dict:
    return {c: float(p) for c, p in info({"type": "allMids"}).items() if not c.startswith(("@", "#")) and "/" not in c}


def meta() -> dict:
    return {u["name"]: (u["szDecimals"], bool(u.get("isDelisted"))) for u in info({"type": "meta"})["universe"]}


def usable(b: list, cfg: dict) -> tuple[str | None, float]:
    if not b[0] or not b[1]: return "empty book", 0.0
    bid, ask = float(b[0][0]["px"]), float(b[1][0]["px"]); wide = (ask / bid - 1) * 1e4
    return (f"spread {wide:.0f} bps" if wide > cfg["max_spread_bps"] else None), (bid + ask) / 2


def send(ven, orders: list, dec: dict) -> list:
    """One order after another. If the answer to one is lost, it counts as not filled here; the next run reads the real positions before sending anything more."""
    out = []
    for o in orders:
        try: r = ven.one(o, dec)
        except Exception as e: r = {"filled": 0.0, "note": f"{type(e).__name__}: {str(e)[:150]}"}
        out.append(o | r)
    return out


class Dry:
    """A paper account in the state file: cash and positions."""
    name = "dry"

    def __init__(self, st: dict, cfg: dict):
        self.st, self.cfg = st, cfg; st.setdefault("cash", float(cfg["capital"])); st.setdefault("pos", {})

    def positions(self) -> dict:
        return dict(self.st["pos"])

    def equity(self, m: dict) -> float:
        return self.st["cash"] + sum(s * m[c] for c, s in self.st["pos"].items())

    def one(self, o: dict, dec: dict) -> dict:
        b = info({"type": "l2Book", "coin": o["coin"]})["levels"]; s = 1 if o["buy"] else -1; c = o["coin"]
        why, mid = usable(b, self.cfg)
        if why: return {"filled": 0.0, "note": why}
        lim = round_px(mid * (1 + s * self.cfg["max_slip_bps"] / 1e4), dec[c][0]); q, px = walk(b, o["buy"], o["sz"], lim)
        if o["sz"] * lim < 10 and not o["reduce"]: return {"filled": 0.0, "mid": mid, "limit": lim, "note": "Order must have minimum value of $10"}        # the exchange values an order at its limit price
        fee = q * px * self.cfg["fee_bps"] / 1e4; self.st["cash"] -= s * q * px + fee; p = round(self.st["pos"].get(c, 0.0) + s * q, dec[c][0])
        if p == 0: self.st["pos"].pop(c, None)
        else: self.st["pos"][c] = p
        return {"filled": q, "px": px, "mid": mid, "fee": fee, "limit": lim}

    def funding(self, since_ms: int) -> float:
        """Real hourly rates since the last call, on the positions held."""
        tot = 0.0
        if self.st["pos"]:
            u, ctx = info({"type": "metaAndAssetCtxs"}); orc = {a["name"]: float(x["oraclePx"]) for a, x in zip(u["universe"], ctx) if x.get("oraclePx")}
            for c, s in self.st["pos"].items():
                if c not in orc: continue                                       # delisted
                tot -= s * orc[c] * sum(float(r["fundingRate"]) for r in info({"type": "fundingHistory", "coin": c, "startTime": since_ms}))
        self.st["cash"] += tot; return tot


OURS = "0xa1901c"                                                              # every order of this bot carries a client id that starts like this


def account_value(address: str) -> float:
    """Unified and portfolio-margin accounts keep everything, open profit included, in the spot USDC balance; their perp figures mean nothing."""
    if info({"type": "userAbstraction", "user": address}) in ("unifiedAccount", "portfolioMargin"):
        return next((float(b["total"]) for b in info({"type": "spotClearinghouseState", "user": address})["balances"] if b["coin"] == "USDC"), 0.0)
    return float(info({"type": "clearinghouseState", "user": address})["marginSummary"]["accountValue"])


def agent(cfg: dict):
    """The trading key, only if it is safe to use. Its value is never printed or logged."""
    from eth_account import Account
    key = os.path.expanduser(cfg["key_file"])
    if not os.path.exists(key): raise RuntimeError(f"no key file at {cfg['key_file']}")
    if stat.S_IMODE(os.stat(key).st_mode) & 0o077: raise RuntimeError("the key file can be read by others")
    try: w = Account.from_key(open(key).read().strip())
    except Exception: raise RuntimeError("the key file does not hold a valid key") from None
    if w.address.lower() == cfg["address"].lower(): raise RuntimeError("this is the main wallet's key; only an agent key may be used")
    if w.address.lower() not in [a["address"].lower() for a in info({"type": "extraAgents", "user": cfg["address"]}) or []]: raise RuntimeError(f"the agent wallet {w.address} is not approved for this account")
    return w


class Live:
    """Real orders. Refuses to start unless the user has armed it: see README.md. Its own money is `capital` plus what its trades made; the rest of the account, deposits and withdrawals do not change its sizes or loss limits."""
    name = "live"

    def __init__(self, st: dict, cfg: dict, d: str):
        from hyperliquid.exchange import Exchange
        armed = f"{d}/ARMED"; addr = (cfg.get("address") or "").lower()
        if not addr: raise RuntimeError("no account address in the config")
        if not os.path.exists(armed) or open(armed).read().strip().lower() != addr: raise RuntimeError("not armed: the ARMED file must hold the account address, written by the user")
        w = agent(cfg); self.begin(st, cfg, d, Exchange(w, account_address=cfg["address"], timeout=10))

    def begin(self, st, cfg, d, exchange):
        self.st, self.cfg, self.d, self.x, self.addr = st, cfg, d, exchange, cfg["address"]
        if "live" not in st:
            if self.read(): raise RuntimeError("the account already has open positions; it must be empty at the start")
            v = account_value(self.addr)
            if v < cfg["capital"]: raise RuntimeError(f"the account holds ${v:.0f}, less than the capital of ${cfg['capital']}")
            st["live"] = {"real": 0.0, "since": int(time.time() * 1000), "tids": [], "fund": int(time.time() * 1000), "lev": [], "n": 0}
        self.sync()

    def read(self) -> dict:
        self.raw = {p["position"]["coin"]: (float(p["position"]["szi"]), float(p["position"]["entryPx"])) for p in info({"type": "clearinghouseState", "user": self.addr})["assetPositions"] if float(p["position"]["szi"]) != 0}; return self.raw

    def sync(self):
        """Book new fills and funding; stop if a fill is not ours."""
        L = self.st["live"]; new = [f for f in info({"type": "userFillsByTime", "user": self.addr, "startTime": L["since"]}) if f["tid"] not in L["tids"]]
        for f in new: L["real"] += float(f["closedPnl"]) - float(f["fee"])
        if new: t = max(f["time"] for f in new); L["tids"] = [f["tid"] for f in new if f["time"] == t] + (L["tids"] if t == L["since"] else []); L["since"] = t
        other = [f for f in new if not str(f.get("cloid") or "").startswith(OURS)]
        if other and not os.path.exists(f"{self.d}/HALT"):
            f = other[0]; open(f"{self.d}/HALT", "w").write(("position liquidated by the exchange: " if f.get("liquidation") else "something else trades on this account: ") + f"{f['dir']} {f['sz']} {f['coin']}\n")
        z = info({"type": "userFunding", "user": self.addr, "startTime": L["fund"] + 1})
        if z: L["real"] += sum(float(x["delta"]["usdc"]) for x in z); L["fund"] = max(x["time"] for x in z)
        self.read()

    def positions(self) -> dict:
        return {c: s for c, (s, _) in self.raw.items()}

    def equity(self, m: dict) -> float:
        return self.cfg["capital"] + self.st["live"]["real"] + sum(s * (m[c] - e) for c, (s, e) in self.raw.items())

    def one(self, o: dict, dec: dict) -> dict:
        from hyperliquid.utils.types import Cloid
        c, L = o["coin"], self.st["live"]; b = info({"type": "l2Book", "coin": c})["levels"]; s = 1 if o["buy"] else -1; why, mid = usable(b, self.cfg)
        if why: return {"filled": 0.0, "note": why}
        if c not in L["lev"] and not o["reduce"]: self.x.update_leverage(self.cfg["margin_leverage"], c, True); L["lev"].append(c)
        L["n"] += 1; cl = f"{OURS}{int(time.time() * 1000):012x}{L['n']:014x}"; lim = round_px(mid * (1 + s * self.cfg["max_slip_bps"] / 1e4), dec[c][0]); r = self.x.order(c, o["buy"], o["sz"], lim, {"limit": {"tif": "Ioc"}}, reduce_only=o["reduce"], cloid=Cloid.from_str(cl))
        try: z = r["response"]["data"]["statuses"][0]
        except Exception: z = {"error": json.dumps(r)[:200]}
        f = z.get("filled")
        if not f: return {"filled": 0.0, "mid": mid, "limit": lim, "cloid": cl, "note": str(z.get("error", z))[:200]}
        q, px = float(f["totalSz"]), float(f["avgPx"]); return {"filled": q, "px": px, "mid": mid, "fee": q * px * self.cfg["fee_bps"] / 1e4, "limit": lim, "cloid": cl}

    def funding(self, since_ms: int) -> float:
        return 0.0                                                             # booked by sync


def preflight(address: str, agent: str | None = None) -> dict:
    """What the user should see before going live; public data only."""
    u = info({"type": "clearinghouseState", "user": address}); sp = info({"type": "spotClearinghouseState", "user": address}); ag = info({"type": "extraAgents", "user": address}) or []
    last = info({"type": "userFills", "user": address})[:1]
    return {"account mode": info({"type": "userAbstraction", "user": address}), "account value": round(account_value(address), 2), "last trade": last and time.strftime("%Y-%m-%d %H:%M", time.gmtime(last[0]["time"] / 1000)), "open positions": len(u["assetPositions"]), "open orders": len(info({"type": "openOrders", "user": address})), "spot USDC": next((b["total"] for b in sp["balances"] if b["coin"] == "USDC"), "0"), "agent wallets": [(a["name"], a["address"], time.strftime("%Y-%m-%d", time.gmtime(a["validUntil"] / 1000))) for a in ag], "this agent approved": None if agent is None else agent.lower() in [a["address"].lower() for a in ag]}
