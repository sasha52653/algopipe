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


class Live:
    """Real orders. Refuses to start unless the user has armed it: see README.md."""
    name = "live"

    def __init__(self, st: dict, cfg: dict, d: str):
        from eth_account import Account; from hyperliquid.exchange import Exchange; from hyperliquid.info import Info
        self.st, self.cfg = st, cfg; key = os.path.expanduser(cfg["key_file"]); armed = f"{d}/ARMED"; addr = (cfg.get("address") or "").lower()
        if not addr: raise RuntimeError("no account address in the config")
        if not os.path.exists(armed) or open(armed).read().strip().lower() != addr: raise RuntimeError("not armed: the ARMED file must hold the account address, written by the user")
        if stat.S_IMODE(os.stat(key).st_mode) & 0o077: raise RuntimeError("the key file can be read by others")
        w = Account.from_key(open(key).read().strip())
        if w.address.lower() == addr: raise RuntimeError("this is the main wallet's key; only an agent key may be used")
        self.info = Info(skip_ws=True, timeout=10)
        if w.address.lower() not in [a["address"].lower() for a in self.info.extra_agents(cfg["address"])]: raise RuntimeError("the agent key is not approved for this account")
        self.addr = cfg["address"]; self.x = Exchange(w, account_address=self.addr, timeout=10); st.setdefault("lev", [])

    def positions(self) -> dict:
        return {p["position"]["coin"]: float(p["position"]["szi"]) for p in self.info.user_state(self.addr)["assetPositions"] if float(p["position"]["szi"]) != 0}

    def equity(self, m: dict) -> float:
        return float(self.info.user_state(self.addr)["marginSummary"]["accountValue"])

    def one(self, o: dict, dec: dict) -> dict:
        c = o["coin"]; b = info({"type": "l2Book", "coin": c})["levels"]; s = 1 if o["buy"] else -1; why, mid = usable(b, self.cfg)
        if why: return {"filled": 0.0, "note": why}
        if c not in self.st["lev"] and not o["reduce"]: self.x.update_leverage(self.cfg["margin_leverage"], c, True); self.st["lev"].append(c)
        lim = round_px(mid * (1 + s * self.cfg["max_slip_bps"] / 1e4), dec[c][0]); r = self.x.order(c, o["buy"], o["sz"], lim, {"limit": {"tif": "Ioc"}}, reduce_only=o["reduce"])
        try: z = r["response"]["data"]["statuses"][0]
        except Exception: z = {"error": json.dumps(r)[:200]}
        f = z.get("filled")
        if not f: return {"filled": 0.0, "mid": mid, "limit": lim, "note": str(z.get("error", z))[:200]}
        q, px = float(f["totalSz"]), float(f["avgPx"]); return {"filled": q, "px": px, "mid": mid, "fee": q * px * self.cfg["fee_bps"] / 1e4, "limit": lim}

    def funding(self, since_ms: int) -> float:
        return 0.0                                                             # already inside the account value


def preflight(address: str, agent: str | None = None) -> dict:
    """What the user should see before going live; public data only."""
    u = info({"type": "clearinghouseState", "user": address}); sp = info({"type": "spotClearinghouseState", "user": address}); ag = info({"type": "extraAgents", "user": address}) or []
    return {"perp account value": u["marginSummary"]["accountValue"], "withdrawable": u["withdrawable"], "open positions": len(u["assetPositions"]), "open orders": len(info({"type": "openOrders", "user": address})), "spot USDC": next((b["total"] for b in sp["balances"] if b["coin"] == "USDC"), "0"), "agent wallets": [(a["name"], a["address"], time.strftime("%Y-%m-%d", time.gmtime(a["validUntil"] / 1000))) for a in ag], "this agent approved": None if agent is None else agent.lower() in [a["address"].lower() for a in ag]}
