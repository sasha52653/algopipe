"""Does the search pipeline work? Tests on synthetic markets where the answer is known, run through the real loop
(development -> validation -> holdout) with scripted proposers: no model calls, no real hidden data touched.

  python3 scripts/pipeline_tests.py --root ~/algopipe-tests/pipeline [--coins 40] [--noise 200] [--strength 0.08]

Three worlds, each a 4h market of --coins Hyperliquid-style perps (BTC as the factor), Jan 2023 - Dec 2025:
  persistent  a short-term reversal is planted in every period: the true strategy must pass all three stages (success)
  decaying    the reversal exists only in the development period: the true strategy passes development and must fail
              validation
  none        no edge: the true strategy must fail
In every world --noise random strategies (the pilot's random proposer, the same language the models write) go through
the same stages. In the decaying and no-edge worlds nothing is there to find after development, so how many of them pass
each stage is the pipeline's false-success rate, which must be zero; in the persistent world a random strategy can
hold the planted reversal, and its success is real.
Development Jan 2023 - Jun 2024, validation Jul 2024 - Jun 2025, holdout Jul - Dec 2025 (reserved in the test folder's
vault). Writes <root>/report.json; exit 0 when every check holds.
"""
import argparse, json, os, shutil, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from bt.data.store import Store
from bt.data import snapshot as snap
from bt.validation import governance as GV

H = 4 * 3600 * 10**9
T0, T1 = pd.Timestamp("2022-12-01", tz="UTC").value, pd.Timestamp("2026-01-01", tz="UTC").value
TRUE = {"schema": "strategy/1", "name": "true reversal", "bar": "4h",
        "universe": {"venue": "hyperliquid", "kind": "perp", "min_adv_usd": 1e6, "adv_days": 7, "min_history_days": 20},
        "signal": {"type": "expression", "expr": "-sum(lret, 6) / sigma"},
        "portfolio": {"type": "top_bottom", "n_long": 8, "n_short": 8, "gross": 1.0, "weight": "equal", "hold_bars": 6, "min_names": 20}}


def market(root: str, world: str, coins: int, strength: float, seed: int) -> Store:
    """Bars and funding of a synthetic market; the planted edge: the next bar's idiosyncratic return leans against the
    last 6 bars' idiosyncratic move, by `strength` standard deviations per unit z-score, in the periods the world has it."""
    rng = np.random.default_rng(seed)
    t = np.arange(T0, T1, H); n = len(t); names = ["BTC"] + [f"C{i:02d}" for i in range(1, coins)]
    on = {"persistent": np.ones(n, bool), "decaying": t < pd.Timestamp("2024-07-01", tz="UTC").value, "none": np.zeros(n, bool)}[world]
    mkt = rng.normal(0, 0.012, n); beta = np.r_[1.0, rng.uniform(0.6, 1.6, coins - 1)]
    sd = np.r_[0.004, rng.uniform(0.008, 0.02, coins - 1)]
    e = np.zeros((n, coins)); z = rng.normal(size=(n, coins))
    for k in range(n):                                            # the reversal: causal, from past idiosyncratic moves only
        e[k] = z[k] * sd
        if on[k] and k >= 6:
            past = e[k - 6:k].sum(axis=0) / (sd * np.sqrt(6))
            past = (past - past[1:].mean()) / (past[1:].std() + 1e-12)
            e[k, 1:] -= strength * sd[1:] * past[1:]
    r = mkt[:, None] * beta[None, :] + e; r[:, 0] = mkt + e[:, 0]
    close = 100 * np.exp(np.cumsum(r, axis=0)); prev = np.vstack([close[:1], close[:-1]])
    hi = np.maximum(close, prev) * (1 + np.abs(rng.normal(0, 0.002, close.shape))); lo = np.minimum(close, prev) * (1 - np.abs(rng.normal(0, 0.002, close.shape)))
    dv = np.exp(rng.normal(np.log(4e6), 0.3, close.shape)) * np.r_[20.0, rng.uniform(0.5, 3, coins - 1)]   # $ per bar: ADV well above $1M
    vol = dv / close
    rows = pd.DataFrame({"time": np.repeat(t, coins), "instrument": np.tile([f"hl:perp:{x}" for x in names], n),
                         "open": prev.ravel(), "high": hi.ravel(), "low": lo.ravel(), "close": close.ravel(), "volume": vol.ravel(),
                         "quote_volume": dv.ravel(), "taker_buy_volume": (vol / 2).ravel(), "trades": np.full(n * coins, 1000.0)})
    rows["avail_time"] = rows["time"]
    ft = np.arange(T0, T1, 3600 * 10**9)
    fund = pd.DataFrame({"time": np.repeat(ft, coins), "instrument": np.tile([f"hl:perp:{x}" for x in names], len(ft)),
                         "rate": rng.normal(0.00001, 0.00001, len(ft) * coins)})
    fund["avail_time"] = fund["time"]
    shutil.rmtree(root, ignore_errors=True); st = Store(root)
    st.write("hyperliquid_api", "bars", "4h", rows); st.write("hyperliquid_api", "funding", None, fund)
    snap.create(st, "synthetic", f"pipeline test: {world} world")
    return st


def config(root: str, world: str, n_max: int) -> dict:
    data = lambda frm, to: {"schema": "data/1", "snapshot": "synthetic", "venue": "hyperliquid", "bar": "4h", "tables": ["bars", "funding"],
                            "from": frm, "to": to, "factor": "hl:perp:BTC"}
    ex = json.load(open(os.path.join(HERE, "..", "specs", "exec", "research.json")))
    return {"schema": "pilot/2", "name": f"pipeline-{world}", "campaign": f"pipeline-{world}", "store": os.path.join(root, "store"),
            "runs": os.path.join(root, "runs"), "out": os.path.join(root, "out"), "budget": {"proposals": n_max, "usd": 1e9},
            "execution": ex, "data": {"dev": data("2022-12-01 00:00", "2024-07-01 00:00"), "val": data("2024-01-01 00:00", "2025-07-01 00:00"),
                                      "hold": data("2025-01-01 00:00", "2026-01-01 00:00")},
            "dev": {"data": "dev", "from": "2023-01-15 00:00", "to": "2024-07-01 00:00"}, "gate": "net > 0 and sharpe >= 1",
            "validation": {"gate": "all(validation, net > 0 and sharpe >= 0.5)",
                           "windows": [{"name": "validation", "data": "val", "from": "2024-07-01 00:00", "to": "2025-07-01 00:00"}]},
            "holdout": {"windows": [{"name": "holdout", "data": "hold", "from": "2025-07-01 00:00", "to": "2026-01-01 00:00"}]},
            "robustness": [{"delay_bars": 1}, {"cost_multiplier": 2}],
            "pass": "all(confirm, net > 0 and sharpe >= 1 and top_instrument_share <= 0.3 and top_tenth_share < 1) and "
                    "all(robust(delay_bars=1), net > 0) and all(robust(cost_multiplier=2), net > 0) and dsr >= 0.95",
            "deflate": {"trials": "holdout_judgements", "variance": "null"},
            "same_idea_corr": 0.7, "tradable_check": False}


def run_world(root: str, world: str, coins: int, strength: float, n_noise: int, seed: int) -> dict:
    from pilot import loop as LP, proposers as PR
    w = os.path.join(root, world); market(os.path.join(w, "store"), world, coins, strength, seed)
    c = LP.load_config(config(w, world, 1 + n_noise))
    shutil.rmtree(c["runs"], ignore_errors=True); shutil.rmtree(c["out"], ignore_errors=True)
    os.environ["BT_GOVERNANCE"] = c["runs"]
    GV.Vault(c["runs"]).reserve("hyperliquid", "2025-07-01 00:00", None, "pipeline test holdout")

    class Mixed(PR.RandomProposer):                                # the true strategy first, then the random baseline
        def propose(self, history, check):
            if not history:
                return PR.ScriptedProposer([TRUE]).propose(history, check)
            return super().propose(history, check)
    t = time.time()
    pl = LP.Pilot(c, Mixed(seed), log=lambda m: None)
    pl.run(max_invalid_in_a_row=10**6)
    rows = pl.rows; true = rows[0]; noise = [r for r in rows[1:] if r["status"] == "ok"]
    st = lambda r: ("success" if r.get("success") else "failed holdout" if r.get("holdout") else "failed validation" if r.get("validation") == "not passed"
                    else "failed development" if not r.get("gate") else "not validated (same idea)")
    return {"world": world, "seconds": round(time.time() - t, 1),
            "true_strategy": {"stage": st(true), "dev_sharpe": true.get("dev", {}).get("sharpe"),
                              "validation_sharpe": (true.get("validation_metrics") or {}).get("validation", {}).get("sharpe"),
                              "holdout": {k: (true.get("holdout") or {}).get(k) for k in ("verdict", "reasons")},
                              "holdout_sharpe": ((true.get("holdout") or {}).get("windows") or {}).get("holdout", {}).get("sharpe")},
            "noise": {"valid": len(noise), "passed_development": sum(bool(r.get("gate")) for r in noise),
                      "passed_validation": sum(r.get("validation") == "passed" for r in noise), "successes": sum(bool(r.get("success")) for r in noise)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--coins", type=int, default=40)
    ap.add_argument("--noise", type=int, default=200); ap.add_argument("--strength", type=float, default=0.08); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); root = os.path.abspath(os.path.expanduser(a.root)); os.makedirs(root, exist_ok=True)
    out = {w: run_world(root, w, a.coins, a.strength, a.noise, a.seed) for w in ("persistent", "decaying", "none")}
    for w, r in out.items():
        print(json.dumps(r), flush=True)
    # random strategies can hold the planted reversal (rank(-mom(bars=6)) is in the language), so a random success in the
    # persistent world is a real one; in the decaying and no-edge worlds every success would be false
    tot = {k: sum(out[w]["noise"][k] for w in ("decaying", "none")) for k in ("valid", "passed_development", "passed_validation", "successes")}
    checks = {"persistent: true strategy succeeds": out["persistent"]["true_strategy"]["stage"] == "success",
              "decaying: true strategy fails validation": out["decaying"]["true_strategy"]["stage"] == "failed validation",
              "none: true strategy fails": out["none"]["true_strategy"]["stage"] != "success",
              "no edge after development: no random strategy succeeds": tot["successes"] == 0}
    rep = {"worlds": out, "noise_total": tot, "checks": checks, "passed": all(checks.values()), "summary": f"{sum(checks.values())}/{len(checks)}"}
    json.dump(rep, open(os.path.join(root, "report.json"), "w"), indent=1)
    print(json.dumps({"noise_total": tot, "checks": checks, "summary": rep["summary"]}))
    sys.exit(0 if rep["passed"] else 1)
