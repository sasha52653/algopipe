"""Speed check against the design target: five years of 4h bars, 100 instruments, under 10 s once the panel is built.
  python scripts/bench_engine.py"""
import json, sys, time
import numpy as np, pandas as pd
from bt.data.panel import Panel
from bt.features import Context
from bt.strategy import portfolio as PF
from bt.strategy.build import _post
from bt.engine import simulate

T, N = 5 * 365 * 6, 100; rng = np.random.default_rng(0)
times = pd.Timestamp("2021-01-01 04:00", tz="UTC").value + 4 * 3600 * 10**9 * np.arange(T, dtype=np.int64)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0)); vol = rng.uniform(1e4, 1e6, (T, N))
fields = {"close": close, "open": close, "high": close * 1.01, "low": close * 0.99, "volume": vol, "funding": rng.normal(0, 1e-4, (T, N))}
pn = Panel(times, tuple(f"x:perp:{i:03d}" for i in range(N)), "4h", fields)
out = {}
for book in ("top_bottom", "bucket_neutral"):
    t0 = time.time()
    from bt.data.universe import eligible
    cx = Context(pn, eligible(pn, {"min_adv_usd": 1e6, "min_history_days": 30, "min_active_share": 0.9, "exclude": ["x:perp:000"]}), "x:perp:000")
    score = np.where(cx.universe, rng.normal(size=(T, N)), np.nan)
    score = _post(score, [{"op": "demean_within", "by": "vol_bucket", "params": {"n": 5}}], cx)
    if book == "top_bottom":
        Wt = PF.top_bottom(score)
    else:
        Wt = PF.bucket_neutral(score, cx.get("vol_bucket", n=5), cx.get("sigma"), {"btc": cx.get("beta_btc2"), "alt": cx.get("beta_alt2")})
    L = simulate(Wt, 18, times, pn.instruments, close, cx.get("ret"), fields["funding"], np.full(N, 4.5e-4), np.full(N, 3e-4), 200, T)
    out[book] = round(time.time() - t0, 2)
out["target_seconds"] = 10; out["passed"] = all(v < 10 for k, v in out.items() if k in ("top_bottom", "bucket_neutral"))
print(json.dumps(out)); sys.exit(0 if out["passed"] else 1)
