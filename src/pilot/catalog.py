"""The strategy language as the proposing model sees it: written once here, with the feature list and the schema's
universe filters generated from the code, so the prompt cannot drift from what bt accepts."""
from __future__ import annotations
import inspect, json, os
from bt.features import FEATURES
from bt.strategy.expr import ARITY, CS, TS, EL, MAX_DAYS, MAX_NODES, MAX_DEPTH

# one line for features whose code has no docstring (the code is the reference; these follow it exactly)
DESCRIBE = {
    "mom": "log return over `bars` bars divided by sigma x sqrt(bars) (volatility-scaled momentum)",
    "res": "like mom, after removing beta_factor x the factor's move over the same bars (residual momentum)",
    "volr": "std of log returns over 2 days / over 14 days (short-term volatility ratio)",
    "vsurge": "log(mean dollar volume over 1 day / over 7 days)",
    "cloc": "close location in the high-low range of the last `bars` bars, minus 0.5 (-0.5 at the low, +0.5 at the high)",
    "pvcorr": "7-day correlation of log return with the change in log dollar volume",
    "range": "mean log(high/low) over 1 day divided by sigma",
    "beta": "same as beta_factor()",
    "logadv": "log of 7-day average daily dollar volume",
    "logsig": "log(sigma)",
    "mkt": "the factor's (BTC's) volatility-scaled return over `bars` bars, the same value for every instrument",
    "alt": "universe average of mom(bars), the same value for every instrument",
    "mkt_volr": "the factor's volr, the same value for every instrument",
    "dow": "day of the week of the bar's close, UTC: 0 Monday to 6 Sunday (the same for every instrument); use in where(), e.g. where(dow() >= 5, x, 0/0)",
    "hour": "hour of the bar's close, UTC, 0 to 23 (the same for every instrument)",
    "disp": "cross-sectional std of 1-bar log returns (1-day mean) / median sigma, the same for every instrument",
    "tbi": "taker-buy imbalance over `bars` bars: (2 x taker-buy volume - volume) / volume, in [-1, 1]",
    "tbi_chg": "tbi over 1 day minus tbi over 7 days",
    "cnt_z": "log(trade count / its 7-day mean)",
    "size_z": "log(volume per trade) minus its 7-day mean",
    "funding_ann": "funding rate over the last `bars` bars, annualized (positive = longs pay shorts)",
    "dollar_volume": "volume x close of the bar",
    "ls_ratio": "log of Binance's long/short ratio, kind 'accounts' (all accounts with a position), 'top_accounts' or 'top_positions' (the top 20% of traders by margin, by accounts or by position size); > 0 more long (data with the positioning table: Binance only)",
    "ls_chg": "change of the log long/short ratio (kind as ls_ratio) over `bars` bars (positioning table)",
    "taker_ls": "mean over `bars` bars of log(taker buy volume / taker sell volume) from Binance's hourly positioning snapshots (positioning table)",
    "liq": "liquidated notional on Hyperliquid over `bars` bars as a share of dollar volume; side 'long' (longs liquidated: forced selling), 'short' (forced buying) or 'net' (data with the hl_flow table: Hyperliquid, from mid-2025)",
    "open_flow": "Hyperliquid taker notional opening longs minus opening shorts over `bars` bars, as a share of dollar volume (hl_flow table)",
    "close_flow": "Hyperliquid taker notional closing shorts (buying) minus closing longs (selling) over `bars` bars, as a share of dollar volume (hl_flow table)",
    "unlock_days": "days until the coin's next scheduled token unlock (cliff) of at least min_size of the supply unlocked before it; kind 'any', 'insider' (team, investors, private sale) or 'other'; missing when none is scheduled or the coin has no documented schedule (data with the unlocks table only; a schedule is known ahead, so it looks at future dates)",
    "unlock_since": "days since the coin's last scheduled unlock of at least min_size (kind as unlock_days); missing before the first",
    "unlock_size": "total size of the coin's scheduled unlocks in the next `days` days, as a fraction of the supply unlocked before (0 when none; missing without a documented schedule)",
    "fund_gap": "funding here minus funding on the same coin on Binance, summed over `bars` bars (4h Hyperliquid, whose data joins Binance as 'bn')",
    "px_gap": "log(close here / close of the same coin on Binance): the price gap between the venues (4h Hyperliquid)",
    "oi_chg": "change in log open interest (in coins) over `bars` bars (Hyperliquid's own with the asset_ctx table; Binance's from the positioning table, on Binance data or a Binance join)",
    "oi_turn": "log(open interest in dollars / 24h dollar volume) (Hyperliquid asset_ctx, or Binance positioning with Binance volume)",
    "spread": "log mean impact spread in bps over `bars` bars, the cost of trading a standard size (Hyperliquid, asset_ctx)",
    "spread_chg": "spread(bars) minus the log mean spread over `long` bars (> 0: liquidity drying up) (Hyperliquid, asset_ctx)",
    "prem": "mean premium of the perp over its oracle price over `bars` bars (Hyperliquid, asset_ctx)",
    "lret": "log return of the bar",
}
HIDDEN = {"factor_ret", "alt_ret"}                  # per-bar series used by the metrics; not useful as signals


def features() -> str:
    rows = []
    for name in sorted(FEATURES):
        if name in HIDDEN:
            continue
        fn = FEATURES[name]["fn"]; sig = inspect.signature(fn)
        ps = [f"{p.name}={p.default!r}" if p.default is not inspect.Parameter.empty else p.name for p in list(sig.parameters.values())[1:]
              if p.kind is not inspect.Parameter.VAR_KEYWORD]
        if name == "xr":
            ps = ["name='<feature>'", "<that feature's params>"]
        doc = DESCRIBE.get(name) or (fn.__doc__ or "").strip().split("\n")[0]
        rows.append(f"- {name}({', '.join(ps)}): {doc}")
    return "\n".join(rows)


def universe_keys() -> str:
    path = os.path.join(os.path.dirname(inspect.getfile(FEATURES[next(iter(FEATURES))]["fn"])), "..", "schemas", "strategy.schema.json")
    u = json.load(open(path))["properties"]["universe"]["properties"]
    return ", ".join(f"{k} ({v.get('type', 'enum')})" for k, v in u.items() if k not in ("venue", "kind", "sample", "include", "exclude"))


ML_LIMITS = {"max_columns": 80, "label_bars": (3, 42), "demean_buckets": (3, 10),
             "lightgbm": {"n_estimators": (10, 500), "learning_rate": (0.005, 0.2), "num_leaves": (2, 63), "max_depth": (1, 8),
                          "min_child_samples": (100, 100000), "colsample_bytree": (0.2, 1.0), "subsample": (0.3, 1.0), "subsample_freq": (0, 10), "reg_lambda": (0.0, 1000.0)},
             "ridge": {"alpha": (1e-6, 1e6)}}
FEATURE_SETS = {"portable64": "64 raw inputs: momentum and BTC-residual return at 4h..30d lookbacks, volume, range, close location, "
                               "beta, liquidity and volatility, each also as a cross-sectional rank; market and alt-index returns, "
                               "volume and dispersion; taker-buy imbalance, trade-count and trade-size flow (from Binance bars)",
                "portable64_ctx": "76 inputs: portable64 plus Hyperliquid open interest change over 1, 3 and 7 days, open interest "
                                  "per unit of volume, impact spread and its change, each also as a rank (Hyperliquid data only)"}
LABELS_SHOWN = {"fwd_ret": "the forward log return over `bars` bars (vol_scaled: divided by sigma x sqrt(bars))",
                "resid2_fwd": "the forward log return over `bars` bars minus its beta to BTC and to the alt index (market-neutral), vol-scaled"}


def ml_reference(ml: dict) -> str:
    lg = ", ".join(f"{k} {a:g}..{b:g}" for k, (a, b) in ML_LIMITS["lightgbm"].items())
    return f"""
Model signal (a learned model instead of one formula):
  {{"type": "model", "model_spec": {{"type": "lightgbm" | "ridge", "params": {{...}},
     "features": {{"set": "portable64", "columns": [["<name>", "<feature>", {{<params>}}], ["<name>", "expr", {{"expr": "<formula>"}}], ...]}},
     "label": {{"name": "fwd_ret" | "resid2_fwd", "bars": H, "vol_scaled": true, "clip": 4,
               "demean_within": {{"feature": "vol_bucket", "params": {{"n": 5}}}}}}}}, "post": [<steps>]}}
  The model learns to predict the label from the columns (registered features, or formulas in the language above, which
  is how promising formulas become inputs); its prediction is the signal, then the portfolio as usual. Labels:
  {'; '.join(f'{k}: {v}' for k, v in LABELS_SHOWN.items())}.
  It is retrained every {ml['refit']['every']} on all earlier data (walk-forward) from {ml['refit']['from'][:10]}, so its development
  results start there; each model takes minutes to evaluate, so propose one when several inputs already look useful.
  Feature sets (one name gives many raw inputs; "columns" can add more, or be used alone): {'; '.join(f'{k}: {v}' for k, v in FEATURE_SETS.items())}.
  Broad raw inputs let the model find the structure; a few hand-written formulas fixed in advance mostly repeat what a
  formula strategy can do. demean_within (optional): the label is demeaned within buckets of a feature (vol_bucket,
  n {ML_LIMITS['demean_buckets'][0]}..{ML_LIMITS['demean_buckets'][1]}), so the model ranks coins against others of similar volatility.
  Limits: at most {ML_LIMITS['max_columns']} columns in all (a set counts its columns), label bars {ML_LIMITS['label_bars'][0]}..{ML_LIMITS['label_bars'][1]};
  lightgbm params: {lg}; ridge params: alpha (shrinkage). Training data, seeds and refits are set by the harness
  (training uses {ml.get('train_note', 'the development data')})."""


def reference(ml: dict | None = None) -> str:
    fn = lambda s: ", ".join(f"{n}({', '.join('x' if i == 0 else 'n' for i in range(ARITY.get(n, 1)))})" for n in sorted(s))
    return f"""STRATEGY FILE (JSON). One strategy = one object:
{{"schema": "strategy/1", "name": "<short name>", "bar": "4h",
 "universe": {{"venue": "binance", "kind": "perp", <filters>}},
 "signal": {{"type": "expression", "expr": "<formula>", "post": [<optional steps>]}},
 "portfolio": {{...}},
 "risk": [<optional rules>]}}

Universe filters (all optional; an instrument must pass every one at a bar to be eligible): {universe_keys()}.
  min_adv_usd + adv_days: average daily dollar volume; min_history_days: days since its first bar; min_active_share +
  active_days: share of bars with volume; top_n_by_adv: the N most liquid; min_age_days / max_age_days: days since
  listing (listing strategies); min_dollar_volume_24h. BTC, the market factor (the hedge leg of a basket), is in the universe like any other coin when it passes the filters.

Signal: "expression" (a formula, below) or "none" (only for a basket, whose members come from portfolio.when).
  post steps, applied in order after the formula: {{"op": "rank"}}, {{"op": "zscore"}}, {{"op": "demean"}},
  {{"op": "clip", "lo": x, "hi": y}}, {{"op": "demean_within", "by": "<feature>", "params": {{...}}}}.
  The signal is set to NaN outside the universe; NaN means no opinion (never traded).

Formula language: numbers, + - * /, comparisons (< <= > >= == !=), parentheses, feature calls with keyword parameters
  (e.g. mom(bars=42)), field('close'|'open'|'high'|'low'|'volume'|'quote_volume'|'trades'|'taker_buy_volume'|'funding').
  Cross-sectional (across the universe at each bar): {fn(CS)}
     rank(x) is the percentile rank minus 0.5, so it runs from -0.5 (lowest) to +0.5 (highest) with 0 at the median: the upper
     half is rank(x) > 0, the top fifth rank(x) > 0.3 (NOT > 0.8), the bottom fifth rank(x) < -0.3; xr(...) the same; top(x, n)/bottom(x, n) are 1 for the n largest/smallest, else 0;
     winsor(x, q) clips at the q and 1-q quantiles; demean_within(x, group) demeans within groups of a bucket feature
     (at most 64 distinct values, e.g. vol_bucket; a continuous feature is an error).
  Time-series (per instrument, windows in bars; 6 bars = 1 day): {fn(TS)}; mean/std/sum take an optional third
     argument min_periods; corr(x, y, n).
  Element-wise: {fn(EL)}; where(cond, a, b); conditions treat NaN as false.
  Limits: at most {MAX_NODES} nodes, depth {MAX_DEPTH}, windows up to {MAX_DAYS} days ({MAX_DAYS * 6} bars).
  Every value at bar T uses only data up to the close of T (the engine guarantees it; you cannot look ahead).

Features (call by name with keyword parameters; windows `bars` are 4h bars, `days` are days):
{features()}

Portfolio (positions are weights on a fixed capital of 1; gross = sum of absolute weights):
  top_bottom: {{"type": "top_bottom", "n_long": L, "n_short": S, "gross": 1.0, "weight": "equal", "hold_bars": H,
     "min_names": M}} - equal weights: long the L highest signals, short the S lowest; no book when fewer than M
     instruments have a signal. One-sided books (L or S = 0) put the whole gross on one side.
     Optional "keep": K is a NO-TRADE BAND: a name already in the book stays while it still ranks within the top (bottom)
     L + K, and only the places it leaves are refilled. Same number of names, far less trading when the ranking shuffles
     near the cut-off; K about equal to L typically halves turnover. Use it (with "hold_bars": 1 or a short hold) when a
     signal ranks coins well but costs take most of the gross return.
  basket: {{"type": "basket", "side": "long"|"short", "gross": g, "weight": "equal", "hold_bars": H, "when": "<formula>",
     "exclude_after_rise": {{"pct": p, "bars": n}}, "hedge": {{"instrument": "factor"|"majors", "ratio": r}}}} - equal
     weights on every eligible instrument where `when` is true; optional squeeze guard (a member that rose more than p
     over n bars is dropped) and hedge with the factor (BTC) or the 10 most liquid coins.
  pair (two exchanges, 4h Hyperliquid only): {{"type": "pair", "join": "bn", "by_sign": true, "size": 1.0, "hold_bars": H,
     "when": "<formula>"}} with an expression signal - for each eligible coin where `when` is true and the signal is not
     zero, the Hyperliquid perp is held at -sign(signal) x size/n and the same coin's Binance perp at +sign(signal) x
     size/n (n = coins that could be paired so far): a hedged position with no market exposure that earns the funding
     difference (fund_gap) and the convergence of the price gap (px_gap), and pays both venues' fees and funding. A
     positive signal shorts Hyperliquid and buys Binance. Without by_sign the legs are short Hyperliquid, long Binance.
  Only weight "equal" is available.
  hold_bars H: each bar a new sub-book is decided; the position is the average of the last H sub-books (staggered).
  A sub-book decided at a bar's close trades at that close.

Risk rules (optional list; a stop needs hold_bars >= 2): {{"rule": "stop", "side": "long"|"short"|"both", "sigma": k | "pct": p, "check": "close"|"intrabar",
     "cooloff_bars": n}}, {{"rule": "vol_target", "annual_vol": v, "lookback_days": d, "max_scale": m}},
  {{"rule": "take_profit", ...}} (the same keys as a stop: the lot closes after a FAVOURABLE move of the threshold from entry; intrabar: filled at the
  target), {{"rule": "trailing_stop", ...}} (the same keys: an adverse move of the threshold from the lot's best price since entry),
  {{"rule": "kill_switch", "drawdown_pct": p, "resume_after_bars": n}}, {{"rule": "max_weight", "per_instrument": w}},
  {{"rule": "max_gross", "gross": g}}. Fractions throughout (0.1 = 10%).

Costs and funding are charged by the engine: taker fee + slippage on every trade, funding paid or received on every
position. A strategy that trades every bar pays a lot; hold_bars and slower signals reduce turnover.""" + (ml_reference(ml) if ml else "")


EXAMPLES = [
    {"schema": "strategy/1", "name": "Short-term reversal, volatility-scaled", "bar": "4h",
     "universe": {"venue": "binance", "kind": "perp", "min_adv_usd": 5000000, "adv_days": 7, "min_history_days": 30},
     "signal": {"type": "expression", "expr": "-mom(bars=6)"},
     "portfolio": {"type": "top_bottom", "n_long": 10, "n_short": 10, "gross": 1.0, "weight": "equal", "hold_bars": 6, "min_names": 30}},
    {"schema": "strategy/1", "name": "Funding carry: short the most expensive to hold", "bar": "4h",
     "universe": {"venue": "binance", "kind": "perp", "top_n_by_adv": 60, "adv_days": 7},
     "signal": {"type": "expression", "expr": "-rank(funding_ann(bars=18)) + 0.5 * rank(mom(bars=42))"},
     "portfolio": {"type": "top_bottom", "n_long": 8, "n_short": 8, "gross": 1.0, "weight": "equal", "hold_bars": 18, "min_names": 30},
     "risk": [{"rule": "stop", "side": "both", "sigma": 3, "check": "close", "cooloff_bars": 12}]},
]
