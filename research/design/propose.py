"""Model design round: the members' proposals, validated and selected before anything is fitted (protocol.json).
Usage: propose.py pilots/council_tf_11.json OUT_DIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelc"))
import improve2 as I2
import common as CM
from pilot.loop import Pilot
from pilot import catalog as C, llm
from bt import train as TR

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = "f47bab7d8e362633"                                                  # the baseline's frozen fit (through 22 November), for the importance table

BRIEF = """You are a quantitative researcher improving ONE learned trading model. You propose changes to its design; a fixed harness fits and judges them. Nothing you write is traded.

THE STRATEGY. Crypto perpetuals on Hyperliquid (and, for testing, Binance), 4-hour bars. Every bar a LightGBM model scores each of the 100 most traded coins; the book is long the 5 highest and short the 5 lowest scores, equal weight, each position held 18 bars (3 days, staggered so a sixth of the book turns over per day). A round trip costs about 21 bps (4.5 fee + 5.9 slippage a side) plus funding while held. Shorts that move 2.5 sigma against the book are stopped.

THE MODEL (the baseline you change):
{spec}
Its 64 inputs ("portable64"): for each look-back 4h, 12h, 1d, 3d, 7d, 14d the coin's volatility-scaled return (mom) and its return net of BTC (res); volr (volume relative to its mean), vsurge, cloc over 1d and 7d (close location in the range), pvcorr (price-volume correlation), range, beta, logadv (liquidity), logsig (volatility); each of those also as a cross-sectional rank (xr_...); market context (BTC and alt-index returns over 4h, 1d, 7d, market volume, dispersion); taker-buy imbalance over 4h, 1d, 3d, 7d, its change, trade-count and trade-size z-scores, each also ranked.
The label: the coin's return over the next 18 bars net of its betas to BTC and to the alt index, NET OF THE FUNDING a long pays over those bars, divided by its volatility, demeaned within 5 volatility buckets, clipped at 4.
Training: all earlier rows, refit every 90 days, 8 seeds averaged. You cannot change the universe, costs, seeds, refit schedule, training data or the stop.

WHICH INPUTS THE FITTED MODEL USES (share of total gain, the fit through 22 November 2026):
{importance}

WHAT HAS BEEN TRIED (net %/yr, t, max drawdown %, funding paid %/yr). Two sets: Hyperliquid Oct 2024 to Nov 2026, and Binance restricted to Hyperliquid's coins Aug 2024 to Nov 2026.
  plain label (the earlier model)          HL +54.9, 2.82, 25.4, 18.0 | BN +23.2, 1.53, 25.6, 15.4
  THE BASELINE (label net of funding+stop) HL +65.3, 3.61, 19.9, 11.8 | BN +26.7, 1.89, 18.1, 11.8
  refit every 30 days instead of 90        HL +63.0 (vs 54.9), drawdown 28.8 | BN +24.3: no reliable gain
  train only on coins listed on Hyperliquid HL +35.7 | BN +32.8: worse on Hyperliquid
  score minus expected funding (a post step) HL +28.8 | BN +23.5: worse
  hold 5 days instead of 3                 HL +46.6 | BN +23.6: worse
  no-trade band (a held name stays while in the top 10) cost -0.6 points, BN net lower: not adopted
  volatility target 35%                    more return only through more risk; drawdown higher on both: not adopted
  16 seeds instead of 8                    +4 on HL, +1 on BN on the plain label; nothing on the baseline
By year on Hyperliquid the baseline earned -7% (Oct-Dec 2024), +57% (2025), +92% (2026). Trading costs are about 21%/yr and funding 12%/yr against about 98%/yr before costs.
Separately, 1,200 single-rule ideas (momentum, reversal, funding carry, liquidation rebounds, open interest, premium) were tested one by one on this data: 68 held on development and 3 survived the following months. So do NOT propose a rule; propose what lets the MODEL use weak information better.

HOW YOUR PROPOSALS ARE JUDGED. Each candidate is fitted once and compared with the baseline day by day on (1) Binance, June 2021 to November 2026 (5.4 years, the discovery set): its net return must be higher with a paired t of at least 2.4; and (2) Hyperliquid, October 2024 to November 2026: its net return must not be lower. A change worth +10 %/yr on two years cannot be told from luck, which is why the long Binance history decides. Only the first 2 valid candidates you list are tested, so ORDER THEM by your own conviction. Six candidates are tested in all (three members).

WHAT A CANDIDATE MAY CHANGE (one coherent idea per candidate; "change" takes these keys only):
  "add_columns": up to 6 new inputs, each ["name", "<feature>", {{params}}] or ["name", "expr", {{"expr": "<formula>"}}], built ONLY from prices, volume, taker flow and funding (they must exist on both exchanges: no open interest, liquidations, premium, spread, long/short ratios, external tables). Give raw quantities and let the trees find the structure; a ranked version is xr(name='<feature>', <params>) for a registered feature or rank(<formula>) inside a formula.
  "drop_columns": names of inputs to remove (from the 64 above, e.g. "mom_4h", "xr_tbi_7d", "mkt_7d").
  "label": any of {{"bars": 6..42, "clip": number, "demean_within": {{"feature": "vol_bucket", "params": {{"n": 3..10}}}} or null}}. It stays net of funding and market-neutral.
  "params": LightGBM parameters ({lgb}); or "model_type": "ridge" with "params": {{"alpha": x}}.
  "portfolio": any of {{"n_long": 3..15, "n_short": 3..15, "hold_bars": 6..42, "weight": "equal" | "inverse_vol" | "signal"}}.

REFERENCE (the formula language and the registered features):
{reference}

Answer with one JSON object and nothing else:
{{"candidates": [{{"id": "<short_snake_case>", "idea": "<the economic or statistical reason, 2-4 sentences: what information or what error this addresses>", "expects": "<what should change in the results and why it should hold on both exchanges>", "change": {{...}}}}, ... exactly 3, best first]}}"""

REPAIR = """Some of your candidates could not be used:
{errors}
Give replacements or corrections for those (same answer format, only the corrected candidates, in your order of preference)."""

MEMBERS = [{"role": "sonnet", "id": "anthropic/claude-sonnet-5.5", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}},
           {"role": "astra", "id": "openai/gpt-6.3-astra", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}},
           {"role": "opus", "id": "anthropic/claude-opus-5.5", "max_tokens": 24000, "reasoning": {"enabled": True, "effort": "high"}}]


def importance(store_root, cols):
    import lightgbm as lgb
    d = os.path.join(store_root, "models", FROZEN); g = None
    for f in sorted(os.listdir(d)):
        if f.startswith("booster"):
            v = lgb.Booster(model_file=os.path.join(d, f)).feature_importance("gain"); g = v if g is None else g + v
    g = g / g.sum(); o = np.argsort(-g); names = [c[0] for c in cols]
    top = ", ".join(f"{names[i]} {g[i]:.1%}" for i in o[:20]); low = ", ".join(names[i] for i in o[-14:])
    return f"  the 20 largest: {top}\n  the 14 smallest (together {g[o[-14:]].sum():.1%}): {low}"


def parse(text):
    a = text.strip()
    if a.startswith("```"):
        a = a.strip("`"); a = a[a.find("{"):]
    return json.loads(a[a.find("{"):a.rfind("}") + 1])["candidates"]


def main(cfg_path, out_dir):
    out_dir = os.path.expanduser(out_dir); os.makedirs(out_dir, exist_ok=True)
    cfg = I2.config(cfg_path, "hl"); cfg["name"] = cfg["campaign"] = "model-design-1"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); P.use("4h")
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json")); base = I2.variant(ref, "c5_netfund_stop", {})
    filled = P.ml_fill(base); cols = filled["signal"]["model_spec"]["features"]["columns"]
    uni = {k: v for k, v in base["universe"].items() if k not in ("venue", "kind")}
    cxs = {k: P.sess.context(k, {"universe": uni}) for k in ("hl_dev", "bn_dev")}

    def check(c):
        """None, or why the candidate cannot be tested."""
        try:
            if not isinstance(c.get("id"), str) or not c.get("idea") or not isinstance(c.get("change"), dict):
                return "needs id, idea and change"
            f = CM.fill(P, CM.apply(base, c["change"]))
            for name, feat, p in [tuple(x) for x in (c["change"].get("add_columns") or [])]:
                for k, cx in cxs.items():
                    keep = set(cx.cache)
                    try:
                        v = np.asarray(TR.values(cx, feat, p), float)
                    finally:
                        for q in [q for q in cx.cache if q not in keep]:
                            del cx.cache[q]
                    share = float(np.isfinite(v[cx.universe]).mean()) if cx.universe.any() else 0.0
                    if share < 0.5:
                        return f"column {name}: a value on only {share:.0%} of the coin-bars of {k.split('_')[0]} (needs data that exists on both exchanges)"
                    if np.nanstd(v[cx.universe]) == 0:
                        return f"column {name}: constant"
        except Exception as e:                                                # noqa: BLE001
            return f"{type(e).__name__}: {str(e)[:400]}"
        return None

    system = BRIEF.format(spec=json.dumps({k: base[k] for k in ("universe", "signal", "portfolio", "risk")}, indent=1), importance=importance(P.store.root, cols),
                          lgb=", ".join(f"{k} {a:g}..{b:g}" for k, (a, b) in CM.LGB.items()),
                          reference=C.reference(None).split("Features (call by name", 1)[0] + "Features (call by name" + C.reference(None).split("Features (call by name", 1)[1])
    open(os.path.join(out_dir, "prompt.txt"), "w").write(system)
    key = cfg["model"]["key_file"]; calls, allp, picked, seen = [], [], [], set(); spent = 0.0
    for m in MEMBERS:
        cl = llm.Client(dict(m, key_file=key)); good = []
        user = "Give your 3 candidates."
        for attempt in range(2):
            try:
                r = cl.chat(system, user)
            except Exception as e:                                            # noqa: BLE001
                print(m["role"], "call failed", str(e)[:200], flush=True); break
            spent += r["cost"]; calls.append({"member": m["role"], "attempt": attempt, **{k: r[k] for k in ("cost", "prompt_tokens", "completion_tokens", "seconds", "finish")}})
            open(os.path.join(out_dir, f"answer_{m['role']}_{attempt}.txt"), "w").write(r["text"])
            try:
                cands = parse(r["text"])
            except Exception as e:                                            # noqa: BLE001
                cands = []; print(m["role"], "unreadable answer", str(e)[:120], flush=True)
            errs = []
            for c in cands:
                why = check(c); allp.append({"member": m["role"], "attempt": attempt, **c, "error": why})
                (errs.append(f"- {c.get('id')}: {why}") if why else good.append(c))
            print(m["role"], "attempt", attempt, "valid", len(good), "errors", len(errs), f"${r['cost']:.2f}", flush=True)
            if len(good) >= 2 or not (errs or not cands):
                break
            user = "Your earlier answer:\n" + r["text"][:20000] + "\n\n" + REPAIR.format(errors="\n".join(errs) or "- the answer was not the JSON object asked for")
        n = 0
        for c in good:
            k = json.dumps(c["change"], sort_keys=True)
            if n < 2 and k not in seen:
                seen.add(k); n += 1; picked.append({"member": m["role"], "name": f"{m['role']}_{n}_{c['id']}"[:60], **c})
    json.dump({"spent": round(spent, 2), "calls": calls, "proposals": allp, "selected": picked}, open(os.path.join(out_dir, "candidates.json"), "w"), indent=1)
    print("SELECTED", [p["name"] for p in picked], f"spent ${spent:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
