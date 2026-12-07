# Hand-off: a web interface for natural-language backtests

Goal: a web page where Sasha types a strategy idea in plain language ("long coins whose funding turned negative
this week, short the ones with the highest funding, rebalance daily") and gets a backtest back: the strategy the
idea became, an equity curve, yearly results, costs and funding, and the robustness checks.

This document is everything a new session needs. Read it fully before writing code.

## What already exists (this repo)

**The backtester** (`src/bt/`), audited on 2026-12-07 (`research/audit/`): the engine matched an independent loop
simulator to 1e-15 on real data. Lookahead and poison tests passed on 241 formulas. Stored prices and funding match
the Binance and Hyperliquid APIs. Use it as is; don't re-implement any of it.

- `bt.api.backtest(strategy, data_spec, execution, store, frm, to, panel=None)` returns
  `{"metrics", "ledger", "cx", ...}`. `metrics` holds net %/yr, Sharpe, t-stat, cost, funding, turnover and more.
  `ledger.bars` holds the per-bar gross, fees, slippage, funding and net, with `phase` = build | measure.
  - Use `backtest`, not `bt.api.run`: `run` records every result in the governance registry.
  - Build the panel once per dataset with `bt.data.panel.build(store, data_spec)` and pass it in: building one takes
    5 to 60 seconds; a backtest on a ready panel takes about 1 to 10 seconds.
- **Strategy format:** JSON with schema `src/bt/schemas/strategy.schema.json`, loaded with `bt.strategy.load(dict)`.
  - Fields: `bar`, `universe`, `signal` (an expression, a model, or none), `portfolio` (`top_bottom`, `basket`, or
    `pair`; `hold_bars`, `gross`, a hedge), and `risk`.
  - **Formula language:** documented in `src/bt/strategy/expr.py`. The feature library is in
    `src/bt/features/library.py`, and the feature docs are `FEATURE_DOC` in `src/pilot/catalog.py`.
- **Prompt reference:** `pilot.catalog.reference()` and `pilot.loop.system_for(cfg)` build the full reference text
  (formula language, features, portfolio types, universe filters) that the research council's models are prompted
  with. That text is the system prompt for the "idea → strategy JSON" step.
- **Turning an answer into a checked strategy:**
  - `pilot.proposers._json(text)` pulls the JSON out of a model's answer.
  - `pilot.loop.Pilot.check(strategy)` validates a strategy before it runs.
  - `pilot.council.Council.vet` repairs a broken answer with a second model call.
- **Model calls:** `pilot.llm.Client({"id": ..., "key_file": ...})` calls OpenRouter. The model ids in use are in
  `pilots/council_wf_2.json` → `council`.
- **Robustness checks:** `pilot.loop.fold_check` (profit in each calendar year). `bt.api.backtest` takes the
  execution variants used as checks: `cost_multiplier` 2, and `fill.delay_bars` 1 (trades one bar late).
- **Costs:** `specs/exec/hl_measured.json` charges a 4.5 bps taker fee and 5.9 bps slippage on every trade, plus funding.
  `taker_impact` (size-dependent costs, needing `capital_usd`) also exists.

## Data (on the VPS only)

- Store: `~/algopipe-research/btstore` (about 15 GB of data plus caches).
- Data specs to use, from `pilots/council_wf_2.json` → `data`:
  - `hl_dev`: Hyperliquid 4h, 2023-06 to 2026-06; open interest, premium and spread inputs; the Binance perp joined
    as `bn`.
  - `bn_dev`: Binance 4h, 2020-12 to 2026-06.
  - `bn1d_dev`: Binance daily, 2020-06 to 2026-06.
  - `hl1d_dev`: Hyperliquid daily.
- **Do not backtest June to November 2026 by default.** Those months are the research pipeline's hidden validation
  window: every look at them makes its verdicts less trustworthy. Default the interface to the periods above, which
  end 2026-06-01. If the user explicitly asks for recent months, allow it with a visible warning that the result
  should not feed into the pipeline's research.

## The VPS: shared, so be careful

- **Access:** `ssh -i ~/.ssh/claude_vps sasha@65.109.3.27`, through the Mac bridge (device_bash), the same as in the
  research session. The user's other SSH keys are off-limits.
- **Hardware:** 8 cores, 15 GB RAM, about 300 GB disk (about 130 GB free).
- **Already running there:** research campaigns (`~/algopipe`, `python -m pilot council ...`) and paper trading
  (`~/algopipe-paper`, a cron job every 5 minutes).
  - Don't `git pull` in `~/algopipe` while a campaign runs: a changed `src/bt` stops it (fingerprint check).
  - Don't touch `~/algopipe-paper`.
  - Use your own checkout, e.g. `~/algopipe-web`.
  - Watch memory: a panel uses 0.5 to 2 GB. Keep at most one or two panels in memory, or cap the worker count.
- **Secrets:** the OpenRouter key is at `~/.config/algopipe/openrouter.key` (chmod 600). Never print or commit it.
- **Serving the page:** nothing is exposed publicly today. Either bind to localhost and use an SSH tunnel, or ask
  Sasha before opening a port. If you open one, put authentication on it: the page spends OpenRouter credit.

## Suggested shape (adjust as you see fit)

1. **Backend:** FastAPI in `src/webui/`.
   - `POST /idea` with `{text, timeframe?, period?}`: the model turns the idea into strategy JSON (system prompt from
     `system_for`), the strategy is checked (and repaired once on error), backtested on the cached panel, and the
     run returns metrics, a daily equity series, years, costs and funding, plus the robustness variants.
   - `GET /runs` lists earlier runs from a small SQLite table or JSONL file in `~/algopipe-web/runs`.
2. **Frontend:** one page with a text box, the generated strategy (editable JSON, re-run on edit), the equity curve,
   a yearly bar chart, a metrics table, and a plain-language explanation of what the strategy does (a second short
   model call).
3. **Tests:** run the existing suite (`python -m pytest tests -q`: 306 pass). Add API tests on the golden fixture data
   in `tests/fixtures`, so they need neither the VPS nor model calls; `tests/unit/test_council.py` shows how to fake
   model clients.

## Context worth knowing

- Fifteen research campaigns found one validated strategy, council-tf-11 #16, which is now paper trading.
  Development results are optimistic; treat a good backtest as a hypothesis, not a strategy.
- The screen and horizon profile measure long-minus-short spreads in simple returns (fixed in the audit; log returns
  overstated shorting volatile coins). Use simple returns in anything you add.
- Repo: `github.com/sasha52653/algopipe` (branch `main`).
