# algopipe

Strategy research pipeline. The first module is `bt`, a deterministic backtester that runs strategies given as JSON files,
for both historical tests and paper trading.

Status: phases 1 (data), 2 (core engine), 3 (strategy JSON), 4 (validation) and 5 (event engine) built and accepted on 2026-11-30. Phase 6 (paper, portfolio) is not started. A pilot of the LLM strategy search (`src/pilot`) is built (1 Dec 2026).

## Quick start

```bash
pip install -e ".[dev]" && pytest -q                  # unit tests
export BT_STORE=/path/to/store
bt data sync --source hyperliquid_api --tables instruments,bars,funding --bar 4h
bt data sync --source binance_archive --tables bars,funding --bar 4h --instruments SOLUSDT --month-from 2026-09 --month-to 2026-10
bt data snapshot my-snapshot                          # freeze the store; runs name a snapshot
bt data check my-snapshot --venue hyperliquid --bar 4h
bt check specs/hl_4h.json                             # validate a spec file against its schema

bt scores import preds.npz --prefix hl:perp:          # external predictions -> scores_id for a strategy file
bt run specs/strategies/hl_top5_modelC.json --data specs/hl_4h.json --exec specs/exec/research.json \
       --from "2025-03-12 04:00" --report             # one backtest; writes runs/<run_id>/ and a line in runs/registry.jsonl
bt run specs/strategies/hl_top5_stop_modelC.json --data specs/hl_4h.json --exec specs/exec/maker.json \
       --from "2025-03-12 04:00"                      # a stop rule or maker fills: routed to the event engine (--engine to force)
bt report <run_id>                                    # runs/<run_id>/report/report.html (+ daily.csv, monthly.csv)
bt report <run_id> --baseline <run_id>                # single-instrument runs also get chart.html (price, averages in the
                                                      # rule, every trade, P&L vs the baseline run), trades.csv, fills.csv, bars.csv
bt registry list | show <run_id> | trials <family>
bt model import seed0.txt seed1.txt --features portable64 --trained-through "2026-11-22 08:00"   # -> model_id

bt validate specs/strategies/listing_short_base.json --exec specs/exec/research.json --scheme specs/validation/listing_study.json \
    --data binance_dev=specs/data/binance_dev_research.json --data binance_confirm=specs/data/binance_confirm_research.json \
    --data hl=specs/data/hl_4h_research.json       # exit 0 pass, 1 fail, 3 refused (unfrozen spec, vault)
bt vault reserve --venue hyperliquid --from "2026-09-01"     # lock a holdout; bt vault release <id> --note "..." opens it once

bt validate ideas/ --campaign ideas-1 --data ... --exec ... --scheme ...   # a batch: panels and features built once
bt registry campaign --campaign ideas-1        # every validation re-judged at the campaign's final trial count
bt registry import-trials --count 450 --campaign research-2026 --note "research phase"   # trials made before the module
bt report <validation run_id>                  # HTML page for a validation
```

Strategy files (`specs/strategies/`) hold everything a strategy is: universe, signal (a formula, a stored model, stored
predictions, or none), portfolio (`top_bottom`, `bucket_neutral`, `basket`, `pair`, `fixed_weights`) and risk rules.
Examples: `hl_top5_modelC.json` (stored predictions), `hl_top5_frozen_modelC.json` (model bundle),
`hl_reversal_expr.json` (formula), `hl_listing_short.json` (basket), `hl_carry_btc_eth.json` (pair across venues,
with `specs/data/hl_4h_joined.json` and `specs/exec/carry.json`).

Every command prints one JSON object. Exit codes: 0 ok, 1 pass rule failed, 2 invalid input, 3 refused by governance,
4 internal error. `ops/vps_setup.sh` installs the store and the scheduled Hyperliquid collector on a server.

## Where the data lives

All data is on the VPS (65.109.3.27); RunPod is used only for ML jobs.

- `~/algopipe-store`: the live store filled by the scheduled Hyperliquid collector.
- `~/algopipe-research/btstore`: the research store (predictions, model bundles) with two snapshots.
  `research-2026-11-30` is what the research used; the acceptance scripts read it, so it never changes.
  `research-2026-12-01` is the one to use for new work (`specs/data/binance_research_repaired.json`): the same data with
  the Binance repairs below, November 2026 funding and bars to 30 November.
  `~/algopipe-research/hl` and `hlpaper`: the research workspace the acceptances compare against.

Binance repairs (`src/bt/data/repair.py`, run by `scripts/repair_binance.py`; nothing stored is edited, every repair
is logged in `meta/repairs.jsonl` and carried by the snapshot):
- relisted symbols: a symbol Binance delisted and listed again is two instruments; the earlier listing is read as
  `<symbol>@<its first day>` (declared in `meta/relistings.csv`; 14 symbols, e.g. `binance:perp:LITUSDT@20210218`).
  The old panels carried the last old price over the delisting and booked a false return when trading resumed
  (LIT +518%, MDT +149,639%, BNX -98%); listing age now counts from the relisting.
- bars rebuilt from 1-minute data (source `binance_repair`, read before the archive): 1,482 bars the archive's 4h
  files lack (26 Feb-1 Mar, 1-3 Apr 2022 and a few more) and 10 bars whose high, low or close disagree with the minutes
  (BTC and STEEM at 2023-11-10 16:00, eight lows at 2025-01-29 04:00). A bar is rebuilt only from complete minutes;
  one that agrees with its minutes stays as stored (the other 240 checked did).
- `binance_api` (read last): rows from the REST API before the archive publishes them.

To rerun an acceptance there:
`RESEARCH_DIR=~/algopipe-research/hl PAPER_DIR=~/algopipe-research/hlpaper BT_STORE=~/algopipe-research/btstore python3 scripts/accept_phase5.py`

## Data cross-check against the exchanges (1 Dec 2026)

`scripts/crosscheck_data.py` compared the research snapshot `research-2026-11-30` with data fetched again from the
Binance and Hyperliquid APIs; details in `research/data_crosscheck_2026-12-01.json`.

| | compared | differing | notes |
|---|---|---|---|
| Hyperliquid bars | 862,830 bars, 226 coins | 0 | live store = research store on every shared row |
| Hyperliquid funding | 483,435 settlements, 25 coins | 0 values | research store lacks Aug 2024 (24 coins), Jul 2025 (25), Aug-Oct 2026 (4); the live store has them |
| Binance bars | 4,126,610 bars, 907 instruments | 239 values | 209 at the bar closing 2023-11-10 16:00: the store is right (equals the 1m data of both sources and the next open), the API's 4h bar is truncated. 21 others (most at 2025-01-29 00:00/04:00): the API is right, the archive's 4h bar is wrong (closes 0.1-1.2% off, one high 37%) |
| Binance funding | 2,795,351 settlements | 0 values | November 2026 missing for 752 instruments (the monthly archive appears after the month ends); 1-3 instruments with gaps in 2020-23 |
| Binance bars only at the exchange | 1,958 bars | | all inside histories: ~40 older coins miss 26 Feb-1 Mar and 1-3 Apr 2022 in the archive; no listing misses its first bars (Binance's listing date can precede first trading) |
| Binance bars and funding only in the store | 65,293 bars, 10,063 settlements | | 14 symbols Binance delisted and relisted (LIT, CTK, CVC, MDT, CVX, ANT, SLP, TLM, ICP, MAVIA, BNX, NU, AIA, PUMP): the API serves only the new listing. 12 of them hold both listings in one series, so the panel carries the old price across the gap and the relisting bar shows a false return |

Done on 1 December in snapshot `research-2026-12-01` (see "Where the data lives"). Checked against the archive's
1-minute data: at 2023-11-10 16:00 the minutes confirmed 228 stored bars and corrected BTC and STEEM (there both 4h
sources were off); of the 21 other disagreeing bars they confirmed 12 (the two exchange sources' minutes differ too)
and corrected 8; the listing bar of ALLUSDT stays as stored (only 150 minutes exist). The cross-check rerun on the 86
instruments a repair touched finds no bar and no funding payment on one side only, and no funding value differing;
the 72 values that still differ are bars where the REST API disagrees with the archive's 1-minute data, which the
store follows (mostly the 2023-11-10 16:00 bar), plus the ALLUSDT listing bar. A strategy run
on the repaired snapshot passes the independent recomputation from raw files (`verify_independent.py ...:positions`).

## Pilot of the LLM strategy search (`src/pilot`)

One model proposes strategies in bt's language; bt measures them; a frozen validation judges the promising ones on
data the model never sees. It is there to learn how the production setup (several models, debate, contrarian rounds,
cheap helper models) should be built: whether a model writes valid strategies, how many survive later data, how much
development results decay, how diverse the ideas are, and what it costs, against a random proposer run through the
same gates.

```bash
# the holdout must be reserved first (done on the VPS for both venues from 2026-06-01)
PYTHONPATH=src python3 -m pilot prompt --config pilots/hl_pilot_1.json      # what the model is told
PYTHONPATH=src python3 -m pilot run --config pilots/hl_pilot_1.json --audit # needs the OpenRouter key (below)
PYTHONPATH=src python3 -m pilot run --config pilots/hl_pilot_1.json --proposer random --seed 0 --audit \
    --runs ~/algopipe-baselines --out ~/algopipe-baselines/pilot-1-random --campaign pilot-1-random
PYTHONPATH=src python3 -m pilot report ~/algopipe-runs/pilots/pilot-1 ~/algopipe-baselines/pilot-1-random --md report.md
```

- Windows (`pilots/hl_pilot_1.json`, snapshot `research-2026-12-01`, costs `specs/exec/hl_measured.json`):
  development on Binance June 2021 - July 2024, results shown to the model; confirmation on Binance August 2024 -
  May 2026 and Hyperliquid March 2025 - May 2026, never shown; the holdout from 1 June 2026 is not touched (the loop
  refuses to start unless the vault holds it, and no window or data spec may reach it).
- Each proposal: one model call, one repair if the file is invalid, the backtest fails or it repeats an earlier one.
  Every strategy run on the development window is a recorded trial of the campaign. One that passes the gate
  (`net > 0 and sharpe >= 1` on development) goes to `bt validate` with the frozen scheme (development as the search
  window, robustness: one bar late and doubled costs, deflated Sharpe at no fewer than the planned number of
  proposals). Only the first strategy of each idea goes: same family (formula with the numbers left out), or
  development daily returns correlated at 0.7 or more (`same_idea_corr`) with a strategy already sent; the model sees
  the closest earlier strategy for each of its proposals. Pass rule: positive net and Sharpe >= 1 on both
  confirmation windows with no coin and no month making more than 30% of the profit, positive net with one bar of
  delay and with doubled costs, DSR >= 0.95.
- `--audit` runs every valid proposal on the confirmation windows afterwards (recorded, never shown; model strategies
  with their walk-forward signal), so the decay
  from development to confirmation is measured on all of them, not only the gated ones. Those families count as seen
  on the confirmation windows from then on.
- Logs in the out folder: `calls.jsonl` (every model call: tokens, cost, reasoning), `proposals.jsonl` (every proposal,
  with its development and confirmation results), `audit.jsonl`, `report.md` / `report.json`. A run resumes where it
  stopped; it stops at the proposal or dollar budget, or after 5 invalid proposals in a row.
- The random baseline keeps its own governance folder, so its trials do not raise the trial count of real research.
  So do the edge tests (`scripts/edge_tests.py` refuses a folder that holds a reserved holdout).
- Pilot 1 (1 Dec 2026, Sonnet 5.5, 100 proposals, $3.53, before the idea and concentration rules): every file valid;
  development net positive for 76% (random 10%), 8 passed the gate (random 0), 5 of them held on both confirmation
  windows with delay and doubled costs, none passed (DSR). The 8 were one idea in eight formulas (returns correlated
  0.61-0.96), most of their Hyperliquid profit came from one coin, and the recorded DSR of 0.0 was an artefact of
  test runs in the variance pool (from comparable trials the best was 0.56 at 141 trials), which led to the three rules above.
- The key: `OPENROUTER_API_KEY`, or a file only its owner can read (`~/.config/algopipe/openrouter.key`, chmod 600). It
  is never logged.

## Council (`src/pilot/council.py`)

Several models working as one research team, through the same loop as the pilot (development runs as trials, the
same-idea rule, the frozen validation, logs, the knowledge base). Config `pilots/council_1.json`; models chosen by the
bake-off of 1 Dec 2026 (`~/algopipe-runs/pilots/bakeoff-report-50.md`: GPT-6.2 Sol found the most ideas no other model
found, Sonnet 5.5's strategies held up best on the hidden windows, Gemini 4 Carbon cost 54 cents and 8 minutes a
strategy).

```bash
PYTHONPATH=src python3 -m pilot council --config pilots/council_1.json --audit   # [--rounds N]
```

Each round:
1. the orchestrator (Claude Opus 5.5) has given each member a task; the explorer (GPT-6.2 Sol) looks for untried ideas,
   the refiner (Claude Sonnet 5.5) makes promising ideas robust, the contrarian (Qwen4 Max) proposes ideas unrelated
   to the dominant ones. All read the knowledge base digest and the campaign's development results. The contrarian
   does not hold the round up: a late answer joins the next round.
2. each answer is checked and run on the development window; Claude Haiku 5.5 repairs an invalid file once
3. a critic from another lab reviews each strategy's development results; the author of a strategy that passed the
   gate answers the critique
4. the orchestrator decides which eligible strategies go to the frozen validation (it can only hold strategies back,
   never send one the gate stopped; if its answer fails, the gate alone decides) and sets the next tasks

`rounds.jsonl` records each round's tasks, eligible, sent and held strategies and the orchestrator's notes;
`calls.jsonl` every model call with its role and purpose. The report adds a table per member. No prompt to any model
holds a confirmation result (tested).

Council-1 (1 Dec 2026, 90 strategies, $9.61): 8 passed the gate, 3 sent, none passed; the critics said "hold" to all
90, the development Sharpe ranked the hidden results poorly (rank correlation 0.19), two strategies had no coins on
Hyperliquid, and the orchestrator cost half the money. Changes since (`pilots/council_2.json`):
- Development in two parts (`dev.split`: `{"at": "2023-08-01 00:00", "gate": "net > 0 and sharpe >= 0.5"}`). Each
  strategy is run on both parts (two recorded runs of one configuration: one trial). Proposers, critics and the lead
  see the first part's results and, of the second, only "passed" or "not passed"; a strategy is eligible only when it
  passes both gates. The frozen validation's development window is the first part. The knowledge base shows only
  first-part results (the second part is one of the reader's judging windows), so `python -m pilot backfill --config
  pilots/council_2.json` first runs every earlier campaign's strategy on the first part as well (under its own campaign
  and configuration: no new trials). The report adds how many strategies passed the second part and how well the
  second part ranks the hidden results.
- Critics score each strategy 0-100 (how likely it passes the hidden judgement) instead of send / hold; the lead sees
  the scores, and the report gives each member's median score and the rank correlation of scores with hidden results.
- Tradability: before a strategy is run, the pilot counts the coins its universe holds on each confirmation window
  whose data differs from the development data. If the book (n_long + n_short, and at least min_names) has enough
  coins on fewer than half of the window's bars, the strategy goes back to its author (`tradable_check`, on by default).
  This reads only how many coins pass the universe filters (dollar volume, history, activity), never a return, and the
  author is told only "fewer than half" and the count on the day before the window. Checked on the earlier campaigns
  (2 Dec, after the audit fix that ranks top_n_by_adv among Hyperliquid's own columns): of the 25 strategies that made
  exactly nothing on Hyperliquid (16 of council-1's 90, 9 of council-ml-1's 40) it flags 22; of the other three, one is
  a basket whose condition never fired there and two used winsor(x, q) with q above 0.5, which collapsed the signal to
  a constant and is now refused as a formula. It also flags 65 that traded on a minority of Hyperliquid's bars, mostly
  books of 40-60 coins on universes (top 50-60 with at least $5M a day) that held 26-33 coins there.
- The lead reads a shorter context: a 5,000-character digest instead of 12,000, the 24 most relevant earlier
  strategies instead of 60 (`lead_rows`, `lead_digest_chars`), and condensed critiques. In council-1 its prompts
  averaged 20,600 tokens.

## Knowledge base (`src/kb`)

Every recorded result, growing across campaigns, for models to analyze and refine new strategies on. One SQLite file
(`~/algopipe-kb/kb.sqlite` on the VPS) holding strategies (spec, family, features, book), results per window (every
metric, alarms, daily returns), validations (verdict, deflated Sharpe, trials), the proposals behind them (proposer,
model, hypothesis, cost) and analyst notes. It is derived: `python -m kb sync --config ...` rebuilds it from the
governance registries, the run folders and the pilot logs (incremental; deleting the file and syncing again gives the
same content), and the pilot syncs it before and after every run.

The store holds everything; models read it only through a View. A View shows a result only when every venue it read
lies inside one of the reader's visible windows for its whole measured span, a validation only when all its windows
do, an analyst note only when its scope does. It refuses visible windows that overlap the windows that will judge the
reader (its confirmation windows and the holdout), so a search never sees results from the data that judges it. When
a later holdout is opened and the next generation is judged on newer data, today's confirmation windows can become
visible to it. Test runs (`bt registry mark-test`) and the random baselines are stored but not shown.

```bash
PYTHONPATH=src python3 -m kb sync    --config pilots/hl_pilot_1.json
PYTHONPATH=src python3 -m kb digest  --config pilots/hl_pilot_1.json    # what the next proposer reads
PYTHONPATH=src python3 -m kb analyze --config pilots/hl_pilot_1.json    # an analyst model writes notes into the base
```

- The digest (about 12,000 characters, in every proposal prompt as "KNOWLEDGE BASE"): totals; the best ideas (an idea =
  strategies whose development daily returns correlate 0.7 or more with its best one) with formula, book, results by
  year, concentration and the proposer's hypothesis; the worst ideas; results by feature, book, holding period and
  turnover; features rarely or never used; the latest analyst notes.
- Same idea across campaigns: a new strategy whose development returns correlate 0.7 or more with an earlier
  campaign's strategy that was already judged on the confirmation windows is not sent again, and earlier families of
  the same idea count toward its trials.

## Model strategies and training jobs (`src/bt/train.py`, `src/bt/jobs.py`, `src/pilot/jobs.py`)

With an `ml` block in the pilot or council config (`pilots/council_ml_1.json`), members can propose a learned model as
the signal: LightGBM or ridge over registered features and formulas in the strategy language (`["name", "expr",
{"expr": "-mom(bars=6)"}]`, so promising formulas become inputs), predicting `fwd_ret` or `resid2_fwd` over 3-42 bars.
The model writes the model part only; the harness sets the training data (the development data only), the seeds,
the subsampling and the refits, and checks the limits (30 columns, parameter bounds) before anything runs.

- Walk-forward: retrained every 90 days on all earlier data from 1 June 2022 (`refit`), with a purge of the label
  horizon + 1 bars, so a model's development results start there. Its development run is one recorded trial like any
  other, with the refit block and the training data recorded as `signal_inputs`; the frozen validation uses the same
  refits (`scheme_ml`). A refit whose training rows did not change reuses the previous fit.
- Predictions are cached in the store (`cache/predictions/<key>.json` with the scores and fitted models); the key holds
  the strategy's model part, the data, the refits, the training code's fingerprint and the library versions (numpy,
  pandas, pyarrow, lightgbm, scikit-learn), so a different library version is a different prediction, never a silent
  reuse.
- Training jobs: a job spec names one walk-forward prediction; a job refuses to run when the training code or the
  library versions differ from the spec. The pilot sends each model strategy's jobs (development and every
  confirmation window) to a runner with two backends: the VPS (`vps_workers` subprocesses) and a RunPod CPU pod. For the
  pod the runner starts the `algopipe-worker` pod (or creates one: 8 vCPU, else 4, in whichever region has capacity),
  installs the VPS's exact library versions in a venv, copies the code and the snapshot files the job reads, runs the
  job over SSH and copies the predictions back; at the end it terminates the pod (stops it when it has a network
  volume). A job that fails on the pod runs on the VPS. Without a RunPod API key (`RUNPOD_API_KEY` or
  `~/.config/algopipe/runpod.key`, chmod 600) and an SSH key (`~/.ssh/algopipe_runpod`), jobs run on the VPS only.
- Same predictions on both machines: one Binance walk-forward on a 4 vCPU RunPod pod gave scores identical to the
  VPS's to the bit (53 s with the venv set up, 21 s on the VPS). Before the library versions were pinned the pod's
  newer numpy and pandas gave different predictions, which is why they are part of the key.
- Shuffled labels (1 Dec 2026, a LightGBM model over seven features on the 40 most liquid Binance coins, June 2022 -
  July 2024, top and bottom 8, 3-day hold): real labels net +13.4% (gross +28.2%, Sharpe 0.71); labels shuffled across
  coins within each bar net -27.5% and -37.8% (gross +1.0% and -21.8%), i.e. the costs and nothing else.
  `"shuffle_seed"` in a label spec does this for any model.

## Phase 1 acceptance

`scripts/accept_phase1.py` builds panels from the `research-2026-11-30` snapshot and compares them with the research
panels: 17/17 checks hold with zero difference (HL: 226 instruments x 5,000 bars; Binance: 911 x 15,115 bars; prices,
volumes, funding, eligibility). Live downloads from both adapters equal the imported history on every overlapping row.

## Phase 2 acceptance

`scripts/accept_phase2.py` runs the top-5 and neutral books from the stored research predictions through the engine.
With research conventions every per-bar net return equals the research code to 1e-16, and all figures match:
top-5 74.7 / 55.8 / 98.6 %/yr, neutral 27.0 / 9.7 / 21.2 %/yr (Binance 2021-24, Binance 2024-26, HL 2025-26).
With the module's default of rounding funding settlement times to the minute, Binance top-5 becomes 75.0 and 57.5
(funding stamped a few ms after the hour had been charged one bar late); Hyperliquid is unchanged.
`tests/` holds golden ledgers on a fixed 12-instrument, 90-day dataset, determinism (rerun and shuffled load), lookahead
(poison) and truncation tests, and adapter tests on recorded API responses. `scripts/bench_engine.py`: five years of 4h
bars x 100 instruments in 0.5 s (top-5) and 1.5 s (neutral) after the panel is built; the target is 10 s.

## Phase 3 acceptance

`scripts/accept_phase3.py`, 11/11 checks, all from JSON files only:
the 64 portable features equal the research features exactly (Binance dev window and Hyperliquid); the frozen model C
bundle gives the same predictions as the research boosters on 345,027 rows (difference 0); the listing short gives
76.8 / 58.2 / 123.4 %/yr per bar equal to research; carry BTC / ETH / BTC+ETH gives 9.8 / 8.8 / 9.3 %/yr with funding,
basis, costs and drawdown equal to hlcarry; the residual reversal written as a formula equals strat4 test 3 per bar.

## Validation (phase 4)

A scheme (`specs/validation/*.json`, schema `validation/1`) names a split (`dev_confirm`, `holdout`, `walk_forward`,
`purged_kfold`, `regimes`; windows can use different data specs and per-window overrides), an optional search (grid or
list of dotted-path overrides, the windows it may use, a selection rule), refits for model_spec signals, robustness
variants (`delay_bars`, `cost_multiplier`, `universe_sample`, `bootstrap`), a baseline, and a pass rule such as
`all(confirm, net > 0 and sharpe >= 1) and robust(delay_bars=1).net > 0`.

Governance is enforced: the first validation of a strategy + scheme registers a frozen spec; a pass rule cannot hold on
windows where the strategy's family already had results before that (verdict `unfrozen`, exit 3); every configuration
tried is a trial and the deflated Sharpe uses that count; vault windows need a recorded, single-use release; runs from
uncommitted code cannot pass. A family is the strategy with its numbers left out: spacing, `.5` against `0.5`, an
explicit default and the name do not make a new family. Every line a search records also lists the family of the
strategy actually evaluated, so validating a search's pick on its own later is `unfrozen` too. A search may not use the
windows the pass rule judges (`search.on` the primary group or `windows` is invalid input). Pass rules treat a missing
or NaN value, and a function over an empty group, as an error (the verdict fails), never as true. The deflated Sharpe's
variance across trials comes only from comparable trials: tried on the same windows (the search windows, or the pass
windows without a search) in the same campaign, else in the same family, never from runs on other periods or venues
and never from runs declared test runs (`bt registry mark-test <run_id> --note ...`: still counted as trials, left out
of the variance; each result reports the pool used and how many test runs it left out). It is never taken below 1/T;
with fewer than two comparable trials it is 1/T. The trial count still comes from the whole registry.
`validate(..., also_families=...)` treats other families as the same idea (the pilot passes those whose development
returns correlate at 0.7 or more): their trials count as the family's and their results make the spec unfrozen.
Every backtest's metrics include `top_instrument_share` and `top_month_share` (shares of the net profit made by the
best coin and the best month; null when the window lost money), so a pass rule can bound concentration, e.g.
`all(confirm, net > 0 and top_instrument_share <= 0.3)`. A data spec touches the vault on its own venue and on every venue it
joins (`extra`); a run consumes its release only once it has a result. k-fold training windows on both sides of the
held-out fold are run as separate backtests, so no position or rule state crosses the fold. Model refits need
training data with the test data's bar, a `purge` of at least the label horizon + 1 bars, and seeds only in `seeds`.

The registry, the frozen specs and the vault live in one governance folder (`BT_GOVERNANCE`; without it, the runs
folder). Set it once on a machine, so a new runs folder or a new campaign name is not a clean slate: the deflated Sharpe
counts every trial in the registry, and a batch is judged against at least its own size (`--planned-trials`). Registry
lines are chained by hash, and the vault and spec files are tied to the registry, so an edited, deleted or truncated
file is refused (`bt registry verify`); a deliberate manual repair is recorded with `bt registry reseal --note`. With
`BT_GOVERNANCE` set, the Python API refuses unrecorded backtests on a reserved holdout. None of this stops a person who
rewrites the files and the chain by hand: keep the folder writable only by the account that runs bt.
`scripts/governance_attacks.py` tries 31 ways around these rules (a crash counts as a failure, not a block); all hold.

`scripts/accept_phase4.py`: the listing study from one strategy file and one scheme selects the research setting
(age 1-30 days, BTC hedge, 40% guard) and gives 76.8 / 58.2 / 123.4 %/yr; the training rows equal the research rows
(1,345,725 Binance and 345,203 HL rows, difference 0); 21 monthly walk-forward refits of model C reproduce the research
predictions bit for bit (269,044 rows; the last three bars differ because the research flow files end earlier) and the
top-5 book's 98.6 %/yr. Both validations pass from committed code; the walk-forward one reruns in seconds from the
prediction cache. Rerun from scratch on 1 Dec 2026 after the training changes for model strategies (formula columns,
fit reuse, library versions in the keys): maximum difference 0.0, 98.6 %/yr, 5/5.

## Event engine (phase 5)

Strategies with path-dependent rules, and executions whose fills depend on the path, run bar by bar in the event engine
(`bt.engine.event`); `bt run` and `bt validate` pick it automatically. Positions are held as lots (one per instrument
per sub-book, with entry price, volatility at entry and expiry), so staggered books, stops and holding periods share one
state (`BookState`, which the paper module will save).

- Risk rules (strategy file): `stop` (`sigma` x volatility at entry x sqrt(`horizon_bars`), or `pct` of the entry
  price; `side`; `cooloff_bars` bans the instrument and side from the next bar on, a top-5 book takes the next-ranked
  name; `check` close or intrabar: an intrabar stop exits at the stop level, or the open if the bar gapped through it,
  acts during the bar (before the close's margin check, and on a lot in its last bar), and re-prices only the stopped
  lot's share of the held position), `vol_target` (`annual_vol`, `lookback_days`, `max_scale`), `kill_switch`
  (`drawdown_pct` of capital; `resume_after_bars` N: flat for N bars, then the strategy decides again with the peak
  reset; 0: never). Fractions throughout: 0.1 = 10%. `schedule.every_bars` is refused (decisions are every bar).
- Fills (execution file): `maker` (limit at the close -/+ `offset_sigma` x sigma, filled only if the next bar trades
  through by `through_bps`, re-posted until filled or `fallback_after_bars` turn it into a taker trade; `maker_bps` in
  the fee table) and `taker_impact` (`curve` sqrt or a fitted table against the order's share of ADV; needs
  `capital_usd`; runs in either engine). Stops, liquidations and the kill switch always trade as taker.
- Margin: `leverage` caps gross at leverage x equity; equity at or below `maintenance` x gross liquidates the book at
  `liquidation_cost_bps` and the run stays flat.

`scripts/accept_phase5.py`, 46/46 checks: the top-5 book with a 2.5-sigma short stop, both-leg stop, 7-day cool-off and
4-sigma cool-off variants, written as strategy files, equals the research `stopped_book` per bar (1e-15) on Binance
2021-24, Binance 2024-26 and Hyperliquid, with the same stop counts and the stored results (HL shorts-only 97.9 %/yr,
Sharpe 3.29); maker execution equals the research maker simulation per bar (1e-16) for the reversal book in every
variant and for the top-5 book (HL 92.7, Binance 57.8 %/yr). With no path rules the event engine gives the vectorized
ledger. The poison test passes for the engine and fails for the lookahead version of the maker fallback, which
reproduces the discarded research run exactly (279.7 %/yr, Sharpe 8.52). Five years x 100 instruments with stops,
cool-off and maker fills run in under 2 seconds.

## External audits

An outside model reads the whole repository in focused passes (`google/gemini-4-neon` through OpenRouter, the
repository with line numbers, one pass per area), and every finding is checked against the code before anything
changes.
- 1 Dec 2026, 8 passes over `bt`: 70 findings; the fixes are in commit 997d9c7.
- 2 Dec 2026, 11 passes, including three new ones for the search pipeline (pilot and council, knowledge base,
  training jobs): 73 findings, $17.70. Fixed with tests (`tests/unit/test_audit_fixes.py`), in three commits:
  - Pipeline: the tradability check let joined Binance columns take top_n_by_adv ranks, so it undercounted
    Hyperliquid coins; the knowledge base dropped model strategies (they start later) from the digest and from the
    cross-campaign same-idea check; audited strategies now count as judged; RunPod pods are closed on every exit;
    a '#n' in the lead's answer crashed the council.
  - Statistics and governance: the deflated Sharpe counted a day twice when the Binance and Hyperliquid confirmation
    windows overlap (now averaged per calendar day); model_spec validations check the whole span of the data their
    walk-forward reads against the vault, and runs check from their first traded bar; a release is consumed once a
    result exists; group aggregates in pass rules no longer skip a missing window; baseline files are hashed by
    content.
  - Data and engine: funding gaps longer than a day are missing, not zero (funding coverage now sees the 25
    Hyperliquid coins without July 2025 funding); labels never read past rows_to; parallel training jobs no longer
    share temporary files; the tightest intrabar stop wins; one-sided books keep their gross during stop cool-offs.
  After the fixes: acceptance 17/17, 6/6, 11/11, 5/5 (walk-forward refits from scratch, difference 0, 98.6 %/yr) and
  46/46; engine fuzz 3,000/3,000 (the reference simulator now also checks margin after intrabar stops); governance
  attacks 31/31 held; 187 unit tests.
  Not changed: family ids drop every "name" key, so models that differ only in their label share a family (stricter,
  not looser; changing it would split existing families); trial Sharpes are not matched for validations without a
  search on non-dev_confirm schemes (the deflated Sharpe then uses the null variance); the poison test does not
  rebuild impact or rebook callbacks, the engine fuzz does not check maker fills against the reference, and joined
  panels have no unit test (test gaps, listed for later).

## Agreed decisions for version 1

- Strategy JSON holds formulas and model references; Python plugins need manual registration.
- Bars from 1 minute upward; no tick or order-book engine yet.
- Crypto perps and spot on Binance and Hyperliquid.
- Model training inside the module only as walk-forward refits of registered model types.
- pandas and PyArrow throughout; Polars was not needed.
- P&L charts and an HTML report per run (`bt report`): cumulative net, drawdown, monthly bars, tables.

## Build phases

1. Data: store, snapshots, Binance and HL adapters, symbol map, quality checks.
2. Core engine: vectorized engine, taker costs, funding, metrics, manifests, CLI, basic charts.
3. Strategy JSON: schemas, expression language, feature library, model references, portfolio types.
4. Validation: splits, refits, search, robustness variants, pass rules, registry, frozen specs.
5. Event engine: stops, maker fills, impact costs, margin; reconciliation and lookahead tests.
6. Paper and portfolio: paper step, ledger, replay check, portfolio layer, holdout vault.
