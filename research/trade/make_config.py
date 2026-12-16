"""The first campaign on TRADE RULES WITH MANAGED EXITS (the "trade" test): entry on a signal, exit by stop, trailing
stop, target or time limit, on 1-hour bars, on named large coins or on every coin of the universe.

Every earlier campaign tested fixed holding periods on 4h and daily bars (708 claims on Hyperliquid, none survived the
hidden months). A rule whose edge is in the exit could not pass those tests, so this ground is untested.
The three checks of a claim:
  development   Hyperliquid, 1h, July 2023 to 20 March 2026
  replication   the same rule, unchanged, on Binance from September 2020 to April 2023: the same coins in years BEFORE
                Hyperliquid's history. It is required, and the council cannot query that data (replicate_private).
  confirmation  Hyperliquid, 21 March to 24 November 2026, once, pass or fail; a rule that cannot be measured there is closed
A new tree; the main prediction must be a trade test; the tree-wide trial bar is on.
Usage: make_config.py pilots/council_joint_3.json OUT.json [name=council-trade-1] [snapshot=...] [usd=30] [proposals=40]"""
import copy, json, sys

DEV = ("2023-07-01 00:00", "2026-03-21 00:00"); HID = ("2026-03-21 00:00", "2026-11-25 00:00"); REP = ("2020-09-01 00:00", "2023-05-01 00:00")
MAJORS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "LTC"]

FOCI = [
    {"name": "trend_trail", "text": "TREND ENTRY, TRAILING EXIT: a move that tends to continue (a breakout from a range, a new high on rising volume, a trend that resumes after a "
                                    "pause); say who is forced to chase or to cover, enter on the signal and let a trailing stop decide the exit"},
    {"name": "overshoot_target", "text": "OVERSHOOT AND RETURN: a fast move that goes too far (a liquidation flush, a spike on thin hours) and comes back part of the way; say who was "
                                         "forced, enter against the move with a TARGET for the return and a stop for the case that it was news"},
    {"name": "squeeze", "text": "VOLATILITY STATE: a quiet range that ends in a large move, or a large move that ends in a range; say why the state changes and what trade with which "
                                "exit earns from the change"},
    {"name": "funding_state", "text": "FUNDING AND CROWDING AS A CONDITION: the same price signal means something else when funding says one side is crowded and paying; use funding "
                                      "(funding_ann) to choose WHEN a breakout or a reversal is traded, or which side"},
    {"name": "clock", "text": "THE CLOCK: hours and weekdays when the same signal behaves differently (the US open, the Asian morning, weekends, funding hours); say who trades then"},
    {"name": "majors_lead", "text": "ONE COIN'S MOVE AS ANOTHER'S SIGNAL: a move in BTC or ETH that the other named coins follow late, or fail to follow; an entry in the follower "
                                    "with an exit that fits how long the catching-up takes"},
    {"name": "free", "text": ""},
]

BRIEF = """Find TRADE RULES WITH MANAGED EXITS that earn money on HYPERLIQUID perpetual futures, each built on an explicit economic CLAIM: who is forced or biased into trading, who takes the other side, and why the price has not adjusted yet. This campaign opens ground no earlier one could test. So far 708 claims were measured on this exchange, every one as a FIXED holding period on 4-hour or daily bars (rank the coins and hold, or take a position and hold): a few dozen were coherent on development and no strategy built on them earned enough in the hidden months. None of those tests had a stop, a target or a trailing exit, and none looked at one coin by itself: a rule whose edge is in HOW THE TRADE IS LEFT, or that is true of Bitcoin and not of the average coin, could not pass them. That is this campaign's subject.

THE TEST. Your main prediction must be a "trade" test on 1-hour bars (see CLAIMS AND PREDICTIONS): the formula's sign at a bar's close is the signal, the trade is entered at the NEXT bar's open, and it leaves by a stop, a trailing stop, a target or a time limit - whichever comes first, checked against every hour's high and low; an hour that reaches both the target and a loss exit is booked as the loss. One position per coin at a time. A rule may name its coins ("coins", from """ + ", ".join(MAJORS) + """) or run on every coin that trades at least $2M a day. Naming coins is a choice and raises the t the rule must reach, so name them when the mechanism is about them, not to pick the ones that worked. Side predictions and placebos may be trade, timing or cross tests.

THE THREE CHECKS OF A CLAIM. (1) DEVELOPMENT: Hyperliquid, July 2023 to 20 March 2026, 1-hour bars. Your predictions are measured over their whole small grid (formula parameters AND exit distances may be in the grid) and the MEDIAN variant is judged, so a rule that needs one exact stop distance fails: the main prediction needs a median t that rises with the number of claims the tree has tested (the bar is stated in your task) AND a gain per trade before costs of at least twice its costs; the placebos must show nothing and half of the side predictions must hold. (2) REPLICATION: the main prediction, unchanged, on BINANCE perpetuals from September 2020 to April 2023 - the same coins in the years BEFORE this exchange's history, a bull market, a crash and a bear market you have not seen. You cannot query that data. If the rule is absent there (median t below 1) or cannot be measured there, the claim is closed: use only inputs both exchanges have (prices, volume, funding and anything built from them) and coins that traded then (all of the named list did; most small coins did not). (3) CONFIRMATION: the main prediction, unchanged, ONCE on Hyperliquid from 21 March to 24 November 2026, eight months nobody develops on. You learn only passed or failed; a failed claim is closed for good, and so is a rule that made too few trades there to be measured: a rule needs at least about four trades a month in total to be confirmable.

WHERE THE MONEY CAN BE. A round trip costs about 21 bps (4.5 bps taker fee plus 5.9 bps slippage a side) plus funding while the position is held, and the gain per trade before costs must be at least twice that: about 45 bps. So think in moves of one to several percent held for hours to days, not in scalps. Know what exits can and cannot do: on a price with no drift a stop or a target changes the SHAPE of the results (many small losses and a few large gains, or the reverse) and not their mean - an exit earns nothing by itself. The edge must come from the entry, and the exit must fit the mechanism: if the claim is that a move continues, a target cuts it short and a trailing stop lets it run; if the claim is that an overshoot returns, a target at the return and a time limit fit, and a tight stop is hit by the noise of the overshoot itself. A good placebo shows this: the SAME exit on entries the story says are empty (the signal a day earlier, the signal without the forcing, an entry every N hours) must show nothing.

THE DATA (1-hour bars). Hyperliquid perpetuals from mid 2023: open, high, low, close (px(field='high') and so on; px() is the close), volume (dollar_volume), and funding (paid every hour; funding_ann). A breakout is px() > delay(ts_max(px(field='high'), 72), 1). Lookbacks are in BARS: 24 = a day, 168 = a week. hour() and dow() give the clock. Not held on this timeframe: taker flow, liquidations, open interest, order books, spot markets. An input that does not exist gives an error.

HOW THE CAMPAIGN WORKS. The search is a TREE rooted in claims (THE TREE below; it starts empty). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. NEW CLAIM: the mechanism and 3 to 6 predictions - the trade rule itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. MEASURE AGAIN: a claim that came close can be measured another way; each new measurement raises the bar, and after three without coherence it is refuted. THE STRATEGY: a claim that passes all three checks is written as a strategy by a member (a basket that trades when the signal holds, with "stop", "take_profit" and "trailing_stop" risk rules checked intrabar) and judged ONCE on the same eight hidden months: it must be profitable there with t of at least 1, also with costs doubled and with trades one bar late, with no coin making more than 35% of the profit. So state the rule as you would trade it. The council has {n_max} implementations in all; claims and their tests do not count against that.

YOU CAN WORK WITH THE DATA (see WORKING WITH THE DATA in your instructions). Check the story before you state it: count how often the entry condition holds and in which coins and hours, describe the inputs, and use a counted "trade" query only for the one rule your mechanism predicts - every counted query raises the bar. Any query may carry "coins" to look at the named coins alone. RESEARCH NOTES at the top of the tree are facts earlier turns established; build on them and leave notes for the next turn. A literature task starts with your own arXiv search (intraday momentum and reversal in crypto, breakouts, stop-loss and trailing-stop rules, time-of-day effects, lead-lag between large coins are all relevant)."""


FLOW_FOCI = [
    {"name": "liquidations", "text": "LIQUIDATION CASCADES: hours in which longs (or shorts) are liquidated in size - liq(bars, side). Who is forced, how long the forced flow lasts, and "
                                     "whether the price returns once it stops or keeps going because more margin is now thin; enter after a measured burst, with the exit the story implies"},
    {"name": "forced_closing", "text": "POSITIONS ABANDONED: aggressive closing flow (close_flow) and falling open interest (hl_minute oi_down, hl_oiflow oi_ll / oi_sc) mark capitulation; "
                                       "say who is left to trade after it and what that does to the next hours or days"},
    {"name": "new_leverage", "text": "NEW LEVERAGE: aggressive opening flow (open_flow) and open interest rising with the price (hl_oiflow oi_lu) or against it (oi_su); new positions "
                                     "have fresh stops and liquidation prices - where are they, and what happens when the price gets there"},
    {"name": "premium", "text": "THE PERP AGAINST ITS ORACLE: the premium within the hour (hl_prem) shows which side is paying to be in the perp right now, hours before funding averages "
                                "it; a dislocation that the arbitrage has not closed, or one that marks the end of a squeeze"},
    {"name": "inside_the_hour", "text": "INSIDE THE HOUR: realised variance and its downside share (hl_minute rv2, rv2_down) tell a slide from a spike and a one-sided hour from a "
                                        "two-sided one; the same hourly bar can hide either"},
    {"name": "flow_and_price", "text": "FLOW THAT THE PRICE IGNORED: heavy one-sided flow with little price move (someone absorbed it) or a large move on little flow (nobody defended "
                                       "it); say who the absorber is and whether they are right"},
    {"name": "free", "text": ""},
]

FLOW_BRIEF = """Find TRADING RULES ON HYPERLIQUID PERPETUALS WHOSE ENTRY READS THE FLOW: liquidations, positions opened and closed aggressively, open interest moving within the hour, the perp's premium over its oracle. Each rule is built on an explicit economic CLAIM: who is forced or biased into trading, who takes the other side, and why the price has not adjusted yet. This continues the tree below. Its first campaign tested 198 rules with managed exits whose entries could read only prices, volume and funding: one was coherent on development (a breakout after a volatility compression) and it was absent on Binance in 2020 to 2023; 123 of the 198 lost money after costs, and no rule about named large coins came close. Two lessons from it: an exit adds nothing to an entry that has no edge, and a rule that shorts breakdowns earned the same with and without its story's condition, so the condition explained nothing. What that campaign could not do is this one's subject: let the ENTRY see who is being forced.

THE TESTS. Your main prediction is a "trade" test (entry on the signal at the next bar's open; exit by stop, trailing stop, target or time limit, checked on every hour's high and low; one position per coin) or a "timing" test (the sign of the formula held a fixed number of bars), on 1-hour bars; see CLAIMS AND PREDICTIONS. A rule may name its coins ("coins", from """ + ", ".join(MAJORS) + """) or run on every coin that trades at least $2M a day. Side predictions and placebos may be any test. The strongest placebo here is the SAME price pattern WITHOUT the flow: if a fall with liquidations and a fall without them are followed by the same returns, the liquidations explain nothing.

THE DATA (1-hour bars, Hyperliquid). Prices, volume and hourly funding from mid 2023: px(field='high') and so on, dollar_volume, funding_ann. FROM SEPTEMBER 2023: ext(name='hl_minute', field=...) with rv2 (realised variance inside the hour from 1-minute snapshots), rv2_down (its downside part), oi_down and oi_up (falls and rises of open interest inside the hour); ext(name='hl_oiflow', field=...) with oi_lu (open interest rising while the price rises: longs opening), oi_su (rising while it falls: shorts opening), oi_sc (falling while it rises: shorts closing), oi_ll (falling while it falls: longs closing); ext(name='hl_prem', field=...) with prem_sum, prem2_sum and n (the premium over the oracle inside the hour: its mean is prem_sum / n). FROM 25 MAY 2025 ONLY: liq(bars=, side='long'|'short'|'net') (liquidated notional as a share of dollar volume), open_flow(bars=) (taker notional opening longs minus opening shorts) and close_flow(bars=) (taker notional closing shorts minus closing longs). An input is missing before its first date, so a rule that needs the flow of fills trades on TEN MONTHS of development only: it needs many trades (at least 50, in at least 20 separate days) and cannot rest on a handful of episodes. Sum an interval field over a window with sum(x, N); DESCRIBE a field with a free query before you build on it, since their scales differ. Lookbacks are in BARS: 24 = a day. Not held: order books on this timeframe, spot markets, per-account data.

THE CHECKS OF A CLAIM. (1) DEVELOPMENT: Hyperliquid, July 2023 to 20 March 2026. The MEDIAN variant of your small grid is judged: the main prediction needs a median t that rises with the number of claims this tree has tested (the bar is stated in your task; it is high, because 198 rules have already been tried) AND a gain per trade before costs of at least twice its costs; the placebos must show nothing and half of the side predictions must hold. (2) REPLICATION, where it is possible: a main prediction that uses only prices, volume and funding is measured, unchanged, on BINANCE from September 2020 to April 2023 (data you cannot query) and is closed if it is absent there. A main prediction that uses Hyperliquid's flow, open interest or premium cannot be replicated; it goes on, and must then pass the next check at twice the bar. (3) CONFIRMATION: the main prediction, unchanged, ONCE on Hyperliquid from 21 March to 24 November 2026. You learn only passed or failed; a rule that fails, or that made too few trades there to be measured (it needs about four trades a month in total), is closed for good.

COSTS. A round trip costs about 21 bps plus funding while the position is held, and the gain per trade before costs must be at least twice that. Forced flow is where moves of one to several percent happen within hours, which is why it is worth looking at; it is also where the spread is widest, so do not count on entering inside the cascade: the entry is the NEXT hour's open.

HOW THE CAMPAIGN WORKS. The search is a TREE rooted in claims (THE TREE below). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. NEW CLAIM: the mechanism and 3 to 6 predictions - the rule itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. MEASURE AGAIN: a claim that came close can be measured another way; each new measurement raises the bar, and after three without coherence it is refuted. THE STRATEGY: a claim that passes its checks is written as a strategy by a member and judged ONCE on the same eight hidden months: profitable there with t of at least 1, also with costs doubled and one bar late, no coin above 35% of the profit. The council has {n_max} implementations in all; claims and their tests do not count against that.

YOU CAN WORK WITH THE DATA (see WORKING WITH THE DATA in your instructions). Before stating a claim, COUNT its events (how many hours with liquidations above your threshold, in how many coins, in which months) and DESCRIBE its inputs; use a counted "trade" or "event" query only for the one rule your mechanism predicts. RESEARCH NOTES at the top of the tree are facts earlier turns established; build on them and leave notes. A literature task starts with your own arXiv search (liquidation cascades, forced deleveraging, open interest and returns, order flow toxicity, price impact and reversal after forced trades)."""



STAT_FOCI = [
    {"name": "same_driver", "text": "SAME DRIVER, TEMPORARY GAP: two coins (or a coin and a basket of its peers) that the same holders, the same sector flows or the same collateral tie "
                                    "together; say what ties them, who pushes one away from the other and who brings it back, and trade the gap's return"},
    {"name": "leader_laggard", "text": "THE GAP THAT KEEPS GOING: one leg breaks away from the other and continues (rotation between sectors, a repricing the other leg has not had, "
                                       "relative strength); say who is still to trade, and FOLLOW the gap (\"direction\": \"follow\")"},
    {"name": "regime", "text": "THE SAME SPREAD IN ANOTHER MARKET STATE: a gap that closes in a quiet market and runs in a trending or stressed one (or the reverse); the entry CONDITION "
                               "is the claim: say which state, why it changes who trades, and test the same spread with and without it"},
    {"name": "funding_crowding", "text": "ONE LEG IS CROWDED: funding or a one-sided run says one leg is held by leveraged, paying positions and the other is not; say what happens to the "
                                         "spread when the crowded side is unwound, and use funding as the entry condition"},
    {"name": "coin_vs_basket", "text": "A COIN AGAINST ITS PEERS: one coin against an equal-weight basket of up to six of its kind (large layer-1s, memecoins, DeFi tokens); the basket "
                                       "takes out the sector's move, so the gap is the coin's own; say why that part reverts or persists"},
    {"name": "after_a_shock", "text": "AFTER A MARKET-WIDE SHOCK: a fast move in BTC drags some coins more than their usual share; say which, why the excess is forced selling or "
                                      "buying and not news, and trade the spread back (or onward) once the shock has passed"},
]

STAT_BRIEF = """Find STATISTICAL-ARBITRAGE RULES ON HYPERLIQUID PERPETUALS: a position in the SPREAD between two legs (a coin against a coin, or a coin against a basket of its peers), entered when the spread is stretched and left by rule. Each rule is built on an explicit economic CLAIM: what ties the two legs together or drives them apart, who is forced or biased into trading one of them, who takes the other side, and why the gap has not been traded away.

WHAT IS ALREADY KNOWN (two mechanical screens, run before this campaign; build on them, do not repeat them):
1. PAIRS CHOSEN BY STATISTICS ALONE LOSE. Every 30 days the 20 most mean-reverting pairs among the 50 most traded coins (cointegration on the trailing 180 days), traded at 2 deviations: -13 %/yr on Hyperliquid 2023-2026 (t -3.4) and -8 %/yr on Binance 2021-2026 (t -2.5), ALREADY NEGATIVE BEFORE COSTS, and worse than pairs chosen at random. Only a quarter of the trades reverted; 40% hit the stop because the gap kept widening.
2. REVERSION OF EACH COIN AGAINST THE MARKET'S STATISTICAL FACTORS (the standard residual method) earns nothing before costs on 4-hour or 1-hour bars on Hyperliquid, and loses before costs on Binance.
So a gap between two coins, picked only because it looked stationary, tends to KEEP GOING in this market. A rule that works here needs a reason the statistics do not supply: legs that are tied by something real, or a market state in which the gap closes, or the opposite trade (following the gap) where the reason says it persists. A rule with no such reason is the screen again.

THE TEST. Your main prediction is a "spread" test on 1-hour bars; see CLAIMS AND PREDICTIONS for its fields (legs, hedge_bars, z_bars, entry, exit, stop, limit, direction, and the formula as the entry condition). Lookbacks are in BARS: 24 = a day, 168 = a week. Side predictions and placebos may be any test, and should include the SAME rule on legs your story says are NOT tied (expect none), and the same legs without your condition.
The coins you may name (the 60 most traded here, most traded first): {COINS}. A leg may name any of them; a coin listed late has a short history, so a rule on it has few trades.

THE DATA (1-hour bars, Hyperliquid). Prices, volume and hourly funding from mid 2023: px(field='high') and so on, dollar_volume, funding_ann. From September 2023: ext(name='hl_minute', field=...) with rv2 (realised variance inside the hour) and rv2_down, oi_down and oi_up; ext(name='hl_oiflow', field=...) with oi_lu, oi_su, oi_sc, oi_ll (open interest rising or falling with the price rising or falling); ext(name='hl_prem', field=...) with prem_sum and n (the premium over the oracle: its mean is prem_sum / n). From 25 May 2025 only: liq(bars=, side=), open_flow(bars=), close_flow(bars=). These serve as entry CONDITIONS (read on leg a's first coin; market-wide formulas such as mkt(bars=24), mkt_volr() and disp() are the same for every coin). DESCRIBE a field with a free query before you build on it.

THE CHECKS OF A CLAIM. (1) DEVELOPMENT: Hyperliquid, July 2023 to 20 March 2026. The MEDIAN variant of your small grid is judged: the main prediction needs a median t that is HIGH (naming legs is a choice among many, and the bar also rises with the number of claims this tree has tested; it is stated in your task), at least 50 trades in at least 20 separate periods, AND a gain per trade before costs of at least twice its costs; the placebos must show nothing and half of the side predictions must hold. (2) REPLICATION, where it is possible: the same rule, unchanged, on the SAME COINS on BINANCE from September 2020 to April 2023 (data you cannot query). A rule whose coins did not trade there then, or whose condition uses Hyperliquid's own tables, cannot be replicated; it goes on, and must pass the next check at twice the bar. (3) CONFIRMATION: the main prediction, unchanged, ONCE on Hyperliquid from 21 March to 24 November 2026. You learn only passed or failed; a rule that fails, or that made too few trades there to be measured, is closed for good.

COSTS. A spread trades two legs: a round trip costs about 21 bps of the pair's notional plus each leg's funding, and the gain per trade before costs must be at least twice that. A spread's deviation over a week is often 2 to 5 percent, so an entry at 2 deviations can clear costs only if the gap really closes; many small trades do not.

HOW THE CAMPAIGN WORKS. The search is a TREE rooted in claims (THE TREE below). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. NEW CLAIM: the mechanism and 3 to 6 predictions - the spread rule itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. MEASURE AGAIN: a claim that came close can be measured another way; each new measurement raises the bar, and after three without coherence it is refuted. A claim that passes all three checks is reported; nothing is traded by this campaign.

YOU CAN WORK WITH THE DATA (see WORKING WITH THE DATA in your instructions). A counted "spread" query measures one spread rule on development; each one raises the bar of your claim, so use it for the one rule your mechanism predicts, not to search pairs. RESEARCH NOTES at the top of the tree are facts earlier turns established; build on them and leave notes. A literature task starts with your own arXiv search (pairs trading in cryptocurrencies, cointegration breakdown, lead-lag between coins, sector rotation, relative-value and basis trades, funding-rate arbitrage)."""


def main(base, out, *rest):
    kv = dict(x.split("=", 1) for x in rest)
    name = kv.get("name", "council-trade-1"); snap = kv["snapshot"]
    c = json.load(open(base))
    c["name"] = c["campaign"] = name; c["out"] = "~/algopipe-runs/pilots/" + name
    c["budget"] = {"proposals": int(kv.get("proposals", 40)), "usd": float(kv.get("usd", 30))}
    hl = lambda frm, to: {"schema": "data/1", "snapshot": snap, "venue": "hyperliquid", "bar": "1h", "tables": ["bars", "funding"], "from": frm, "to": to, "factor": "hl:perp:BTC",
                          "funding_time_round": "none", "precision": "float32", "sources": ["hyperliquid_s3", "hyperliquid_api"]}
    c["data"] = {"hl1h_dev": hl("2023-05-01 00:00", DEV[1]), "hl1h_c": hl("2025-09-01 00:00", HID[1]), "hl1h_v": hl("2025-09-01 00:00", HID[1]),
                 "bn1h_rep": {"schema": "data/1", "snapshot": snap, "venue": "binance", "bar": "1h", "tables": ["bars", "funding"], "from": "2020-06-01 00:00", "to": REP[1],
                              "factor": "binance:perp:BTCUSDT", "precision": "float32", "funding_time_round": "1m"}}
    t = copy.deepcopy(c["timeframes"]["4h"]); t.pop("ml", None)
    t["dev"] = {"data": "hl1h_dev", "from": DEV[0], "to": DEV[1]}
    t["validation"] = {"gate": "all(validation, net > 0 and tstat >= 1)", "windows": [{"name": "hyperliquid_2026_mar_nov_1h", "data": "hl1h_v", "from": HID[0], "to": HID[1]}]}
    t["holdout"] = {"windows": []}; t["tradable_check"] = False
    c["timeframes"] = {"1h": t}
    c["tree"] = {"path": "~/algopipe-runs/tree/trade", "universe": {"min_adv_usd": 2e6}, "edge_cost": 2.0, "trial_bar": True, "rep_required": True, "replicate_private": True,
                 "main_test": ["trade"], "majors": MAJORS, "derive": False, "closed_from": [], "foci": FOCI,
                 "replicate": {"1h": {"data": "bn1h_rep", "from": REP[0], "to": REP[1], "label": "Binance perpetuals from September 2020 to April 2023 (before this exchange's history)",
                                      "inputs": "prices, volume, funding, and anything built from them"}},
                 "confirm": {"1h": {"data": "hl1h_c", "from": HID[0], "to": HID[1], "final": True, "label": "Hyperliquid from 21 March to 24 November 2026"}},
                 "observe": {"steps": 4, "queries": 4, "claims": 2, "steps_by": {"explorer": 2}}}
    c["screen"] = dict(c["screen"], extra=[]); c["brief"] = BRIEF
    c["scout"] = {"data": "Hyperliquid perpetuals on 1-hour bars from mid 2023 (open, high, low, close, volume, hourly funding) and Binance perpetuals on the same bars from 2020. "
                          "Wanted: intraday and multi-day trading RULES with exits (breakouts, trend following with trailing stops, mean reversion with targets, stop-loss rules, "
                          "time-of-day and day-of-week effects, lead-lag between large coins). Not held: order books, taker flow, open interest, spot markets, news."}
    if kv.get("flow"):                                                       # the second campaign: entries that read Hyperliquid's flow tables
        for k in ("hl1h_dev", "hl1h_c", "hl1h_v"):
            c["data"][k]["tables"] = ["bars", "funding", "hl_flow", "ext:hl_minute", "ext:hl_oiflow", "ext:hl_prem"]
        c["tree"].update(rep_required=False, main_test=["trade", "timing"], foci=FLOW_FOCI)
        c["tree"]["replicate"]["1h"]["inputs"] = "prices, volume and funding only (a rule that uses Hyperliquid's flow, open interest or premium is not replicated and must pass confirmation at twice the bar)"
        c["brief"] = FLOW_BRIEF
        c["scout"]["data"] = ("Hyperliquid perpetuals on 1-hour bars: prices, volume, funding; liquidations by side and taker flow opening and closing positions (from May 2025); open-interest "
                              "changes and realised variance inside the hour, and the premium over the oracle (from September 2023). Wanted: liquidation cascades and what follows them, forced "
                              "deleveraging, open interest and subsequent returns, order-flow imbalance and reversal, price impact of forced trades, perp premium dynamics.")
    if kv.get("statarb"):                                                    # spreads between two legs: the main prediction is a "spread" test; nothing is implemented
        c["tree"].update(rep_required=False, main_test=["spread"], foci=STAT_FOCI, max_impl=0)
        c["tree"]["replicate"]["1h"]["inputs"] = "prices, volume and funding of the same coins (a rule whose coins did not trade there, or whose condition uses Hyperliquid's own tables, is not replicated and must pass confirmation at twice the bar)"
        c["brief"] = STAT_BRIEF.replace("{COINS}", kv.get("coins", "BTC, ETH, SOL"))
        c["scout"]["data"] = ("Hyperliquid perpetuals on 1-hour bars: prices, volume, funding, open-interest changes, the premium over the oracle. Wanted: pairs trading and statistical "
                              "arbitrage in cryptocurrencies, cointegration and its breakdown, lead-lag and rotation between coins and sectors, relative-value trades, funding-rate "
                              "arbitrage, conditions under which spreads revert or trend.")
    for role in ("refiner", "contrarian"):                                    # another model in that seat
        if kv.get(role):
            for m in c["council"]["members"]:
                if m["role"] == role:
                    m["id"] = kv[role]
    if kv.get("tree"):                                                       # a fresh tree (a comparison of council line-ups starts both arms from nothing)
        c["tree"]["path"] = "~/algopipe-runs/tree/" + kv["tree"]
    if kv.get("reader"):                                                     # an outside reader compares every formula with its text before it is measured
        c["council"]["reader"] = {"id": kv["reader"], "max_tokens": 6000, "reasoning": {"enabled": True, "effort": "medium"}, "timeout": 600}
    if kv.get("explorer"):                                                   # another model in the explorer's seat
        for m in c["council"]["members"]:
            if m["role"] == "explorer":
                m["id"] = kv["explorer"]
    c.pop("kb", None)
    json.dump(c, open(out, "w"), indent=2)
    print(name, "| brief", len(BRIEF), "chars | data", list(c["data"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
