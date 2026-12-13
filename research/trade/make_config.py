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
    c.pop("kb", None)
    json.dump(c, open(out, "w"), indent=2)
    print(name, "| brief", len(BRIEF), "chars | data", list(c["data"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
