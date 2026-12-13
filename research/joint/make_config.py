"""The joint Hyperliquid + Binance campaign's config, from the first mechanism campaign's.

What changes: every claim's main prediction is replicated on Binance's long history and confirmed once on six later
Hyperliquid months before anything is implemented; the final shot is on the months after that. The campaign therefore
uses only inputs that exist in all of those periods (no exchange-state or minute tables: their archive is patchy from
mid-September 2026). A new tree: the old one's claims were built on tables this campaign does not hold.
Usage: make_config.py pilots/council_mech_1.json OUT.json [name=council-joint-1] [snapshot=research-20261211-hlcoh2] [observe=1] [merged=1] [spot=1] [depth=1] [usd=30] [proposals=40]
observe=1: the members work in sessions with the data (pilot.observe), and main formulas closed in the earlier trees are not accepted again."""
import copy, json, sys

DEV = ("2024-01-01 00:00", "2026-03-21 00:00"); CONF = ("2026-03-21 00:00", "2026-09-21 00:00"); VAL = ("2026-09-21 00:00", "2026-11-25 00:00")
REP_FROM = {"4h": "2021-06-01 00:00", "1d": "2021-01-01 00:00"}
COMMON = "prices, volume, taker buy volume (tbi), funding, and anything built from them"

BRIEF = """Find strategies that earn money trading HYPERLIQUID perpetual futures, each built on an explicit economic CLAIM: who is forced or biased into trading, who takes the other side, and why the price has not adjusted yet. This campaign differs from every earlier one in how a claim is checked, because the record is plain: about 260 mechanism claims were tested on Hyperliquid, 22 were coherent on development, and not one strategy built on them survived later data. Patterns found on one exchange's short history do not last. So a claim now has to show itself THREE times before a strategy is built on it.

THE THREE CHECKS OF A CLAIM. (1) DEVELOPMENT: Hyperliquid, January 2024 to 20 March 2026. Your predictions are measured there over their whole small grid and the MEDIAN variant is judged: the main prediction needs a median t of at least 2 AND an effect before costs of at least twice its trading costs; the placebos must show nothing and at least half of the side predictions must hold. Then the claim is COHERENT. (2) REPLICATION: the main prediction, unchanged, on BINANCE perpetuals from 2021 to March 2026: another exchange, and three years before Hyperliquid had enough coins. A mechanism about leverage, funding, liquidation or crowd behaviour should be visible there too; if it is absent (median t below 1) the claim is closed. The formula must therefore use inputs both exchanges have: prices, volume, taker buy volume (tbi), funding, and anything built from them. A formula Binance cannot compute (the 'bn' join, Hyperliquid's liquidation and opening/closing flow) is not replicated, and the claim must then clear a higher bar in the next check. (3) CONFIRMATION: the main prediction, unchanged, ONCE on Hyperliquid from 21 March to 20 September 2026, six months nobody develops on. You learn only passed or failed; a failed claim is closed for good. Only a claim that passes all three may be implemented.

WHERE THE MONEY CAN BE. Trading costs about 10 bps a side (4.5 bps taker fee plus 5.9 bps slippage; about 21 bps a round trip) plus funding on every position. A study of every fill on Hyperliquid showed where short-horizon profit goes: takers lose about 3 bps within a minute of each trade to the resting orders they hit, the accounts that lose do not keep losing in a way that can be followed, and resting the orders instead of crossing the spread gives the saving back through fills that come when the price is moving against the order. So nothing at the scale of a few bps per trade is collectable here. A claim is worth making only where ONE trade can earn several times its cost: positions held for days to weeks, rare and large dislocations, funding and carry, and effects that exist on every perpetual-futures exchange. Each new-claim task names one of these areas.

THE DATA (4h and daily bars). Hyperliquid: prices and volumes, hourly funding, and from every fill since May 2025 liquidations by side (liq) and taker flow that opens and closes positions (open_flow, close_flow) - short history, Hyperliquid only. For the same coin on Binance (the 'bn' join): its price and funding (px_gap, fund_gap: the gaps between the exchanges), its taker flow, open interest and the long/short ratios of all accounts and of top traders. NOT HELD in this campaign: Hyperliquid's own open interest, premium, order-book spread and the minute tables (oi_chg, oi_turn, prem, spread, hl_minute, hl_oiflow, hl_prem, hl_book); a formula that uses them is rejected. They were searched at length in earlier campaigns and their archive is incomplete in the later months.

HOW THE CAMPAIGN WORKS. The search is a TREE rooted in claims (THE TREE below). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. NEW CLAIM: the mechanism and 3 to 6 predictions - the effect itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. MEASURE AGAIN: a claim that came close can be measured another way; each new measurement raises the bar, and after three without coherence it is refuted. FINAL SHOT: a claim that passes all three checks has the book of its main prediction (the same formula, grid and holding periods; long the top and short the bottom of the ranking, tuned walk-forward on development) run ONCE on Hyperliquid from 21 September to 24 November 2026, which you never see: it must be profitable there, also with costs doubled and with trades one bar late, with no coin making more than 40% of the profit. So the main prediction IS the strategy: state it as you would trade it. You learn only passed or not passed, and the claim is closed either way. A strategy that passes goes to paper trading on live data.

WHAT EARLIER WORK FOUND on Hyperliquid development data (raw material, not claims): (i) slow momentum over two to three weeks is the sturdiest effect (about +40% a year before the checks above, t a little over 2, weak in 2026); (ii) coins whose longs were just flushed rebound over half a day to two days, but trading costs take most of it; (iii) buying high-funding coins pays its gain away in funding; (iv) what ranked coins on Binance in earlier campaigns (taker accumulation, illiquidity, the crowd's long/short ratio) did not carry over to Hyperliquid when developed on Binance alone - this campaign asks the opposite question: what holds on BOTH. CLOSED on Hyperliquid (had their shot, did not pass; do not propose them or close relatives): oracle-discount recovery on majors, slow residual drift, young-listing hype decay, slow price location with or without funding, Binance taker flow leading Hyperliquid, composites of screen formulas, the minute-level rebound after a sharp fall, sliced forced short covering, risk-on range tops, skilled or losing account cohorts (following or fading them), and the long-exit rebound with a no-trade band.

SIZE THE BOOK TO HYPERLIQUID: a top_bottom book trades nothing while fewer than min_names coins pass the universe filters, and n_long + n_short should be about two fifths of the names. Names passing a 7-day average volume filter: at $1M a day about 53 in 2024, 75 in 2025, 62 in 2026; at $5M about 18, 34, 25. Timing ideas on the largest coins are welcome: a universe with top_n_by_adv of 3 to 5 is BTC, ETH, SOL and their peers, with a book that is long or short them on a condition. A top_bottom book can carry a no-trade band ("keep": K): a held name stays while it ranks within the top or bottom n + K, which cuts turnover several times over. Every implementation is a formula idea with a grid (no learned models). An idea whose tuned daily returns correlate 0.7 or more with one already judged is the same idea and is not judged again. The council has {n_max} implementations in all; claims and their tests do not count against that."""


OBSERVE = """

YOU CAN NOW WORK WITH THE DATA (see WORKING WITH THE DATA in your instructions). The first campaign on this tree proposed 207 claims from the brief alone; 185 were refuted at the first measurement, mostly because the forcing in the story was never checked: it did not happen often enough, or not in the coins the story named, or the price had already moved. Use your free queries to check the story BEFORE you state it: count the events, describe the input, relate it to what else should move. The search works like a proof search: many candidate claims, each developed against the data and then verified by checks that do not bend - but unlike a proof checker, the verification here is statistical, so a pattern you found by looking at returns many times is worth less than one your mechanism predicted, and the bar rises with every counted query. RESEARCH NOTES at the top of the tree are facts earlier turns established; build on them, and leave notes for the next turn. A literature task starts with your own arXiv search."""


DEPTH_FOCI = [
    {"name": "thin_book", "text": "LEVERAGE OVER A THIN BOOK: a coin whose resting liquidity is small next to what is traded or held with leverage; say who must trade through that book, "
                                   "when, and what the price does while they do and after they are done"},
    {"name": "thinning", "text": "A BOOK THAT CHANGES: resting liquidity that drains or refills over days (makers stepping back or coming in); say why makers move and what it tells about "
                                  "the days ahead"},
    {"name": "tilt", "text": "A PERSISTENT TILT between the bid and the ask side of the book over days (not minutes): who is resting on the heavy side and why, and whether the price "
                              "moves toward or away from it"},
    {"name": "spread", "text": "THE SPREAD as a price of risk: a coin whose spread is wide or widening relative to its own past and to its volatility; who is being paid for what"},
    {"name": "free", "text": ""},
]

DEPTH = """

NEW DATA IN THIS CAMPAIGN: HYPERLIQUID'S ORDER BOOK. The spot-market campaign before this one (120 claims) brought two claims through every check; both earned money on the hidden months but too little and from too few coins to pass. This campaign adds the one thing no council has seen: what is RESTING in the book. EVERY NEW CLAIM'S MAIN PREDICTION MUST USE IT. The spot tables above stay available for side predictions and conditions.
ext(name='hl_depth', field=F), per Hyperliquid perp, sampled four times a day (the hours ending 00:00, 04:00, 12:00, 20:00 UTC; a bar reads the newest sample, at most 9 hours old), from April 2023:
  spr             median bid-ask spread in bps (0.1 for BTC, 3 to 8 for a typical coin)
  dep_b, dep_a    dollars resting in the best 20 bid / ask price levels (millions for BTC, tens of thousands for a small coin)
  span_b, span_a  how far those 20 levels reach from the mid, in bps (3 for BTC, 20 to 100 for a small coin) - so dep is NOT depth to a fixed distance
  den             dollars per bp of price over those levels, both sides together: the comparable measure of how thick the book is; use log(ext(name='hl_depth', field='den'))
  imb             (dep_b - dep_a) / (dep_b + dep_a), averaged over the hour: above 0 = more resting on the bid
  top_b, top_a    dollars at the best bid and the best ask
It is a slow reading of the book near the touch, four times a day: nothing here can see a move minutes ahead, and trading costs (about 10 bps a side) rule out anything fast. Thickness is strongly tied to volume and volatility, which you already have: a claim must say what the book adds beyond them, and its placebo or side prediction should show it (for example the same ranking by volume alone must NOT work). log(den) - logadv() compares the book with what is traded; the coin's open interest on Binance (the 'bn' join) compares it with leverage. Hyperliquid's own open interest is not held. Binance has no such table, so these claims cannot be replicated there and must clear the higher confirmation bar. Seven days in July 2026 are missing."""

SPOT_FOCI = [
    {"name": "spot_led", "text": "SPOT-LED versus LEVERAGE-LED moves: a rise bought with cash in the spot market and a rise built with perp leverage look the same in price, "
                                  "but different people hold them afterwards; say which lasts and why, using the share of trading that is spot and who is the taker in each market"},
    {"name": "korea", "text": "KOREAN RETAIL (Upbit): a coin's own price premium in Korea and the share of its trading done there measure retail attention that arrives late and leaves "
                              "suddenly; say what the rest of the market does when it arrives and when it leaves"},
    {"name": "basis", "text": "THE BASIS between the perp and spot: who pays to be leveraged long or short this coin beyond funding, and what happens to the price when that crowd must unwind"},
    {"name": "coinbase", "text": "US DEMAND (Coinbase): the market-wide Coinbase BTC premium as a state of the market (timing tests on the largest coins, or a condition for a ranking), "
                                  "and a coin's own Coinbase premium or share of trading"},
    {"name": "free", "text": ""},
]

SPOT = """

NEW DATA IN THIS CAMPAIGN: THE SPOT MARKETS. Until now the council saw only perpetual futures. Three campaigns on those inputs (469 claims) found one thing strong enough to hold on development - slow trend in several forms - and it lost money in the later months. What the perp data cannot show is WHO is buying: cash in the spot market, leverage on the perp, Korean retail, US accounts. These tables are per coin, from 2020, known at each 4h close, and identical on both exchanges' panels, so a claim on them replicates on Binance unchanged. EVERY NEW CLAIM'S MAIN PREDICTION MUST USE AT LEAST ONE OF THEM.
- Dollars traded per bar, additive (sum(x, N) over N bars; a daily bar already holds its day): ext(name='spotflow', field=F) with F = sp_qv (Binance spot), sp_tb (of which taker buys), pf_qv (the Binance perp), pf_tb (of which taker buys), kr_qv (Upbit, Korea).
  share of trading that is spot:  sum(ext(name='spotflow', field='sp_qv'), 18) / (sum(ext(name='spotflow', field='sp_qv'), 18) + sum(ext(name='spotflow', field='pf_qv'), 18))
  spot taker imbalance in [-1, 1]:  (2 * sum(ext(name='spotflow', field='sp_tb'), 18) - sum(ext(name='spotflow', field='sp_qv'), 18)) / sum(ext(name='spotflow', field='sp_qv'), 18)   (the same with pf_tb, pf_qv for the perp)
  Korea's share:  sum(ext(name='spotflow', field='kr_qv'), 18) / (sum(ext(name='spotflow', field='kr_qv'), 18) + sum(ext(name='spotflow', field='sp_qv'), 18))
- ext(name='spot', field='basis'): Binance perp price / Binance spot price - 1 for the coin (a few bps; above 0 = the perp is bid over spot). ext(name='spot', field='kr_prem'): the coin's price on Upbit over its Binance spot price, relative to BTC's (the coin's OWN Korean premium, net of the won's general premium; missing for coins Upbit does not list - about 230 are listed).
- Daily, known at the day's close: ext(name='cb', field='cb_prem') the coin's own Coinbase premium relative to BTC's; ext(name='cb', field='cb_btc') Coinbase BTC-USD over Binance BTCUSDT - 1, ONE number for the whole market (US demand; use it as a condition or in a timing test, it cannot rank coins); ext(name='cbflow', field='cb_qv') dollars traded on Coinbase that day.
A coin without a spot market, an Upbit listing or a Coinbase listing has no value there and drops out of a ranking on it, so check with a free "describe" how many coins a formula covers before you build on it. Only markets listed today are in the Upbit and Coinbase tables."""

MERGED = """

WHAT THE LAST TWO CAMPAIGNS SHOWED (318 claims on this tree). Thirteen claims were coherent on development. Six were absent on Binance, four failed confirmation, and three trend-type books (sustained taker buying, range leaders in a rising market, momentum net of funding) passed both and then lost money together in the two months after. Trend-following in its usual forms is therefore well explored here; a new claim should not be another way of ranking coins by how much they have risen. Members who checked their story with free queries before stating it, and members who built on the RESEARCH NOTES, produced claims that held more often; claims that copied a near miss with a small change did not. Costs of your turn: steps are limited, so ask the few questions that would change your mind."""


def main(base, out, *rest):
    kv = dict(x.split("=", 1) for x in rest)
    name = kv.get("name", "council-joint-1"); snap = kv.get("snapshot", "research-20261211-hlcoh2")
    c = json.load(open(base)); d0 = c["data"]
    c["name"] = c["campaign"] = name; c["out"] = "~/algopipe-runs/pilots/" + name
    c["budget"] = {"proposals": int(kv.get("proposals", 40)), "usd": float(kv.get("usd", 30))}
    hl = lambda bar, frm, to, extra: {"schema": "data/1", "snapshot": snap, "venue": "hyperliquid", "bar": bar, "tables": ["bars", "funding", "hl_flow"], "from": frm, "to": to,
                                      "factor": "hl:perp:BTC", "flow_from": "bn", "funding_time_round": "none", "extra": copy.deepcopy(extra)}
    x4, x1 = d0["hl_dev"]["extra"], d0["hl1d_dev"]["extra"]
    bn = lambda k: dict(copy.deepcopy(d0[k]), to=DEV[1])
    c["data"] = {"hl_dev": dict(hl("4h", "2023-06-01 00:00", DEV[1], x4), sources=d0["hl_dev"].get("sources")), "hl1d_dev": hl("1d", "2023-06-01 00:00", DEV[1], x1),
                 "hl_c": hl("4h", "2025-09-01 00:00", CONF[1], x4), "hl1d_c": hl("1d", "2025-09-01 00:00", CONF[1], x1),
                 "hl_v": hl("4h", "2026-03-01 00:00", VAL[1], x4), "hl1d_v": hl("1d", "2026-03-01 00:00", VAL[1], x1),
                 "bn_dev": bn("bn_dev"), "bn1d_dev": bn("bn1d_dev")}
    if c["data"]["hl_dev"]["sources"] is None:
        del c["data"]["hl_dev"]["sources"]
    PASS = ("all(confirm, net > 0 and tstat >= 0.5 and top_instrument_share <= 0.4 and top_tenth_share < 1) and all(robust(delay_bars=1), net > 0) "
            "and all(robust(cost_multiplier=2), net > 0)")
    c["pass"] = PASS; tf = {}
    for bar, pre, also in (("4h", "hl", "bn_dev"), ("1d", "hl1d", "bn1d_dev")):
        t = copy.deepcopy(c["timeframes"][bar])
        t["dev"] = {"data": pre + "_dev", "from": DEV[0], "to": DEV[1], "also": [{"name": f"binance {bar}, same period", "data": also, "from": DEV[0], "to": DEV[1], "gate": "net > 0"}]}
        t["validation"] = {"gate": "all(validation, net > 0 and tstat >= 0.5)", "windows": [{"name": f"hyperliquid_2026_sep_nov_{bar}", "data": pre + "_v", "from": VAL[0], "to": VAL[1]}]}
        t["holdout"] = {"windows": []}; t["pass"] = PASS; t["tradable_check"] = False
        tf[bar] = t
    c["timeframes"] = tf
    lab = lambda bar: {"label": f"Binance perpetuals, {REP_FROM[bar][:4]} to March 2026", "inputs": COMMON}
    c["tree"] = {"path": "~/algopipe-runs/tree/joint", "universe": {"min_adv_usd": 2e6}, "edge_cost": 2.0,
                 "replicate": {"4h": {"data": "bn_dev", "from": REP_FROM["4h"], "to": DEV[1], **lab("4h")}, "1d": {"data": "bn1d_dev", "from": REP_FROM["1d"], "to": DEV[1], **lab("1d")}},
                 "confirm": {b: {"data": k, "from": CONF[0], "to": CONF[1], "label": "Hyperliquid from 21 March to 20 September 2026"} for b, k in (("4h", "hl_c"), ("1d", "hl1d_c"))}}
    if kv.get("observe"):
        c["tree"]["observe"] = {"steps": 4, "queries": 4, "claims": 2}
        c["tree"]["closed_from"] = ["~/algopipe-runs/tree/hl", "~/algopipe-runs/tree/hl-acct"]
        c["brief"] = BRIEF + OBSERVE
    if kv.get("merged"):
        # one hidden window, 21 March to 24 November 2026: a claim's confirmation, then its book judged there as a strategy.
        # Two months on their own could not tell a false signal from a bad stretch (three trend books lost there together).
        win = (CONF[0], VAL[1]); PASS2 = PASS.replace("tstat >= 0.5", "tstat >= 1").replace("<= 0.4", "<= 0.35")
        for k in ("hl_c", "hl1d_c", "hl_v", "hl1d_v"):
            c["data"][k]["from"] = "2025-09-01 00:00"; c["data"][k]["to"] = VAL[1]
        c["pass"] = PASS2
        for bar, pre in (("4h", "hl"), ("1d", "hl1d")):
            t = c["timeframes"][bar]; t["pass"] = PASS2
            t["validation"] = {"gate": "all(validation, net > 0 and tstat >= 1)", "windows": [{"name": f"hyperliquid_2026_mar_nov_{bar}", "data": pre + "_v", "from": win[0], "to": win[1]}]}
            c["tree"]["confirm"][bar].update({"from": win[0], "to": win[1], "final": True, "label": "Hyperliquid from 21 March to 24 November 2026"})
        c["tree"]["derive"] = False
        if c["tree"].get("observe"):
            c["tree"]["observe"]["steps_by"] = {"explorer": 2}
        b = c["brief"]
        for a, z in (("ONCE on Hyperliquid from 21 March to 20 September 2026, six months nobody develops on.", "ONCE on Hyperliquid from 21 March to 24 November 2026, eight months nobody develops on."),
                     ("run ONCE on Hyperliquid from 21 September to 24 November 2026, which you never see: it must be profitable there, also with costs doubled and with trades one bar late, with no coin making more than 40% of the profit.",
                      "judged ONCE as a strategy on the same eight hidden months: it must be profitable there with t of at least 1, also with costs doubled and with trades one bar late, with no coin making more than 35% of the profit."),
                     ("FINAL SHOT:", "THE STRATEGY:"),
                     ("The first campaign on this tree proposed 207 claims from the brief alone; 185 were refuted at the first measurement,", "The first campaign on this tree proposed 217 claims from the brief alone; 193 were refuted at the first measurement,")):
            assert b.count(a) == 1, a[:50]
            b = b.replace(a, z)
        c["brief"] = b + MERGED
    c["screen"]["extra"] = []
    if kv.get("spot"):
        # the spot-market tables (research/spot/build.py): keyed by asset, so both exchanges' panels read the same series
        for k, d in c["data"].items():
            d["tables"] = d["tables"] + ["ext:spot", "ext:spotflow", "ext:cb", "ext:cbflow"]; d["snapshot"] = snap
        c["tree"]["main_needs"] = ["spot", "spotflow", "cb", "cbflow"]
        F = lambda f: f"ext(name='spotflow', field='{f}')"
        share = f"sum({F('sp_qv')}, {{L}}) / (sum({F('sp_qv')}, {{L}}) + sum({F('pf_qv')}, {{L}}))"
        c["screen"]["extra"] = [share, f"delta({share}, {{L}})", f"(2 * sum({F('sp_tb')}, {{L}}) - sum({F('sp_qv')}, {{L}})) / sum({F('sp_qv')}, {{L}})",
                                f"(2 * sum({F('sp_tb')}, {{L}}) - sum({F('sp_qv')}, {{L}})) / sum({F('sp_qv')}, {{L}}) - (2 * sum({F('pf_tb')}, {{L}}) - sum({F('pf_qv')}, {{L}})) / sum({F('pf_qv')}, {{L}})",
                                "ext(name='spot', field='basis')", "mean(ext(name='spot', field='basis'), {L})", "ext(name='spot', field='kr_prem')", "delta(ext(name='spot', field='kr_prem'), {L})",
                                f"sum({F('kr_qv')}, {{L}}) / (sum({F('kr_qv')}, {{L}}) + sum({F('sp_qv')}, {{L}}))", f"log(sum({F('kr_qv')}, {{L}}) / delay(sum({F('kr_qv')}, {{L}}), {{L}}))",
                                "ext(name='cb', field='cb_prem')", "delta(ext(name='cb', field='cb_prem'), {L})",
                                f"sum(ext(name='cbflow', field='cb_qv'), {{L}}) / (sum(ext(name='cbflow', field='cb_qv'), {{L}}) + sum({F('sp_qv')}, {{L}}))"]
        c["tree"]["foci"] = SPOT_FOCI
        c["tree"]["rep_inputs"] = "every spot table below (they are keyed by coin, so Binance's panel reads the same series), prices, volume, funding"
        for b in c["tree"]["replicate"]:
            c["tree"]["replicate"][b]["inputs"] = c["tree"]["rep_inputs"]
        c["brief"] = c["brief"] + SPOT
        c["scout"]["data"] += (" NEW in this campaign, per coin since 2020: dollars traded and taker buys on Binance SPOT next to the Binance perp, the perp-spot basis, the coin's price premium and "
                               "dollars traded on Upbit (Korea's retail exchange) and on Coinbase, and the market-wide Coinbase BTC premium. Papers on spot-led versus leverage-led moves, "
                               "regional premiums and retail attention are wanted.")
    c["scout"] = {"data": "Hyperliquid perps on 4h and daily bars from 2024: prices, volume, hourly funding, liquidations by side and opening/closing taker flow (from May 2025); "
                          "Binance perps from 2020 on the same bars: prices, volume, taker buy/sell volume, funding, open interest, long/short ratios of all accounts and of top traders. "
                          "Ideas that should hold on both exchanges are wanted. Not held: order books, individual accounts, options, on-chain flows, news and social data."}
    co = c["council"]
    for k in ("steward", "data_engineer", "data_desk"):
        co.pop(k, None)
    c.pop("kb", None)                                            # earlier campaigns' strategies were developed on months this one confirms on
    if kv.get("depth"):
        for k, d in c["data"].items():
            d["snapshot"] = snap
            if d["venue"] == "hyperliquid":
                d["tables"] = d["tables"] + ["ext:hl_depth"]
        D = lambda f: f"ext(name='hl_depth', field='{f}')"
        c["screen"]["extra"] = c["screen"]["extra"] + [f"log({D('den')})", f"delta(log({D('den')}), {{L}})", f"log({D('den')}) - logadv()", f"delta(log({D('den')}) - logadv(), {{L}})",
                                                       D("imb"), f"mean({D('imb')}, {{L}})", f"log({D('spr')})", f"delta(log({D('spr')}), {{L}})", f"log({D('top_b')} / {D('top_a')})",
                                                       f"log({D('span_b')} + {D('span_a')})"]
        c["tree"]["foci"] = DEPTH_FOCI; c["tree"]["main_needs"] = ["hl_depth"]
        for t in c["timeframes"].values():                                    # a book on the depth table cannot be run on Binance at all
            t["dev"].pop("also", None)
        c["brief"] = c["brief"] + DEPTH
    c.setdefault("brief", BRIEF)
    if not kv.get("observe"):
        c["brief"] = BRIEF
    json.dump(c, open(out, "w"), indent=2)
    print(name, "| brief", len(BRIEF), "chars | data", list(c["data"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
