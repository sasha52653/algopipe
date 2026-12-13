"""The Binance-first campaign's config, from the spot campaign's (pilots/council_spot_1.json).

Why: on Hyperliquid's 2.2 development years a strategy needs a true Sharpe of about 1.35 to reach t 2, and about 1.2 to
reach t 1 on the eight hidden months, so a real but modest edge could not pass; and with some 700 claims measured, the
best development results (t 3 to 3.9) were what luck gives. Here a claim is DEVELOPED on Binance's five years, must beat
the tree's luck bar (tree.trial_bar), is replicated on Hyperliquid's development years and confirmed on Hyperliquid's
hidden months, where its book is judged once. A new tree: trials are counted from zero on this development data.
Usage: make_config.py pilots/council_spot_1.json OUT.json [name=council-bn-1] [usd=30]"""
import copy, json, sys

DEV_FROM = {"4h": "2021-06-01 00:00", "1d": "2021-01-01 00:00"}; DEV_TO = "2026-03-21 00:00"; HL_FROM = "2024-01-01 00:00"; WIN = ("2026-03-21 00:00", "2026-11-25 00:00")

BRIEF = """Find effects that earn money on crypto perpetual futures and are REAL: present on Binance over five years, present on Hyperliquid, and still there in months nobody has looked at. Each is an explicit economic CLAIM: who is forced or biased into trading, who takes the other side, and why the price has not adjusted. The strategy is traded on Hyperliquid.

WHY THIS CAMPAIGN IS BUILT DIFFERENTLY. Five campaigns developed about 700 claims on Hyperliquid's two years. Fourteen looked strong there (t between 2 and 3.9); none survived as a strategy. Two sums explain it. (1) The best of 700 worthless ideas reaches t 3.1 by luck alone, so those results were what luck gives. (2) t is about Sharpe x sqrt(years): on two years only a Sharpe above 1.35 can reach t 2, so a real but modest edge could never be told from noise there. So now: claims are DEVELOPED ON BINANCE, June 2021 to 20 March 2026 (almost five years, 150 to 400 coins, bull and bear markets), where a Sharpe of 0.9 is visible; and THE BAR RISES WITH EVERY CLAIM THIS TREE MEASURES - a main prediction must beat what the best of that many worthless ideas would show (each task states the bar: it starts at 2.0, is about 2.3 after 100 claims and 2.7 after 300). A campaign that proposes many weak claims only raises the bar for the good ones: propose what you expect to hold over five years, and use your free queries to find out before you commit.

THE CHECKS OF A CLAIM. (1) DEVELOPMENT on Binance: every prediction over its whole small grid, the MEDIAN variant judged; the main prediction needs the bar above AND an effect before costs of at least twice its trading costs; placebos must show nothing and at least half of the side predictions must hold. (2) REPLICATION on Hyperliquid, January 2024 to 20 March 2026: the main prediction, unchanged; if the effect is absent there (median t below 1), or cannot be measured there (an input Hyperliquid's panel lacks, an event too rare in two years, a book that needs more coins than Hyperliquid has), the claim is closed. Use inputs both exchanges have: prices, volume, taker buy volume (tbi), funding, Binance's open interest and long/short ratios (on Hyperliquid's panel these are the same coin's Binance values), and the spot tables below. (3) CONFIRMATION on Hyperliquid, 21 March to 24 November 2026, eight months nobody develops on: the main prediction once, then THE STRATEGY - the book of the main prediction (the same formula, grid and holding periods; long the top and short the bottom of the ranking; parameters tuned walk-forward on Binance) judged once on those months: profitable with t of at least 1, also with costs doubled and with trades one bar late, with no coin making more than 35% of the profit. You learn only passed or not passed; the claim is closed either way. So the main prediction IS the strategy: state it as you would trade it. A strategy that passes goes to paper trading.

WHERE THE MONEY CAN BE. Trading costs about 10 bps a side plus funding on every position. A study of every fill on Hyperliquid showed that anything worth a few bps per trade goes to the resting orders, not to takers. A claim is worth making only where ONE trade can earn several times its cost: positions held for days to weeks, rare and large dislocations, funding and carry, and effects every perpetual-futures exchange shares. Each new-claim task names an area.

THE DATA (4h and daily bars; Binance from 2021, Hyperliquid from 2024). Per coin: prices and volumes, taker buy volume, funding, open interest and the long/short ratios of all accounts and of top traders (Binance's). SPOT MARKETS, per coin since 2020, identical on both exchanges' panels: dollars traded per bar, additive - ext(name='spotflow', field=F) with F = sp_qv (Binance spot), sp_tb (of which taker buys), pf_qv (Binance perp), pf_tb (of which taker buys), kr_qv (Upbit, Korea); ext(name='spot', field='basis') the perp's premium over spot and ext(name='spot', field='kr_prem') the coin's own Korean premium; daily ext(name='cb', field='cb_prem') the coin's own Coinbase premium, ext(name='cb', field='cb_btc') the market-wide Coinbase BTC premium (one number: a condition or a timing input, it cannot rank coins) and ext(name='cbflow', field='cb_qv') dollars traded on Coinbase. NOT HELD here: Hyperliquid's liquidations and opening/closing flow, its order book, premium and open interest, and the gaps between the exchanges (liq, open_flow, close_flow, px_gap, fund_gap): Binance has none of them, so a formula that uses them is rejected.

WHAT EARLIER WORK FOUND (raw material, not claims). On Hyperliquid: slow momentum over two to three weeks was the sturdiest effect and lost money from September 2026; rebounds after flushed longs are eaten by costs; high funding is paid away. With the spot tables: momentum weighted by the share of trading done in spot (in less liquid coins) and a coin's own Coinbase premium each passed every check and earned 10 to 17% a year on the hidden months, but with t below 1 and most of the profit from one coin. On Binance, earlier campaigns found that taker accumulation, illiquidity and the crowd's long/short ratio ranked coins there and did not carry over to Hyperliquid. CLOSED (had their judgement; a relative with another lookback is the same claim): slow taker accumulation, range leaders in a rising market, momentum net of funding, momentum minus funding rank, spot-share-weighted momentum, the Coinbase own premium, sliced short covering, the long-exit rebound, following or fading account cohorts.

HOW THE CAMPAIGN WORKS. The search is a TREE rooted in claims (THE TREE below). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. NEW CLAIM: the mechanism and 3 to 6 predictions - the effect itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. MEASURE AGAIN: a claim that came close can be measured another way; that raises its bar further, and after three measurements without coherence it is refuted. You work in sessions with the data (WORKING WITH THE DATA in your instructions): free queries cost nothing, counted ones raise the bar; RESEARCH NOTES at the top of the tree are facts earlier turns established. Add "venue": "hyperliquid" to a query to ask it of Hyperliquid's development years.

SIZE THE BOOK: a top_bottom book trades nothing while fewer than min_names coins pass the universe filters. Coins passing a $2M daily volume filter: on Binance about 120 in 2021, 150 in 2023, 300 in 2025; on Hyperliquid about 40 in 2024 and 60 in 2025-26, so a book of 10 long and 10 short fits both. A no-trade band ("keep": K) cuts turnover. The council has {n_max} strategy judgements in all; claims and their tests do not count against that."""


def main(base, out, *rest):
    kv = dict(x.split("=", 1) for x in rest); name = kv.get("name", "council-bn-1")
    c = json.load(open(base)); d = c["data"]
    c["name"] = c["campaign"] = name; c["out"] = "~/algopipe-runs/pilots/" + name
    c["budget"] = {"proposals": int(kv.get("proposals", 40)), "usd": float(kv.get("usd", 30))}
    for k in ("hl_dev", "hl1d_dev", "hl_c", "hl1d_c", "hl_v", "hl1d_v"):       # nothing Binance lacks
        d[k]["tables"] = [t for t in d[k]["tables"] if t not in ("hl_flow", "ext:hl_depth")]
    for bar, bn, hl in (("4h", "bn_dev", "hl"), ("1d", "bn1d_dev", "hl1d")):
        t = c["timeframes"][bar]
        t["dev"] = {"data": bn, "from": DEV_FROM[bar], "to": DEV_TO, "also": [{"name": f"hyperliquid {bar}, 2024 to March 2026", "data": hl + "_dev", "from": HL_FROM, "to": DEV_TO, "gate": "net > 0"}]}
        assert t["validation"]["windows"][0]["from"] == WIN[0] and t["validation"]["windows"][0]["to"] == WIN[1]
    tr = c["tree"]
    tr.update(path="~/algopipe-runs/tree/bn", trial_bar=True, rep_required=True, foci=True, derive=False, universe={"min_adv_usd": 2e6},
              closed_from=["~/algopipe-runs/tree/hl", "~/algopipe-runs/tree/hl-acct", "~/algopipe-runs/tree/joint"])
    tr.pop("main_needs", None); tr.pop("rep_inputs", None)
    tr["replicate"] = {b: {"data": k, "from": HL_FROM, "to": DEV_TO, "label": "Hyperliquid perpetuals, January 2024 to March 2026",
                           "inputs": "prices, volume, taker buy volume, funding, Binance's open interest and long/short ratios, the spot tables"} for b, k in (("4h", "hl_dev"), ("1d", "hl1d_dev"))}
    tr["observe"] = {"steps": 4, "queries": 4, "claims": 2, "steps_by": {"explorer": 3}, "other": "hyperliquid"}
    c["screen"]["universe"] = {"min_adv_usd": 2e6}
    c["scout"] = {"data": "Binance perps from 2021 and Hyperliquid perps from 2024, on 4h and daily bars: prices, volume, taker buy volume, funding, open interest, long/short ratios; per coin since 2020 "
                          "dollars traded on Binance spot, Upbit and Coinbase, the perp-spot basis, Korean and Coinbase premiums. Wanted: effects documented over several years or on several "
                          "exchanges, with holding periods of days to weeks. Not held: order books, individual accounts, liquidations, options, on-chain flows, news and social data."}
    c["brief"] = BRIEF
    json.dump(c, open(out, "w"), indent=2)
    print(name, "| brief", len(BRIEF), "chars |", {k: (v["dev"]["data"], v["dev"]["from"][:10]) for k, v in c["timeframes"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
