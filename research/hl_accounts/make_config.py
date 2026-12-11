"""The account campaign's run config: the base config with the cohorts written into the brief and the screen.
Usage: make_config.py BASE.json COHORTS.json [BUILD.log] OUT.json"""
import json, sys
from pilot import cohort_rules as CR

BRIEF = """Find strategies that earn money trading HYPERLIQUID perpetual futures, each built on an explicit economic CLAIM about WHO holds or trades a coin: which accounts are forced or biased into trading, who takes the other side, and why the price has not adjusted yet. This campaign has data no earlier one had. Hyperliquid is fully transparent, and from every fill since 25 May 2025 the position of EVERY ACCOUNT in every perp has been reconstructed hour by hour (about 750,000 accounts; the reconstruction accounts for the whole reported open interest from August 2025).

ACCOUNT COHORTS. Before this campaign the council defined {n} cohorts: groups of accounts picked by a rule over account statistics (24-hour mark-out = timing skill, realised profit, maker or taker share, size, liquidations suffered, unrealised profit, concentration, age, idleness). A rule is re-applied every day at 00:00 UTC to what was known before that day, so membership is causal and changes over time. For each cohort there are two inputs per coin, on 4h and daily bars:
- ext(name='hl_cnet', field='<cohort>'): the cohort's NET position in the coin as a share of the coin's open interest, (cohort longs - cohort shorts) / (all longs + all shorts). Between -0.5 and 0.5; 0 when no member holds the coin.
- ext(name='hl_cflow', field='<cohort>'): the CHANGE of that net position from the cohort's trades, per 4 hours, as a share of open interest. It is additive: sum(ext(name='hl_cflow', field='<cohort>'), 6) on 4h bars is the cohort's net buying over the last day; on daily bars each bar already holds the day's sum.
Two cohorts can be set against each other (one net minus another), a cohort's position can be compared with its own history (ts_rank), and where() can restrict a test to coins where a cohort holds a meaningful share (abs(net) above a threshold). A narrow cohort (5 to 30 accounts) holds nothing in most coins: rank only the coins where it is present, or use a timing test.
THE COHORTS (rule; about how many accounts; who they are and why the council defined them):
{cohorts}

OTHER ACCOUNT INPUTS (hourly; ext(name='hl_acct', field=...)): basis_long = (price - average entry of open longs) / price (below 0: longs underwater), basis_short = (average entry of open shorts - price) / price (above 0: shorts in profit), heads = log((long holders + 1) / (short holders + 1)) (the crowd by headcount), size_tilt = log(average long size / average short size), oi_seen = the coin's long open interest in coins (log(ext(name='hl_acct', field='oi_seen')) and its delta() give open-interest growth), and six fixed groups net_smart, net_dumb, net_whale, net_small, net_maker, net_new with hourly flows ext(name='hl_aflow', field='flow_<group>'). Daily: ext(name='hl_conc', field='top10_long' | 'top10_short' | 'holders') = share of long / short open interest held by the ten largest holders, log number of holders. The fixed groups were screened before and did not rank coins; the cohorts replace them.
MARKET INPUTS: 4h and daily bars (prices, volume) and hourly funding; from every fill: liquidations by side (liq), taker flow that opens and closes positions (open_flow, close_flow), taker imbalance (tbi); for the same coin on Binance (join 'bn'): prices, taker volume, funding, open interest and the long/short ratios of all accounts and of top traders. NOT AVAILABLE in this campaign: the exchange-state inputs oi_chg, oi_turn, prem, spread, spread_chg and the minute tables hl_minute, hl_oiflow, hl_prem, hl_book (their archive is incomplete in the validation months). A formula that uses them is rejected.

HOW THIS CAMPAIGN WORKS. The search is a TREE rooted in claims, kept across campaigns (THE TREE below). Each round a scheduler gives you ONE MOVE on one node; do that move and nothing else. (1) NEW CLAIM: state the mechanism and 3 to 6 predictions that follow from it - the effect itself, side predictions that must also be true if the story is right, and a placebo that must show nothing. The backtester measures every prediction on development at the level of the signal (no strategy yet), over its whole small grid, and judges the MEDIAN variant: the main prediction needs a median t of at least 2. A claim is COHERENT when its main prediction holds, its placebos show nothing and at least half of its side predictions hold. For a claim about a cohort the natural placebo is the SAME formula on a cohort the story says knows nothing (or on all accounts), and the natural side prediction is a dose-response (stronger where the cohort holds more, or for the narrower, more skilled version of the cohort). (2) MEASURE AGAIN: a claim that came close can be measured another way; every new measurement raises the bar. After three measurements without coherence it is refuted. (3) IMPLEMENT: only a coherent claim becomes a strategy: an idea with a small grid (see IDEAS AND GRIDS), tuned walk-forward (re-picked every 30 days on the trailing 120 days). It passes development when (a) at least 60% of the grid's combinations are profitable, (b) the TUNED result has net > 0 with t of at least 2 - and each further implementation of the same claim raises that t (2.0, 2.28, 2.43, 2.54 ...), (c) it is profitable in each quarter its tuned result covers and (d) no quarter earns more than 80% of the profit. Each implementation makes ONE typed change to the last one, named in your task. (4) ONE VALIDATION SHOT PER CLAIM: the first implementation that passes development is run once on Hyperliquid over the following five months (21 June to 24 November 2026), which you never see: it must be profitable there with t of at least 1, with costs doubled, with trades one bar late, and with no coin making more than 35% of the profit. You learn only passed or not passed, and the claim is closed either way.

DEVELOPMENT IS SHORT: 1 August 2025 to 20 June 2026, under eleven months, so only effects that are large and steady can be shown. Prefer claims whose effect should be visible in most months to ones that need a rare event. Timeframes: 4h and 1d only.

WHAT EARLIER WORK FOUND on Hyperliquid (longer history, without account data): (i) slow momentum is real but marginal (two-to-three-week trend; a tuned t of about 1.8); (ii) coins whose longs were flushed rebound over the next half day to two days, reliably but for only about 10% a year, which trading costs absorb; (iii) buying high-funding coins pays its gain away in funding; (iv) 137 mechanism claims about liquidations, funding, the oracle, margin rules and crowding were tested without account data and none led to a strategy that passed development. The open question of this campaign is whether knowing WHO holds a position turns any of these into something tradable: for example momentum only where skilled accounts are with it, or the long-flush rebound only where the flushed longs were the weak cohorts.

COSTS DECIDE: 4.5 bps taker fee plus 5.9 bps slippage on every trade (about 21 bps a round trip) and funding on every position. A cross-sectional book that replaces most of its names every day pays about 60% a year. Prefer holds of days.
SIZE THE BOOK TO HYPERLIQUID: a top_bottom book trades nothing while fewer than min_names coins pass the universe filters, and n_long + n_short should be about two fifths of the names. Names passing a 7-day average volume filter: at $1M a day about 75 in 2025 and 62 in 2026; at $5M about 34 and 25. Books of 10 or more a side on a $1M to $2M universe are sturdier than 6 a side on $5M. Every implementation is a formula idea with a grid (no learned models). An idea whose tuned daily returns correlate 0.7 or more with one already judged is the same idea and is not judged again. The council has {{n_max}} implementations in all; claims and their tests do not count against that."""


def main(base, cohorts_path, *rest):
    """rest: [BUILD.log] OUT.json, then optional key=value: old=<earlier cohorts file> name=<campaign> snapshot=<id> notes=<text file>."""
    kv = dict(x.split("=", 1) for x in rest if "=" in x and not x.endswith(".json") or x.startswith(("old=", "notes=")))
    rest = [x for x in rest if not ("=" in x and x.split("=", 1)[0] in ("old", "name", "snapshot", "notes"))]
    out = rest[-1]; log = rest[0] if len(rest) > 1 else None
    c = json.load(open(base)); cs = json.load(open(cohorts_path))["cohorts"]
    old = json.load(open(kv["old"]))["cohorts"] if kv.get("old") else []
    sizes = {}
    if log:
        for line in open(log):
            if line.startswith("{") and '"cohorts"' in line:
                sizes = json.loads(line).get("cohorts", {})
    text = CR.cohorts_text(cs, sizes)
    if old:
        text += ("\nCOHORTS FROM THE EARLIER ROUND (still available under the same two tables; rule only):\n"
                 + "\n".join("- " + CR.cohorts_text([{k: v for k, v in x.items() if k in ("name", "where", "top", "bottom")}])[2:].rstrip(". ") for x in old))
    if kv.get("notes"):
        text += "\n" + open(kv["notes"]).read().strip()
    c["brief"] = BRIEF.format(n=len(cs) + len(old), cohorts=text.replace("{", "(").replace("}", ")"))
    if kv.get("name"):
        c["name"] = c["campaign"] = kv["name"]; c["out"] = "~/algopipe-runs/pilots/" + kv["name"]
    if kv.get("snapshot"):
        for d in c["data"].values():
            d["snapshot"] = kv["snapshot"]
    ex = []
    for x in cs:
        n = x["name"]; net = f"ext(name='hl_cnet', field='{n}')"
        ex += [net, f"sum(ext(name='hl_cflow', field='{n}'), {{L}})"]
    ex += ["ext(name='hl_acct', field='basis_long')", "ext(name='hl_acct', field='basis_short')", "ext(name='hl_acct', field='heads')", "ext(name='hl_acct', field='size_tilt')",
           "delta(log(ext(name='hl_acct', field='oi_seen')), {L})", "ext(name='hl_conc', field='top10_long')", "ext(name='hl_conc', field='top10_short')"]
    c["screen"]["extra"] = ex
    json.dump(c, open(out, "w"), indent=2)
    print(len(cs), "cohorts", len(c["brief"]), "chars in the brief", len(ex), "screen formulas; sizes for", len(sizes))


if __name__ == "__main__":
    main(*sys.argv[1:])
