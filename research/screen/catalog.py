"""The first round's inputs: every input the research store already has on Hyperliquid's 4-hour panel, as formulas of
the expression language (the council's proposals in later rounds use the same language). Writes catalog_base.json.
Usage: catalog.py [OUT.json]   (checks that every formula parses)"""
import json, os, sys

E = lambda n, f: f"ext(name='{n}', field='{f}')"
CAT = []


def add(group, name, expr, why=""):
    CAT.append({"group": group, "name": name, "expr": expr, "why": why})


# prices and volume (the model's own inputs, and a few longer ones)
for n, k in (("4h", 1), ("12h", 3), ("1d", 6), ("3d", 18), ("7d", 42), ("14d", 84), ("30d", 180)):
    add("price", f"mom_{n}", f"mom(bars={k})", "return over the period, scaled by volatility")
    add("price", f"res_{n}", f"res(bars={k})", "return over the period after the market factor, scaled by volatility")
for nm, why in (("volr", "2-day over 14-day volatility"), ("vsurge", "1-day over 7-day dollar volume"), ("pvcorr", "price-volume correlation, 7 days"),
                ("range", "mean high-low range over volatility"), ("beta", "beta to BTC"), ("logadv_rel", "log ADV against the universe median"),
                ("logsig", "log volatility")):
    add("price", nm, nm, why)
for n, k in (("1d", 6), ("7d", 42), ("30d", 180)):
    add("price", f"cloc_{n}", f"cloc(bars={k})", "where the close sits in the period's high-low range")
add("price", "max_4h_7d", "ts_max(mom(bars=1), 42)", "largest 4-hour move of the week (lottery)")
add("price", "min_4h_7d", "ts_min(mom(bars=1), 42)", "largest 4-hour fall of the week")
add("price", "listing_age", "listing_age_days", "days since listing")

# taker flow (Binance trades of the same coin)
for n, k in (("4h", 1), ("1d", 6), ("3d", 18), ("7d", 42)):
    add("flow", f"tbi_{n}", f"tbi(bars={k})", "taker buy minus sell share")
for nm, why in (("tbi_chg", "1-day minus 7-day taker imbalance"), ("cnt_z", "trade count against its week"), ("size_z", "trade size against its week")):
    add("flow", nm, nm, why)

# funding
add("funding", "fund_1d", "funding_ann(bars=6)", "annualized funding, 1 day")
add("funding", "fund_7d", "funding_ann(bars=42)", "annualized funding, 7 days")
add("funding", "fund_rel_7d", "funding_ann(bars=42) - xs_median(funding_ann(bars=42))", "funding against the market's median")
add("funding", "fund_chg", "funding_ann(bars=6) - funding_ann(bars=42)", "funding rising or falling")
add("funding", "fund_gap_1d", "fund_gap(bars=6)", "funding here minus on Binance, 1 day")
add("funding", "fund_gap_7d", "fund_gap(bars=42)", "funding here minus on Binance, 7 days")
add("funding", "px_gap", "px_gap", "price here against Binance")

# Hyperliquid asset context
for n, k in (("1d", 6), ("3d", 18), ("7d", 42)):
    add("oi", f"oi_chg_{n}", f"oi_chg(bars={k})", "change in open interest (coins)")
add("oi", "oi_turn", "oi_turn", "open interest per day of volume")
add("oi", "oi_with_trend_3d", "oi_chg(bars=18) * sign(mom(bars=18))", "open interest building with the 3-day move (> 0) or against it")
add("liquidity", "spread_1d", "spread(bars=6)", "impact spread")
add("liquidity", "spread_chg", "spread_chg(bars=6, long=42)", "impact spread against its week")
add("premium", "prem_1d", "prem(bars=6)", "perp premium over the oracle, 1 day")
add("premium", "prem_7d", "prem(bars=42)", "perp premium over the oracle, 7 days")

# Binance positioning
add("positioning", "ls_accounts", "ls_ratio(kind='accounts')", "Binance long/short ratio, all accounts")
add("positioning", "ls_top_positions", "ls_ratio(kind='top_positions')", "Binance long/short ratio, top traders by size")
add("positioning", "ls_chg_1d", "ls_chg(bars=6)", "long/short ratio change, 1 day")
add("positioning", "ls_chg_7d", "ls_chg(bars=42)", "long/short ratio change, 7 days")
add("positioning", "ls_top_chg_1d", "ls_chg(bars=6, kind='top_positions')", "top traders' ratio change, 1 day")
add("positioning", "taker_ls_1d", "taker_ls(bars=6)", "Binance taker buy/sell ratio, 1 day")
add("positioning", "taker_ls_7d", "taker_ls(bars=42)", "Binance taker buy/sell ratio, 7 days")

# spot markets
S = lambda f: E("spotflow", f)
share = lambda n: f"sum({S('sp_qv')}, {n}) / (sum({S('sp_qv')}, {n}) + sum({S('pf_qv')}, {n}))"
imb = lambda tb, qv, n: f"(2 * sum({S(tb)}, {n}) - sum({S(qv)}, {n})) / sum({S(qv)}, {n})"
add("spot", "sp_share_3d", share(18), "share of Binance trading done in spot, 3 days")
add("spot", "sp_share_14d", share(84), "share of Binance trading done in spot, 14 days")
add("spot", "sp_share_chg", f"{share(18)} - {share(84)}", "spot share rising or falling")
add("spot", "sp_imb_1d", imb("sp_tb", "sp_qv", 6), "spot taker imbalance, 1 day")
add("spot", "sp_imb_3d", imb("sp_tb", "sp_qv", 18), "spot taker imbalance, 3 days")
add("spot", "sp_imb_14d", imb("sp_tb", "sp_qv", 84), "spot taker imbalance, 14 days")
add("spot", "pf_imb_1d", imb("pf_tb", "pf_qv", 6), "Binance perp taker imbalance, 1 day")
add("spot", "pf_imb_3d", imb("pf_tb", "pf_qv", 18), "Binance perp taker imbalance, 3 days")
add("spot", "basis", E("spot", "basis"), "Binance perp premium over spot")
add("spot", "basis_7d", f"mean({E('spot', 'basis')}, 42)", "basis, 7-day mean")
add("spot", "basis_chg", f"{E('spot', 'basis')} - mean({E('spot', 'basis')}, 42)", "basis against its week")
add("spot", "kr_prem", E("spot", "kr_prem"), "Upbit premium")
add("spot", "kr_prem_chg", f"{E('spot', 'kr_prem')} - mean({E('spot', 'kr_prem')}, 42)", "Upbit premium against its week")
add("spot", "kr_share_3d", f"sum({S('kr_qv')}, 18) / (sum({S('kr_qv')}, 18) + sum({S('sp_qv')}, 18))", "Upbit's share of spot trading")
add("spot", "cb_prem", E("cb", "cb_prem"), "Coinbase premium")
add("spot", "cb_prem_chg", f"{E('cb', 'cb_prem')} - mean({E('cb', 'cb_prem')}, 42)", "Coinbase premium against its week")
add("spot", "cb_share_7d", f"sum({E('cbflow', 'cb_qv')}, 42) / sum(dollar_volume, 42)", "Coinbase volume against Hyperliquid volume")

# Hyperliquid order book near the touch (four samples a day)
D = lambda f: E("hl_depth", f)
add("depth", "spr_bps", D("spr"), "quoted spread")
add("depth", "log_den", f"log({D('den')})", "dollars per bp of price")
add("depth", "dep_imb", f"({D('dep_b')} - {D('dep_a')}) / ({D('dep_b')} + {D('dep_a')})", "bid minus ask depth, best 20 levels")
add("depth", "dep_imb_7d", f"mean(({D('dep_b')} - {D('dep_a')}) / ({D('dep_b')} + {D('dep_a')}), 42)", "depth imbalance, 7-day mean")
add("depth", "top_imb", f"({D('top_b')} - {D('top_a')}) / ({D('top_b')} + {D('top_a')})", "imbalance at the best bid and ask")
add("depth", "book_tilt", D("imb"), "the book's tilt")
add("depth", "depth_to_vol", f"log(({D('dep_b')} + {D('dep_a')}) / mean(dollar_volume, 6))", "resting depth per bar of volume")
add("depth", "spr_chg", f"log({D('spr')}) - log(mean({D('spr')}, 42))", "spread against its week")

# intra-hour statistics from 1-minute snapshots
M = lambda f: E("hl_minute", f)
add("intrabar", "rv_1d", f"log(sum({M('rv2')}, 6))", "realized variance, 1 day")
add("intrabar", "rv_ratio", f"log(sum({M('rv2')}, 6) / sum({M('rv2')}, 42))", "realized variance against its week")
add("intrabar", "down_share_1d", f"sum({M('rv2_down')}, 6) / sum({M('rv2')}, 6)", "downside share of variance, 1 day")
add("intrabar", "down_share_7d", f"sum({M('rv2_down')}, 42) / sum({M('rv2')}, 42)", "downside share of variance, 7 days")
add("intrabar", "oi_up_share_1d", f"sum({M('oi_up')}, 6) / (sum({M('oi_up')}, 6) + sum({M('oi_down')}, 6))", "share of open-interest moves that were rises")
add("intrabar", "oi_churn_1d", f"log((sum({M('oi_up')}, 6) + sum({M('oi_down')}, 6)) / (6 * mean({M('oi_up')} + {M('oi_down')}, 42)))", "open-interest churn against its week")

# open-interest flow by the price's direction
O = lambda f: E("hl_oiflow", f)
tot = lambda n: f"((sum({O('oi_lu')}, {n}) + sum({O('oi_su')}, {n})) + (sum({O('oi_sc')}, {n}) + sum({O('oi_ll')}, {n})))"
add("oiflow", "open_long_net_1d", f"(sum({O('oi_lu')}, 6) - sum({O('oi_su')}, 6)) / {tot(6)}", "longs opening minus shorts opening, 1 day")
add("oiflow", "open_long_net_3d", f"(sum({O('oi_lu')}, 18) - sum({O('oi_su')}, 18)) / {tot(18)}", "longs opening minus shorts opening, 3 days")
add("oiflow", "close_net_1d", f"(sum({O('oi_sc')}, 6) - sum({O('oi_ll')}, 6)) / {tot(6)}", "shorts closing minus longs closing, 1 day")
add("oiflow", "open_share_1d", f"(sum({O('oi_lu')}, 6) + sum({O('oi_su')}, 6)) / {tot(6)}", "opening share of open-interest flow")

# premium over the oracle within the hour
P = lambda f: E("hl_prem", f)
add("premium", "prem_mean_1d", f"sum({P('prem_sum')}, 6) / sum({P('n')}, 6)", "mean premium, 1 day (minute snapshots)")
add("premium", "prem_mean_7d", f"sum({P('prem_sum')}, 42) / sum({P('n')}, 42)", "mean premium, 7 days")
add("premium", "prem_sq_1d", f"sum({P('prem2_sum')}, 6) / sum({P('n')}, 6)", "mean squared premium, 1 day")

# order-book impact samples within the hour
B = lambda f: E("hl_book", f)
add("book", "book_imb_1d", f"sum({B('imb_sum')}, 6) / sum(abs({B('imb_sum')}), 6)", "book tilt, 1 day")
add("book", "book_skew_7d", f"sum({B('r3')}, 42) / (sum({M('rv2')}, 42) * sqrt(sum({M('rv2')}, 42)))", "skew of price steps, 7 days")

# positioning reconstructed account by account (May 2025 on)
A = lambda f: E("hl_acct", f)
for f, why in (("net_smart", "skilled accounts' net position / OI"), ("net_dumb", "unskilled accounts' net position / OI"), ("net_whale", "largest accounts' net / OI"),
               ("net_small", "small accounts' net / OI"), ("net_maker", "makers' net / OI"), ("net_new", "new accounts' net / OI"),
               ("basis_long", "open longs' average entry against the price"), ("basis_short", "open shorts' average entry against the price"),
               ("heads", "crowd by headcount"), ("size_tilt", "size tilt of positions")):
    add("accounts", f, A(f), why)
AF = lambda f: E("hl_aflow", f)
for g in ("smart", "dumb", "whale", "small", "maker", "new"):
    for n, k in (("1d", 6), ("3d", 18)):
        add("accounts", f"flow_{g}_{n}", f"sum({AF('flow_' + g)}, {k})", f"change in {g} accounts' net position / OI, {n}")
COH = ["fast_timing_takers", "mk_top5_taker", "liq_chronic", "good_timing_bad_pnl", "mk_top20_taker", "forced_underwater", "patient_specialists",
       "mk_top100_taker", "bleeding_whales", "runover_passives", "mk_maker_top20", "fresh_chase", "selective_passives", "mk_small_skill", "toxic_takers",
       "late_aggressive_flow", "mk_big_skill_pos", "sharp_takers", "fragile_long_books", "mk_fresh_hot"]
for c in COH:
    add("cohorts", f"cnet_{c}", E("hl_cnet", c), "cohort's net position / OI")
    add("cohorts", f"cflow_{c}_1d", f"sum({E('hl_cflow', c)}, 6)", "cohort's change in net position / OI, 1 day")
C = lambda f: E("hl_conc", f)
add("concentration", "top10_long", C("top10_long"), "share of long OI held by the ten largest")
add("concentration", "top10_short", C("top10_short"), "share of short OI held by the ten largest")
add("concentration", "top10_tilt", f"{C('top10_long')} - {C('top10_short')}", "concentration of longs minus shorts")
add("concentration", "holders_chg_7d", f"log({C('holders')}) - log(delay({C('holders')}, 42))", "change in the number of holders, 7 days")

# liquidations and aggressive opening/closing (fills, May 2025 on)
for n, k in (("1d", 6), ("3d", 18)):
    add("liquidations", f"liq_net_{n}", f"liq(bars={k}, side='net')", "longs minus shorts liquidated / volume")
    add("liquidations", f"open_flow_{n}", f"open_flow(bars={k})", "aggressive new longs minus new shorts / volume")
    add("liquidations", f"close_flow_{n}", f"close_flow(bars={k})", "aggressive short covering minus long closing / volume")
add("liquidations", "liq_long_1d", "liq(bars=6, side='long')", "longs liquidated / volume")
add("liquidations", "liq_short_1d", "liq(bars=6, side='short')", "shorts liquidated / volume")

# token unlocks (DefiLlama's current schedules)
add("supply", "unlock_14d", "unlock_size(days=14)", "share of supply unlocking in 14 days")
add("supply", "unlock_30d", "unlock_size(days=30)", "share of supply unlocking in 30 days")
add("supply", "unlock_days", "unlock_days(min_size=0.01)", "days to the next unlock of 1% or more")
add("supply", "unlock_since", "unlock_since(min_size=0.01)", "days since the last unlock of 1% or more")


def check(cat):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    from bt.strategy import expr as EX
    bad = []
    for c in cat:
        try:
            EX.parse(c["expr"], 6)
        except Exception as e:                                                # noqa: BLE001
            bad.append((c["name"], str(e)[:160]))
    names = [c["name"] for c in cat]
    assert len(names) == len(set(names)), "duplicate names"
    return bad


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog_base.json")
    bad = check(CAT)
    for b in bad:
        print("BAD", *b)
    json.dump(CAT, open(out, "w"), indent=0)
    print(len(CAT), "inputs,", len(bad), "unparsed ->", out)
