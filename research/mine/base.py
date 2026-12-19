"""The inputs the formula miner combines, per timeframe (protocol.json): every input the store has through the mining
month (17 Nov to 15 Dec 2026). Left out because their data stops earlier: the 1-minute tables and the book depth
(2 Dec), Binance positioning (3 Dec), Upbit and Coinbase (12-13 Dec); the 156 cohort series were screened one by one
before and would swamp the pairs. At 1h only Hyperliquid's own data (no Binance join at that bar)."""
E = lambda n, f: f"ext(name='{n}', field='{f}')"


def four_hour():
    B = []
    add = lambda name, expr, why: B.append({"name": name, "expr": expr, "why": why})
    for n, k in (("4h", 1), ("12h", 3), ("1d", 6), ("3d", 18), ("7d", 42), ("14d", 84)):
        add(f"mom_{n}", f"mom(bars={k})", f"return over {n}, volatility-scaled")
        add(f"res_{n}", f"res(bars={k})", f"return over {n} after the market factor, volatility-scaled")
    for nm, why in (("volr", "2-day over 14-day volatility"), ("vsurge", "1-day over 7-day dollar volume"), ("pvcorr", "price-volume correlation"),
                    ("range", "high-low range over volatility"), ("beta", "beta to BTC"), ("logadv_rel", "log dollar volume against the median"), ("logsig", "log volatility")):
        add(nm, nm, why)
    add("cloc_1d", "cloc(bars=6)", "close within the 1-day range"); add("cloc_7d", "cloc(bars=42)", "close within the 7-day range")
    add("max_4h_7d", "ts_max(mom(bars=1), 42)", "largest 4h rise of the week"); add("min_4h_7d", "ts_min(mom(bars=1), 42)", "largest 4h fall of the week")
    add("listing_age", "listing_age_days", "days since listing")
    for n, k in (("4h", 1), ("1d", 6), ("3d", 18), ("7d", 42)):
        add(f"tbi_{n}", f"tbi(bars={k})", f"Binance taker buy-minus-sell share, {n}")
    for nm, why in (("tbi_chg", "1-day minus 7-day taker imbalance"), ("cnt_z", "trade count against its week"), ("size_z", "trade size against its week")):
        add(nm, nm, why)
    add("fund_1d", "funding_ann(bars=6)", "funding, 1 day"); add("fund_7d", "funding_ann(bars=42)", "funding, 7 days")
    add("fund_rel_7d", "funding_ann(bars=42) - xs_median(funding_ann(bars=42))", "funding against the market median")
    add("fund_chg", "funding_ann(bars=6) - funding_ann(bars=42)", "funding rising or falling")
    add("fund_gap_1d", "fund_gap(bars=6)", "funding here minus Binance, 1 day"); add("fund_gap_7d", "fund_gap(bars=42)", "funding here minus Binance, 7 days")
    add("px_gap", "px_gap", "price here against Binance")
    for n, k in (("1d", 6), ("3d", 18), ("7d", 42)):
        add(f"oi_chg_{n}", f"oi_chg(bars={k})", f"change in open interest, {n}")
    add("oi_turn", "oi_turn", "open interest per day of volume")
    add("spread_1d", "spread(bars=6)", "impact spread"); add("spread_chg", "spread_chg(bars=6, long=42)", "impact spread against its week")
    add("prem_1d", "prem(bars=6)", "premium over the oracle, 1 day"); add("prem_7d", "prem(bars=42)", "premium over the oracle, 7 days")
    S = lambda f: E("spotflow", f)
    share = lambda n: f"sum({S('sp_qv')}, {n}) / (sum({S('sp_qv')}, {n}) + sum({S('pf_qv')}, {n}))"
    imb = lambda tb, qv, n: f"(2 * sum({S(tb)}, {n}) - sum({S(qv)}, {n})) / sum({S(qv)}, {n})"
    add("sp_share_3d", share(18), "spot share of Binance trading, 3 days"); add("sp_share_14d", share(84), "spot share of Binance trading, 14 days")
    for n, k in (("1d", 6), ("3d", 18), ("14d", 84)):
        add(f"sp_imb_{n}", imb("sp_tb", "sp_qv", k), f"Binance spot taker imbalance, {n}")
    for n, k in (("1d", 6), ("3d", 18)):
        add(f"pf_imb_{n}", imb("pf_tb", "pf_qv", k), f"Binance perp taker imbalance, {n}")
    add("basis", E("spot", "basis"), "Binance perp premium over spot"); add("basis_7d", f"mean({E('spot', 'basis')}, 42)", "basis, 7-day mean")
    add("basis_chg", f"{E('spot', 'basis')} - mean({E('spot', 'basis')}, 42)", "basis against its week")
    _accounts(add, day=6, three=18)
    return B


def one_hour():
    B = []
    add = lambda name, expr, why: B.append({"name": name, "expr": expr, "why": why})
    for n, k in (("1h", 1), ("4h", 4), ("12h", 12), ("1d", 24), ("3d", 72), ("7d", 168)):
        add(f"mom_{n}", f"mom(bars={k})", f"return over {n}, volatility-scaled")
        add(f"res_{n}", f"res(bars={k})", f"return over {n} after the market factor, volatility-scaled")
    for nm, why in (("vsurge", "dollar volume surge"), ("range", "high-low range over volatility"), ("beta", "beta to BTC"),
                    ("logadv_rel", "log dollar volume against the median"), ("logsig", "log volatility")):
        add(nm, nm, why)
    add("cloc_1d", "cloc(bars=24)", "close within the 1-day range"); add("cloc_7d", "cloc(bars=168)", "close within the 7-day range")
    add("fund_1d", "funding_ann(bars=24)", "funding, 1 day"); add("fund_7d", "funding_ann(bars=168)", "funding, 7 days")
    add("fund_rel_7d", "funding_ann(bars=168) - xs_median(funding_ann(bars=168))", "funding against the market median")
    add("fund_chg", "funding_ann(bars=24) - funding_ann(bars=168)", "funding rising or falling")
    for n, k in (("4h", 4), ("1d", 24), ("3d", 72)):
        add(f"oi_chg_{n}", f"oi_chg(bars={k})", f"change in open interest, {n}")
    add("oi_turn", "oi_turn", "open interest per day of volume")
    add("spread_1d", "spread(bars=24)", "impact spread"); add("spread_chg", "spread_chg(bars=24, long=168)", "impact spread against its week")
    add("prem_4h", "prem(bars=4)", "premium over the oracle, 4 hours"); add("prem_1d", "prem(bars=24)", "premium over the oracle, 1 day")
    _accounts(add, day=24, three=72)
    return B


def _accounts(add, day, three):
    A = lambda f: E("hl_acct", f)
    for f, why in (("net_smart", "skilled accounts' net position / OI"), ("net_dumb", "unskilled accounts' net / OI"), ("net_whale", "largest accounts' net / OI"),
                   ("net_small", "small accounts' net / OI"), ("net_maker", "makers' net / OI"), ("net_new", "new accounts' net / OI"),
                   ("basis_long", "open longs' entry against the price"), ("basis_short", "open shorts' entry against the price"),
                   ("heads", "crowd by headcount"), ("size_tilt", "size tilt of positions")):
        add(f, A(f), why)
    for g in ("smart", "dumb", "whale", "small", "maker", "new"):
        add(f"flow_{g}_1d", f"sum({E('hl_aflow', 'flow_' + g)}, {day})", f"1-day change in {g} accounts' net position / OI")
    C = lambda f: E("hl_conc", f)
    add("top10_long", C("top10_long"), "share of long OI held by the ten largest"); add("top10_short", C("top10_short"), "share of short OI held by the ten largest")
    add("top10_tilt", f"{C('top10_long')} - {C('top10_short')}", "long minus short concentration")
    add("holders_chg_7d", f"{C('holders')} - delay({C('holders')}, {7 * day})", "change in log holders, 7 days")
    for n, k in (("1d", day), ("3d", three)):
        add(f"liq_net_{n}", f"liq(bars={k}, side='net')", f"longs minus shorts liquidated / volume, {n}")
        add(f"open_flow_{n}", f"open_flow(bars={k})", f"aggressive new longs minus new shorts / volume, {n}")
        add(f"close_flow_{n}", f"close_flow(bars={k})", f"aggressive short covering minus long closing / volume, {n}")
    add("liq_long_1d", f"liq(bars={day}, side='long')", "longs liquidated / volume, 1 day"); add("liq_short_1d", f"liq(bars={day}, side='short')", "shorts liquidated / volume, 1 day")


def five_minute():
    """Binance perpetuals on 5-minute bars (protocol2.json): their own bars, taker flow, trade counts and sizes, funding,
    and Binance's hourly positioning snapshots (open interest, long/short ratios)."""
    B = []
    add = lambda name, expr, why: B.append({"name": name, "expr": expr, "why": why})
    for n, k in (("5m", 1), ("15m", 3), ("1h", 12), ("4h", 48), ("12h", 144), ("1d", 288), ("3d", 864)):
        add(f"mom_{n}", f"mom(bars={k})", f"return over {n}, volatility-scaled")
        add(f"res_{n}", f"res(bars={k})", f"return over {n} after the market factor, volatility-scaled")
    for nm, why in (("volr", "2-day over 14-day volatility"), ("vsurge", "1-day over 7-day dollar volume"), ("pvcorr", "price-volume correlation"),
                    ("range", "high-low range over volatility"), ("beta", "beta to BTC"), ("logadv_rel", "log dollar volume against the median"), ("logsig", "log volatility")):
        add(nm, nm, why)
    add("vsurge_1h", "log(mean(dollar_volume, 12) / mean(dollar_volume, 288))", "last hour's dollar volume against the day's")
    add("cloc_1h", "cloc(bars=12)", "close within the 1-hour range"); add("cloc_1d", "cloc(bars=288)", "close within the 1-day range")
    add("max_5m_1d", "ts_max(mom(bars=1), 288)", "largest 5m rise of the day"); add("min_5m_1d", "ts_min(mom(bars=1), 288)", "largest 5m fall of the day")
    for n, k in (("5m", 1), ("15m", 3), ("1h", 12), ("4h", 48), ("1d", 288)):
        add(f"tbi_{n}", f"tbi(bars={k})", f"taker buy-minus-sell share, {n}")
    for nm, why in (("tbi_chg", "1-day minus 7-day taker imbalance"), ("cnt_z", "trade count against its week"), ("size_z", "trade size against its week")):
        add(nm, nm, why)
    add("fund_1d", "funding_ann(bars=288)", "funding, 1 day"); add("fund_7d", "funding_ann(bars=2016)", "funding, 7 days")
    add("fund_rel_7d", "funding_ann(bars=2016) - xs_median(funding_ann(bars=2016))", "funding against the market median")
    add("fund_chg", "funding_ann(bars=288) - funding_ann(bars=2016)", "funding rising or falling")
    for n, k in (("1h", 12), ("4h", 48), ("1d", 288)):
        add(f"oi_chg_{n}", f"oi_chg(bars={k})", f"change in open interest, {n} (hourly snapshots)")
    add("oi_turn", "oi_turn", "open interest per day of volume")
    add("ls_acc", "ls_ratio(kind='accounts')", "long/short ratio of all accounts (log)"); add("ls_top", "ls_ratio(kind='top_positions')", "top traders' long/short by position size (log)")
    add("ls_top_chg_1d", "ls_chg(bars=288, kind='top_positions')", "top traders' long/short change, 1 day")
    add("taker_ls_4h", "taker_ls(bars=48)", "taker buy/sell volume ratio from the hourly snapshots, 4 hours (log)")
    add("listing_age", "listing_age_days", "days since listing")
    return B


TF = {"4h": four_hour, "1h": one_hour, "5m": five_minute}
