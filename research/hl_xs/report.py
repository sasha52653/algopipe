"""Collate out/results_native_*.json into compact tables."""
import json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = {1: "4h", 6: "24h", 18: "72h"}
PORT = ["A_top5_dollar", "B_top5_hedged", "C_quintile_volw_hedged"]

res = {}
for p in sorted(glob.glob(f"{HERE}/out/results_native_*.json")):
    d = json.load(open(p))
    for k, v in d.items():
        if k.startswith("H"):
            res[int(k[1:])] = v
            meta = d["meta"]

print("eval window per horizon:")
for H in sorted(res):
    print(f"  {LAB[H]:>4}: {res[H].get('eval_start','?')[:10]} -> {res[H].get('eval_end','?')[:10]}")

print("\nSIGNAL QUALITY (rank IC vs forward residual return, non-overlapping bars)")
print(f"{'horizon':>7} {'target':>12} {'IC_res':>7} {'t':>6} {'IC_raw':>7} {'t':>6} {'Q1..Q5 bps':>34} {'Q5-Q1':>7} {'t':>5}")
for H in sorted(res):
    for tn, r in res[H].items():
        if not isinstance(r, dict):
            continue
        ic, q = r["ic"], r["quintiles"]
        print(f"{LAB[H]:>7} {tn:>12} {ic['ic_res']:>7.3f} {ic['ic_res_t']:>6.1f} {ic['ic_raw']:>7.3f} {ic['ic_raw_t']:>6.1f} "
              f"{str(q['q_bps']):>34} {q['spread_bps']:>7.1f} {q['spread_t']:>5.1f}")

print("\nPORTFOLIOS (return on $1 gross; cost 7.5 bps/side alts, 5 bps/side hedge; funding NOT included)")
hdr = f"{'horizon':>7} {'target':>12} {'book':>24} {'grossSR':>7} {'netSR':>6} {'SE':>5} {'gross%':>7} {'net%':>7} {'vol%':>6} {'turn/d':>6} {'BE bps':>6} {'beta':>6} {'|netB|':>6} {'mkt%':>5} {'mkt+alt%':>8} {'maxDD%':>6}"
print(hdr)
for H in sorted(res):
    for tn, r in res[H].items():
        if not isinstance(r, dict):
            continue
        for pn in PORT:
            s = r[pn]
            print(f"{LAB[H]:>7} {tn:>12} {pn:>24} {s['sharpe_gross']:>7.2f} {s['sharpe_net']:>6.2f} {s['sharpe_se']:>5.2f} "
                  f"{s['gross_ann_pct']:>7.1f} {s['net_ann_pct']:>7.1f} {s['vol_ann_pct']:>6.1f} {s['turnover_per_day']:>6.2f} "
                  f"{s['breakeven_bps']:>6.1f} {s['beta_realized']:>6.2f} {s['net_beta_abs']:>6.2f} {s['mkt_var_share_pct']:>5.1f} "
                  f"{s['mkt_alt_var_share_pct']:>8.1f} {s['maxdd_net_pct']:>6.1f}")
