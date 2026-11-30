"""Print the development read-out and the confirmation as compact tables.

  python3 report_improve.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["E0_baseline", "E1_squeeze", "E2a_funding", "E2b_positioning", "E2c_net_target", "E3_blend",
         "E4a_bigger", "E4b_ranking", "E5_top200"]


def dev():
    d = json.load(open(f"{HERE}/out/results_improve_dev.json"))
    dec = d.get("decisions", {})
    print(f"development (Binance 2021-06 to 2024-08) | E0 re-run equals the earlier fit: max diff {d['determinism_E0_vs_earlier_run_max_abs_diff']}")
    print(f"{'experiment':18s} {'IC':>7s} {'dIC':>8s} {'dIC t':>6s} | {'top5 net':>8s} {'d t':>5s} {'maxDD':>6s} {'segs':>4s} | {'neut net':>8s} {'d t':>5s} | adopt")
    for n in ORDER:
        if n not in d:
            print(f"{n:18s} (not run)"); continue
        o = d[n]
        print(f"{n:18s} {o['ic']:7.4f} {o['dIC']:+8.4f} {o['dIC_t']:6.2f} | {o['top5_net']:8.1f} {o.get('top5_d_t', 0):5.2f} {o['top5_maxdd']:6.1f} "
              f"{o.get('top5_segments_better', '-'):>4} | {o['neutral_net']:8.1f} {o.get('neutral_d_t', 0):5.2f} | {dec.get(n, 'ref')}")
    for n in ORDER:
        if n in d:
            print(f"  {n:18s} top5 segments {d[n]['top5_segments']}  neutral segments {d[n]['neutral_segments']}")
    if "E1_squeeze" in d:
        print(f"  squeeze classifier AUC {d['E1_squeeze'].get('squeeze_auc')} base rate {d['E1_squeeze'].get('squeeze_base_rate')}")
    return d


def conf():
    p = f"{HERE}/out/" + (RESULTS if "RESULTS" in globals() else "results_confirm.json")
    if not os.path.exists(p):
        print("confirmation: not run yet"); return None
    c = json.load(open(p))
    print("\nconfirmation spec:", c["spec"])
    if "note" in c:
        print(c["note"]); return c
    for w in ("binance_2024_2026", "hyperliquid_2025_2026"):
        if w not in c:
            continue
        print(f"\n{w}")
        for lab in ("current", "combined"):
            o = c[w][lab]
            print(f"  {lab:9s} IC {o['ic']:.4f} (t {o['ic_t']:.1f}; halves {o['ic_h1']:.4f} / {o['ic_h2']:.4f})"
                  + (f" dIC {o['dIC']:+.4f} (t {o['dIC_t']:.2f})" if lab == "combined" else ""))
            for bn in ("top5", "neutral"):
                extra = f" | vs current {o[f'{bn}_d_net']:+.1f}/yr (t {o[f'{bn}_d_t']:.2f})" if lab == "combined" else ""
                print(f"    {bn:7s} net {o[f'{bn}_net']:6.1f}%/yr  Sharpe {o[f'{bn}_sharpe']:.2f}  maxDD {o[f'{bn}_maxdd']:.1f}  funding {o[f'{bn}_fund']:+.1f}{extra}")
                print(f"            by half {o[f'{bn}_by_half']}")
    return c


if __name__ == "__main__":
    dev(); conf()
