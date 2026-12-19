"""Diagnostic (not part of the protocol): why a formula with a strong history IC can have a negative book gross.
For selected formulas, on the history window, at non-overlapping steps of the formula's horizon:
  ic_label   the rank IC against the mining label (should match validate.json)
  ic_raw     the rank IC against the raw forward return from the same close
  top/bottom spreads of raw forward returns, before costs, as a book with gross 1 (half the spread), %/yr:
  N in {5, 10, 20} on the signal demeaned within volatility buckets (as the books trade it), and N=5 without demeaning;
  the same N=5 book's spread with each leg's worst and best 2% of periods cut, to see whether tails drive it.
Usage: diag.py CFG OUT F1 F5 ..."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
import mine as MN
import screen as S


def book_spread(sig, R, ok, n):
    out = []
    for t in range(sig.shape[0]):
        m = ok[t] & np.isfinite(sig[t]) & np.isfinite(R[t])
        if m.sum() < max(15, 2 * n):
            out.append(np.nan); continue
        idx = np.flatnonzero(m); o = np.argsort(sig[t, idx]); lo, hi = idx[o[:n]], idx[o[-n:]]
        out.append(0.5 * (R[t, hi].mean() - R[t, lo].mean()))
    return np.asarray(out)


def main(cfg_path, out, ids):
    from bt.strategy.expr import demean_groups
    sel = {c["id"]: c for c in json.load(open(os.path.join(out, "selected.json")))["selected"]}; res = {}
    ref = json.load(open("specs/strategies/ref_modelC_top5_council.json"))
    uni_spec = {k: v for k, v in ref["universe"].items() if k not in ("venue", "kind")}
    for tf in ("4h", "1h"):
        C = [sel[i] for i in ids if sel[i]["tf"] == tf]
        if not C:
            continue
        spec = MN.data_spec(tf); spec = dict(spec, tables=["bars", "funding"]); spec.pop("extra", None); spec.pop("flow_from", None)
        sess = MN.session(cfg_path, spec, "b"); cx = sess.context("b", {"universe": uni_spec}); pn = cx.panel
        times, uni, X, Y, info = MN.load(tf, out); insts = np.load(os.path.join(out, tf, "insts.npy"))
        ti = pd.Index(times).get_indexer(np.asarray(pn.times, np.int64)); ii = pd.Index(insts).get_indexer([str(i) for i in pn.instruments])
        r_ok, c_ok = np.flatnonzero(ti >= 0), np.flatnonzero(ii >= 0)
        close = np.asarray(pn["close"], float); vb = np.asarray(cx.get("vol_bucket", n=5), float); bu = np.asarray(cx.universe, bool)
        bt = np.asarray(pn.times, np.int64); hist = (bt >= MN.W["history"][0]) & (bt < MN.W["history"][1])
        bars_per_year = 365 * 24 / {"4h": 4, "1h": 1}[tf]
        for c in C:
            h = c["h"]; R = np.full_like(close, np.nan); R[:-h] = close[h:] / close[:-h] - 1
            ra = MN.rank_pct(np.asarray(X[c["a"]], float), uni); rb = MN.rank_pct(np.asarray(X[c["b"]], float), uni) if c.get("b") else ra
            f = MN.combine(ra, rb, c["op"]) * c["sign"]; sig = np.full(pn.shape, np.nan); sig[np.ix_(r_ok, c_ok)] = f[np.ix_(ti[r_ok], ii[c_ok])]
            y = np.full(pn.shape, np.nan); y[np.ix_(r_ok, c_ok)] = np.asarray(Y[h], float)[np.ix_(ti[r_ok], ii[c_ok])]
            dm = demean_groups(np.where(bu, sig, np.nan), vb)
            rows = np.flatnonzero(hist)[::h]; ok = bu[rows]
            ic_lab = S.ic_series(sig[rows], y[rows], ok); ic_raw = S.ic_series(sig[rows], R[rows], ok)
            per = bars_per_year / h; r = {"id": c["id"], "tf": tf, "h": h, "text": ("-" if c["sign"] < 0 else "") + "(" + c["text"] + ")",
                                         "periods": int(len(rows)), "ic_label": round(float(np.nanmean(ic_lab)), 4), "ic_raw": round(float(np.nanmean(ic_raw)), 4),
                                         "hist_ic_validate": c["hist_ic"]}
            for n in (5, 10, 20):
                s = book_spread(dm[rows], R[rows], ok, n); r[f"gross_N{n}_pct_yr"] = round(float(np.nanmean(s)) * per * 100, 1)
                if n == 5:
                    q = np.nanquantile(s, [0.02, 0.98]); st = s[(s > q[0]) & (s < q[1])]
                    r["gross_N5_trim2_pct_yr"] = round(float(np.nanmean(st)) * per * 100, 1)
                    r["gross_N5_median_pct_yr"] = round(float(np.nanmedian(s)) * per * 100, 1)
            s = book_spread(sig[rows], R[rows], ok, 5); r["gross_N5_not_demeaned_pct_yr"] = round(float(np.nanmean(s)) * per * 100, 1)
            res[c["id"]] = r; print(json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(out, "diag.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], os.path.expanduser(sys.argv[2]), sys.argv[3:])
