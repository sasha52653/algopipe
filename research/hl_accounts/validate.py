"""One look at the account screen's survivors on 21 Mar - 20 Sep 2026, exactly as found: the screen's book (long the top
fifth, short the bottom fifth, held h bars, costs and funding), the screen's universe. Pass: net > 0 and t >= 2.
Usage: validate.py CONFIG OUT.json"""
import json, sys
import numpy as np
from pilot.loop import Pilot, load_config, ic_profile
from pilot import screen as SC
from bt import execution as EX
from bt.strategy import expr as E
from bt.util import to_ns, BAR_NS

TESTS = [("4h", "hl_v", "sum(ext(name='hl_aflow', field='flow_smart'), 18)", 84),
         ("1d", "hl1d_v", "ts_rank(ext(name='hl_acct', field='basis_short'), 30)", 20)]
WIN = ("2026-03-21 00:00", "2026-09-21 00:00")


def main(cfg_path, out):
    cfg = load_config(cfg_path); P = Pilot(cfg, None, log=lambda m: None); res = []
    for bar, dk, f, h in TESTS:
        P.use(bar)
        cx = P.sess.context(dk, {"universe": dict(SC.UNIVERSE)}); mv = cx.panel
        rows = (mv.times >= to_ns(WIN[0])) & (mv.times < to_ns(WIN[1]))
        fee, slip = EX.cost_rates(P.ex, list(mv.instruments)); cost = float(np.median(fee + slip))
        x = np.asarray(E.evaluate(E.parse(f, cx.bpd), cx), float)
        bpy = 365 * 86400 * 10**9 / BAR_NS[bar]
        r = {}
        for hh in sorted({h, max(1, h // 2), h * 2}):
            v = ic_profile(x, mv["close"], cx.universe, rows, horizons=(hh,), cost=cost, bars_per_year=bpy, funding=mv["funding"]).get(hh)
            r[hh] = v
        main_r = r[h]
        ok = bool(main_r and main_r[1] is not None and main_r[4] > 0 and main_r[1] >= 2)
        res.append({"bar": bar, "formula": f, "h": h, "pass": ok, "ic_t_gross_cost_net_churn": main_r, "neighbours": {k: v for k, v in r.items() if k != h},
                    "names_per_bar": float(np.median(cx.universe[rows].sum(1)))})
        print(bar, f, "h", h, "->", main_r, "PASS" if ok else "not passed", "| h/2, 2h:", {k: v for k, v in r.items() if k != h}, "| names", res[-1]["names_per_bar"], flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
