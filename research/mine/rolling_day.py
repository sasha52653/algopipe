"""Find in one month, trade only the first day after (protocol10.json), on protocol 8's saved pairs (nothing is searched again).
  rolling_day.py OUT -> OUT/rolling_day.json"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "screen")]
os.environ.setdefault("MINE_PROTOCOL", os.path.join(HERE, "protocol10.json"))
import rolling_week as RW
log = RW.log


def main(out):
    od = os.path.join(out, "rolling"); t0 = time.time(); pairs = []
    for f in sorted(os.listdir(od)):
        if not f.startswith("pair_"):
            continue
        rec = json.load(open(os.path.join(od, f))); strat, _ = RW.pair_weeks(out, rec); row = {"search": rec["pair"]["search"][0][:7], "by_cell": {}}
        for sname in ("ALL", "HELD"):
            top = sorted([x for x in strat if x["set"] == sname], key=lambda x: -x["search_pct_yr"])[:10]
            row[sname] = {"day1_only": round(float(np.mean([x["day1_only_pct"] for x in top])), 4), "day1_positive": int(sum(x["day1_only_pct"] > 0 for x in top)),
                          "days": {k: round(float(np.mean([x["days_pct"].get(k, 0.0) for x in top])), 4) for k in range(1, 8)}}
        for x in strat:
            row["by_cell"].setdefault(f"{x['set']} {x['tf']} {x['horizon']}", []).append(x["day1_only_pct"])
        pairs.append(row); log(f"{row['search']}: ALL {row['ALL']} | HELD {row['HELD']} ({time.time() - t0:.0f}s)")
    res = {"pairs": pairs, "sets": {}}
    for sname in ("ALL", "HELD"):
        v = np.array([p[sname]["day1_only"] for p in pairs]); t = float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))) if v.std(ddof=1) > 0 else None
        res["sets"][sname] = {"day1_only_mean_pct": round(float(v.mean()), 4), "t": round(t, 2) if t is not None else None, "share_positive": round(float((v > 0).mean()), 2),
                              "days_mean_pct": {k: round(float(np.mean([p[sname]["days"][k] for p in pairs])), 4) for k in range(1, 8)},
                              "works": bool((v > 0).mean() >= 0.6 and v.mean() > 0 and (t or 0) >= 2)}
    cells = {}
    for p in pairs:
        for k, v in p["by_cell"].items():
            cells.setdefault(k, []).extend(v)
    res["by_cell_day1_only"] = {k: {"n": len(v), "mean_pct": round(float(np.mean(v)), 4), "share_positive": round(float(np.mean(np.array(v) > 0)), 2)} for k, v in sorted(cells.items())}
    json.dump(res, open(os.path.join(out, "rolling_day.json"), "w"), indent=1); log(f"DAY DONE: {res['sets']}")


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
