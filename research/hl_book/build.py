"""The reduced book-depth rows (download.py) as the external table ext:hl_depth: one snapshot per Hyperliquid perp and
sampled hour (those ending 04:00, 12:00, 20:00 and 00:00 UTC), known at the hour's end, read by a bar for up to 9 hours.

  spr             median bid-ask spread, bps
  dep_b, dep_a    dollars resting in the best 20 bid / ask levels
  span_b, span_a  distance from the mid to the 20th level, bps
  den             dollars per bp of price over those levels, both sides
  imb             (dep_b - dep_a) / (dep_b + dep_a), mean over the hour
  top_b, top_a    dollars at the best bid / ask
Hours with fewer than 20 snapshots read are left out (the archive is thin in places).
Usage: build.py STORE BOOK_DIR [check]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from bt.data.store import Store
from bt.data.importers import hl_id

FIELDS = ["spr", "den", "dep_b", "dep_a", "span_b", "span_a", "imb", "top_b", "top_a"]
DESC = ("Hyperliquid order book near the touch, sampled four times a day: spread (spr, bps), dollars resting in the best 20 levels per side (dep_b, dep_a), how far those levels reach "
        "(span_b, span_a, bps), dollars per bp of price (den), the tilt between the sides (imb) and dollars at the best bid and ask (top_b, top_a)")


def main(root, book, check=None):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(book, "days", "*.parquet")))], ignore_index=True)
    d["time"] = (pd.to_datetime(d["day"], format="%Y%m%d", utc=True) + pd.to_timedelta(d["hour"] + 1, unit="h")).dt.tz_localize(None).astype("datetime64[ns]").astype("int64")
    all_n = len(d); d = d[d["n"] >= 20]
    mon = d.assign(m=d["day"].str[:6]).groupby("m").agg(days=("day", "nunique"), coins=("coin", "nunique"), rows=("coin", "size"), n=("n", "median"))
    full = d.assign(m=d["day"].str[:6]).groupby(["m", "day"])["hour"].nunique().groupby("m").mean().round(2)
    rep = {"rows": int(len(d)), "dropped_thin": int(all_n - len(d)), "coins": int(d["coin"].nunique()), "from": d["day"].min(), "to": d["day"].max(),
           "by_month": {m: {"days": int(r.days), "coins": int(r.coins), "hours_per_day": float(full[m]), "snapshots_per_hour": float(r.n)} for m, r in mon.iterrows()}}
    print(json.dumps(rep), flush=True)
    if check:
        return
    st = Store(root); ins = np.array([hl_id(c) for c in d["coin"]], dtype=object); T = d["time"].to_numpy(np.int64)
    df = pd.concat([pd.DataFrame({"time": T, "instrument": ins, "field": f, "value": d[f].to_numpy(float), "avail_time": T}) for f in FIELDS], ignore_index=True)
    df = df[np.isfinite(df["value"])]
    json.dump({"description": DESC, "kind": "snapshot", "key": "instrument", "venue": "hyperliquid", "fields": FIELDS, "point_in_time": True, "license": "Hyperliquid public archive",
               "max_age_hours": 9.0, "draft": "built-in (research/hl_book/build.py)"}, open(os.path.join(st.root, "meta", "ext_hl_depth.json"), "w"), indent=1)
    print("hl_depth", len(df), "rows,", st.write("ext_hl_depth", "ext", None, df)["added"], "added", flush=True)
    json.dump(rep, open(os.path.join(book, "build.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
