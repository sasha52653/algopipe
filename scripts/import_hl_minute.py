"""Intra-hour statistics of every Hyperliquid perp from the asset-context archive (snapshots every minute, about every
four minutes from late 2026), as the external table ext:hl_minute (one row per coin, hour and field; additive, so a bar
of any length sums its hours):
  rv2       sum of squared log changes of the mark price between snapshots (realised variance of the hour)
  rv2_down  the same over falling steps only (downside variance)
  oi_down   sum of the falls in log open interest between snapshots (<= 0: positions closed or liquidated within the hour)
  oi_up     sum of the rises in log open interest (>= 0: positions opened)
An hour labelled T covers snapshots in (T - 1h, T]; known at T.
Usage: import_hl_minute.py STORE ARCHIVE [YYYYMM YYYYMM]"""
import sys, os, io, glob, json, time
import numpy as np, pandas as pd, lz4.frame
from bt.data.store import Store
from bt.data.importers import iso_ns, hl_id

NAME = "hl_minute"; H = 3600 * 10**9
META = {"description": "Hyperliquid intra-hour statistics from 1-minute state snapshots: realised variance, downside variance, falls and rises in open interest",
        "kind": "interval", "key": "instrument", "venue": "hyperliquid", "fields": ["rv2", "rv2_down", "oi_down", "oi_up"], "point_in_time": True,
        "license": "Hyperliquid public archive", "max_age_hours": 2.0, "draft": "built-in (scripts/import_hl_minute.py)"}


def main(root, archive, months=None):
    st = Store(root); os.makedirs(os.path.join(st.root, "meta"), exist_ok=True)
    json.dump(META, open(os.path.join(st.root, "meta", f"ext_{NAME}.json"), "w"), indent=1)
    files = sorted(glob.glob(f"{archive}/*.csv.lz4")); by = {}
    for f in files:
        by.setdefault(os.path.basename(f)[:6], []).append(f)
    last = None; tot = 0; carry = None                                         # the previous file's last snapshot per coin: steps cross midnight

    def write(a, m):
        a = a[a["n"] >= 3]
        if not len(a):
            return 0
        ins = np.array([hl_id(c) for c in a["coin"]], dtype=object); T = a["T"].to_numpy(np.int64)
        df = pd.concat([pd.DataFrame({"time": T, "instrument": ins, "field": f, "value": a[f].to_numpy(float), "avail_time": T}) for f in META["fields"]],
                       ignore_index=True)
        r = st.write(f"ext_{NAME}", "ext", None, df)
        print(time.strftime("%H:%M:%S"), m, r, flush=True)
        return r["added"]
    for m in sorted(by):
        if months and m > months[1]:
            break
        parts = []
        for f in by[m]:
            d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())), usecols=["time", "coin", "mark_px", "open_interest"])
            d = d.assign(time=iso_ns(d["time"]))
            d = d[np.isfinite(d["mark_px"]) & (d["mark_px"] > 0)]
            x = pd.concat([last, d], ignore_index=True) if last is not None else d
            x = x.sort_values(["coin", "time"], kind="stable")
            g = x.groupby("coin", sort=False)
            r = np.log(x["mark_px"]) - np.log(g["mark_px"].shift())
            oi = x["open_interest"].where(x["open_interest"] > 0)
            do = np.log(oi) - np.log(oi.groupby(x["coin"], sort=False).shift())
            x = x.assign(rv2=r * r, rv2_down=np.where(r < 0, r * r, 0.0), oi_down=np.minimum(do.fillna(0.0), 0.0), oi_up=np.maximum(do.fillna(0.0), 0.0),
                         T=-(-x["time"].to_numpy(np.int64) // H) * H)
            x = x[np.isfinite(x["rv2"]) & (x["time"] > (last["time"].max() if last is not None else -1))]
            last = d.sort_values("time", kind="stable").groupby("coin", sort=False).tail(1)
            if months and m < months[0]:
                continue
            a = x.groupby(["coin", "T"], sort=False).agg(rv2=("rv2", "sum"), rv2_down=("rv2_down", "sum"), oi_down=("oi_down", "sum"),
                                                         oi_up=("oi_up", "sum"), n=("time", "size")).reset_index()
            parts.append(a)
        if not parts:
            continue
        a = pd.concat(([carry] if carry is not None else []) + parts, ignore_index=True).groupby(["coin", "T"], sort=False).sum().reset_index()
        end = a["T"].max()                                                     # the month's last hour is closed by the next file's first snapshot
        carry = a[a["T"] == end]; tot += write(a[a["T"] < end], m)
    if carry is not None:
        tot += write(carry, "last hour")
    print({"added": tot})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], tuple(sys.argv[3:5]) if len(sys.argv) >= 5 else None)
