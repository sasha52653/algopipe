"""More intra-hour statistics of every Hyperliquid perp from the asset-context archive (the snapshots between T - 1h and T,
known at T; all additive, so a bar of any length sums its hours), as three external tables:

ext:hl_oiflow   who moved open interest - each step between snapshots is put in one of four boxes by the signs of the
                change in log open interest and of the mark price:
  oi_lu  open interest up while the price rose   (>= 0: longs opening, buyers in control)
  oi_su  open interest up while the price fell   (>= 0: shorts opening)
  oi_sc  open interest down while the price rose (<= 0: shorts closing or squeezed)
  oi_ll  open interest down while the price fell (<= 0: longs closing or liquidated)
ext:hl_prem     the premium of the perp over its oracle within the hour: prem_sum, prem2_sum (sum of squares), n (snapshots):
                mean = prem_sum / n, variance = prem2_sum / n - mean^2
ext:hl_book     the order book and the shape of returns: spr_sum (sum over snapshots of the impact spread, (ask - bid) / mid),
                imb_sum (sum of the book's tilt, (ask distance - bid distance) / (ask distance + bid distance) from the mid:
                > 0 = thinner asks side... the impact ask is farther than the impact bid), r3 (sum of cubed log steps of the
                mark: realised skew is r3 / rv2^1.5 with rv2 from ext:hl_minute); divide the sums by n from ext:hl_prem
Usage: import_hl_micro.py STORE ARCHIVE [YYYYMM YYYYMM]"""
import sys, os, io, glob, json, time
import numpy as np, pandas as pd, lz4.frame
from bt.data.store import Store
from bt.data.importers import iso_ns, hl_id

H = 3600 * 10**9
TABLES = {"hl_oiflow": (["oi_lu", "oi_su", "oi_sc", "oi_ll"], "Hyperliquid open-interest flow within the hour by the direction of price: longs opening, shorts opening, shorts closing, longs closing"),
          "hl_prem": (["prem_sum", "prem2_sum", "n"], "Hyperliquid premium over the oracle within the hour: sum, sum of squares and the number of snapshots"),
          "hl_book": (["spr_sum", "imb_sum", "r3"], "Hyperliquid order-book impact spread and tilt summed over the hour's snapshots, and the sum of cubed price steps")}
ALL = [f for fs, _ in TABLES.values() for f in fs]


def main(root, archive, months=None):
    st = Store(root); os.makedirs(os.path.join(st.root, "meta"), exist_ok=True)
    for name, (fields, desc) in TABLES.items():
        json.dump({"description": desc, "kind": "interval", "key": "instrument", "venue": "hyperliquid", "fields": fields, "point_in_time": True,
                   "license": "Hyperliquid public archive", "max_age_hours": 2.0, "draft": "built-in (scripts/import_hl_micro.py)"},
                  open(os.path.join(st.root, "meta", f"ext_{name}.json"), "w"), indent=1)
    files = sorted(glob.glob(f"{archive}/*.csv.lz4")); by = {}
    for f in files:
        by.setdefault(os.path.basename(f)[:6], []).append(f)
    last = None; tot = 0; carry = None

    def write(a, m):
        a = a[a["n"] >= 3]
        if not len(a):
            return 0
        ins = np.array([hl_id(c) for c in a["coin"]], dtype=object); T = a["T"].to_numpy(np.int64); n = 0
        for name, (fields, _) in TABLES.items():
            df = pd.concat([pd.DataFrame({"time": T, "instrument": ins, "field": f, "value": a[f].to_numpy(float), "avail_time": T}) for f in fields], ignore_index=True)
            n += st.write(f"ext_{name}", "ext", None, df)["added"]
        print(time.strftime("%H:%M:%S"), m, n, flush=True)
        return n
    cols = ["time", "coin", "mark_px", "open_interest", "premium", "mid_px", "impact_bid_px", "impact_ask_px"]
    for m in sorted(by):
        if months and m > months[1]:
            break
        parts = []
        for f in by[m]:
            d = pd.read_csv(io.BytesIO(lz4.frame.decompress(open(f, "rb").read())), usecols=cols)
            d = d.assign(time=iso_ns(d["time"]))
            d = d[np.isfinite(d["mark_px"]) & (d["mark_px"] > 0)]
            x = pd.concat([last, d], ignore_index=True) if last is not None else d
            x = x.sort_values(["coin", "time"], kind="stable")
            g = x.groupby("coin", sort=False)
            r = (np.log(x["mark_px"]) - np.log(g["mark_px"].shift())).to_numpy(float)
            oi = x["open_interest"].where(x["open_interest"] > 0)
            do = (np.log(oi) - np.log(oi.groupby(x["coin"], sort=False).shift())).fillna(0.0).to_numpy(float)
            up, dn = r > 0, r < 0
            mid = x["mid_px"].to_numpy(float); ask = x["impact_ask_px"].to_numpy(float); bid = x["impact_bid_px"].to_numpy(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                spr = np.where((mid > 0) & (ask >= bid), (ask - bid) / mid, 0.0)
                imb = np.where((ask - bid) > 0, ((ask - mid) - (mid - bid)) / (ask - bid), 0.0)
            pr = np.nan_to_num(x["premium"].to_numpy(float))
            x = x.assign(oi_lu=np.where(up, np.maximum(do, 0), 0.0), oi_su=np.where(dn, np.maximum(do, 0), 0.0),
                         oi_sc=np.where(up, np.minimum(do, 0), 0.0), oi_ll=np.where(dn, np.minimum(do, 0), 0.0),
                         prem_sum=pr, prem2_sum=pr * pr, n=1.0, spr_sum=np.nan_to_num(spr), imb_sum=np.nan_to_num(imb), r3=np.nan_to_num(r) ** 3,
                         T=-(-x["time"].to_numpy(np.int64) // H) * H)
            x = x[np.isfinite(r) & (x["time"].to_numpy(np.int64) > (int(last["time"].max()) if last is not None else -1))]
            last = d.sort_values("time", kind="stable").groupby("coin", sort=False).tail(1)
            if months and m < months[0]:
                continue
            parts.append(x.groupby(["coin", "T"], sort=False)[ALL].sum().reset_index())
        if not parts:
            continue
        a = pd.concat(([carry] if carry is not None else []) + parts, ignore_index=True).groupby(["coin", "T"], sort=False).sum().reset_index()
        end = a["T"].max()
        carry = a[a["T"] == end]; tot += write(a[a["T"] < end], m)
    if carry is not None:
        tot += write(carry, "last hour")
    print({"added": tot})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], tuple(sys.argv[3:5]) if len(sys.argv) >= 5 else None)
