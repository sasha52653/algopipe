"""Refresh the research store past the last snapshot (research-20261213-1h) for the screen and its candidates.
  binance STORE FROM TO     Binance perp and spot 4h bars from the archive's daily files (source binance_archive, beside the
                            monthly files) and funding from the REST API (source binance_api), FROM..TO inclusive, YYYY-MM-DD
  ctx STORE LIVE_STORE      Hyperliquid asset contexts from the live store's hourly snapshots (source hyperliquid_api): the S3
                            archive stops on 2 December 2026
  copy STORE LIVE SOURCE TABLE BAR FIRST_PARTITION   one live-store series from a partition (YYYY-MM) on
  fills STORE FROM TO       Hyperliquid fills per coin and hour (hl_flow, requester-pays node archive), YYYYMMDD
  snapshot STORE ID NOTE    a snapshot of the store
  check STORE ID            the last time of every series in a snapshot
The 1-minute tables (hl_minute, hl_oiflow, hl_prem, hl_book) and the book depth come only from the S3 archive and stay
where it ends."""
import concurrent.futures as cf, glob, json, os, sys
import pandas as pd
from bt.data.store import Store

log = lambda *a: print(*a, flush=True)


def safe(fn):
    """One symbol's failure (a listing with a non-ASCII ticker, a timeout) leaves that symbol out instead of the run."""
    def f(*a):
        try:
            return fn(*a)
        except Exception as e:                                                # noqa: BLE001
            log("skipped", a[:2], type(e).__name__, str(e)[:120]); return pd.DataFrame()
    return f


def binance(root, d0, d1):
    from bt.data.adapters import binance_archive as BA, binance_api as BAPI
    st = Store(root); days = [d.strftime("%Y-%m-%d") for d in pd.date_range(d0, d1, freq="D")]
    kl, fu = safe(BA.klines_daily), safe(BAPI.funding)
    for kind, table in (("perp", "bars"), ("spot", "spot")):
        syms = [s for s in BA.list_symbols(kind) if s.isascii()]; log(kind, len(syms), "symbols")
        for day in days:
            with cf.ThreadPoolExecutor(16) as ex:
                parts = [d for d in ex.map(lambda s: kl(kind, s, "4h", day), syms) if len(d)]
            r = st.write("binance_archive", table, "4h", pd.concat(parts, ignore_index=True)) if parts else None
            log(kind, day, len(parts), "symbols", r)
    syms = [s for s in BA.list_symbols("perp") if s.isascii()]; t0 = pd.Timestamp(d0).value // 10**6; t1 = (pd.Timestamp(d1) + pd.Timedelta(days=1)).value // 10**6
    with cf.ThreadPoolExecutor(4) as ex:
        parts = [p for p in ex.map(lambda s: fu(s, t0, t1), syms) if len(p)]
    log("funding", len(parts), "symbols", st.write("binance_api", "funding", None, pd.concat(parts, ignore_index=True)) if parts else None)


def ctx(root, live):
    st = Store(root)
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(live), "raw", "hyperliquid_api", "asset_ctx", "*", "*.parquet"))):
        if os.path.basename(f) >= "2026-11.parquet":
            d = pd.read_parquet(f); log(os.path.basename(f), len(d), st.write("hyperliquid_api", "asset_ctx", None, d))


def copy(root, live, source, table, bar, first_partition):
    """Rows of one live-store series (e.g. hyperliquid_api bars 1h) from a partition on, written into the research store."""
    st = Store(root); bar = None if bar in ("-", "none") else bar
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(live), "raw", source, table, bar or "-", "*.parquet"))):
        if os.path.basename(f) >= f"{first_partition}.parquet":
            d = pd.read_parquet(f); log(os.path.basename(f), len(d), st.write(source, table, bar, d))


def fills(root, d0, d1):
    from bt.data.connectors import HyperliquidFills
    log(HyperliquidFills().run(Store(root), {"from": d0, "to": d1, "workers": 4, "usd_max": 5}, log=log))


def snapshot(root, sid, note):
    from bt.data import snapshot as S
    m = S.create(Store(root), sid, note); log({k: m[k] for k in ("id", "n_files", "n_rows")})


def check(root, sid):
    import pyarrow.parquet as pq
    m = json.load(open(os.path.join(root, "snapshots", f"{sid}.json"))); by = {}
    for f in m["files"]:
        by.setdefault("/".join(f.split("/")[1:-1]), []).append(f)
    for k in sorted(by):
        last = sorted(by[k])[-1]; p = os.path.join(root, last)
        try:
            t = pq.read_table(p, columns=["time"]).column("time").to_pandas()
            log(f"{k:<34} {pd.to_datetime(t.max())}")
        except Exception as e:                                                # noqa: BLE001
            log(f"{k:<34} {type(e).__name__}")


if __name__ == "__main__":
    mode, root = sys.argv[1], os.path.expanduser(sys.argv[2]); a = sys.argv[3:]
    {"binance": binance, "ctx": ctx, "copy": copy, "fills": fills, "snapshot": snapshot, "check": check}[mode](root, *a)
