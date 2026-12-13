"""Feature library: the 64 portable features of model C (set 'portable64') and the funding, premium, spot and
listing-age features used by the research. Every definition is copied from the research code (study.Panel.features,
bpanel.portable_features / flow_feats) operation for operation, so values are equal bit for bit.

Parameterized base features (usable in expressions):
  mom(bars), res(bars)               log return over `bars`, raw or minus beta x factor, scaled by sigma x sqrt(bars)
  volr, vsurge, cloc(bars), pvcorr, range, beta, logadv, logadv_rel, logsig
  mkt(bars), alt(bars), mkt_volr, disp            market context, the same value for every instrument
  tbi(bars), tbi_chg, cnt_z, size_z  order flow from taker-buy volume and trade counts (flow = 'own' or a join alias)
  xr(name)                            cross-sectional rank in the universe, minus 0.5 (name = any feature name)
  funding_sum(bars), funding_ann(bars), listing_age_days, dollar_volume, resid_lret2
"""
from __future__ import annotations
import numpy as np, pandas as pd
from .core import Context, feature, FEATURES

LOOK = {"4h": 1, "12h": 3, "1d": 6, "3d": 18, "7d": 42, "14d": 84}           # 4h bars per look-back name


def _F(cx: Context, a: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(a)


def _c(cx):   return _F(cx, cx.panel["close"])
def _lc(cx):  return np.log(_c(cx))
def _sig(cx): return _F(cx, cx.get("sigma"))
def _u(cx):   return pd.DataFrame(cx.universe)


def _dv(cx) -> pd.DataFrame:
    return _F(cx, cx.panel["volume"]) * _c(cx)


def _adv(cx) -> pd.DataFrame:
    b = cx.bpd
    return _dv(cx).rolling(7 * b, min_periods=7 * b).mean() * b


@feature("dollar_volume")
def dollar_volume(cx: Context) -> np.ndarray:
    return _dv(cx).to_numpy()


@feature("mom")
def mom(cx: Context, bars: int) -> np.ndarray:
    return (_lc(cx).diff(bars) / (_sig(cx) * np.sqrt(bars))).to_numpy()


@feature("res")
def res(cx: Context, bars: int) -> np.ndarray:
    lc = _lc(cx); rk = lc.diff(bars); fk = lc[cx.fi].diff(bars)
    return ((rk - _F(cx, cx.get("beta_factor")).mul(fk, axis=0)) / (_sig(cx) * np.sqrt(bars))).to_numpy()


@feature("volr")
def volr(cx: Context) -> np.ndarray:
    b = cx.bpd; lr = _F(cx, cx.get("lret"))
    return (lr.rolling(2 * b, min_periods=b).std() / lr.rolling(14 * b, min_periods=7 * b).std()).to_numpy()


@feature("vsurge")
def vsurge(cx: Context) -> np.ndarray:
    b = cx.bpd; dv = _dv(cx)
    return np.log(dv.rolling(b).mean() / dv.rolling(7 * b).mean()).to_numpy()


@feature("cloc")
def cloc(cx: Context, bars: int) -> np.ndarray:
    c = _c(cx); lo = _F(cx, cx.panel["low"]).rolling(bars).min(); hi = _F(cx, cx.panel["high"]).rolling(bars).max()
    return ((c - lo) / (hi - lo) - 0.5).to_numpy()


@feature("pvcorr")
def pvcorr(cx: Context) -> np.ndarray:
    b = cx.bpd
    return _F(cx, cx.get("lret")).rolling(7 * b, min_periods=3 * b).corr(np.log(_dv(cx) + 1.0).diff()).to_numpy()


@feature("range")
def range_(cx: Context) -> np.ndarray:
    b = cx.bpd
    return (np.log(_F(cx, cx.panel["high"]) / _F(cx, cx.panel["low"])).rolling(b).mean() / _sig(cx)).to_numpy()


@feature("beta")
def beta(cx: Context) -> np.ndarray:
    return cx.get("beta_factor")


@feature("logadv")
def logadv(cx: Context) -> np.ndarray:
    return np.log(_adv(cx)).to_numpy()


@feature("logadv_rel")
def logadv_rel(cx: Context) -> np.ndarray:
    """log ADV minus its median over the universe at the same bar."""
    adv = _adv(cx); la = np.log(adv.where(adv > 0))
    return la.sub(la.where(_u(cx)).median(axis=1), axis=0).to_numpy()


@feature("logsig")
def logsig(cx: Context) -> np.ndarray:
    return np.log(_sig(cx)).to_numpy()


def _broadcast(cx, s: pd.Series) -> np.ndarray:
    return pd.DataFrame(1.0, index=range(len(cx.panel.times)), columns=range(len(cx.panel.instruments))).mul(s, axis=0).to_numpy()


@feature("mkt")
def mkt(cx: Context, bars: int) -> np.ndarray:
    lf = _lc(cx)[cx.fi]; sf = _sig(cx)[cx.fi]
    return _broadcast(cx, lf.diff(bars) / (sf * np.sqrt(bars)))


@feature("alt")
def alt(cx: Context, bars: int) -> np.ndarray:
    return _broadcast(cx, (_lc(cx).diff(bars) / (_sig(cx) * np.sqrt(bars))).where(_u(cx)).mean(axis=1))


@feature("px")
def px(cx: Context, field: str = "close") -> np.ndarray:
    """The bar's own price: field 'close' (default), 'open', 'high' or 'low'. Price levels differ between coins, so compare
    a coin with its own past: px() > delay(ts_max(px(field='high'), 72), 1) is a close above the highest high of the 72
    bars before it; px() / delay(px(), 24) - 1 is the plain return over 24 bars."""
    if field not in ("close", "open", "high", "low"):
        raise ValueError(f"px field must be close, open, high or low, got {field!r}")
    return np.asarray(cx.panel[field], float)


@feature("dow")
def dow(cx: Context) -> np.ndarray:
    """Day of the week of the bar's close, UTC: 0 Monday ... 6 Sunday (a bar closing at 00:00 belongs to the new day)."""
    return _broadcast(cx, pd.Series(pd.to_datetime(cx.panel.times).dayofweek.to_numpy(float)))


@feature("hour")
def hour(cx: Context) -> np.ndarray:
    """Hour of the bar's close, UTC (0 to 23)."""
    return _broadcast(cx, pd.Series(pd.to_datetime(cx.panel.times).hour.to_numpy(float)))


@feature("mkt_volr")
def mkt_volr(cx: Context) -> np.ndarray:
    b = cx.bpd; f = _F(cx, cx.get("lret"))[cx.fi]
    return _broadcast(cx, f.rolling(2 * b).std() / f.rolling(14 * b).std())


@feature("disp")
def disp(cx: Context) -> np.ndarray:
    b = cx.bpd; u = _u(cx)
    return _broadcast(cx, _F(cx, cx.get("lret")).where(u).std(axis=1).rolling(b).mean() / _sig(cx).where(u).median(axis=1))


def _flow(cx, flow: str):
    """(volume, taker-buy volume, trades) from the instrument's own bars (filled: 0 on a missing bar) or from a join
    alias (raw: NaN where the other venue has no bar). 'auto' = the data spec's flow_from (default own)."""
    if flow == "auto":
        flow = cx.panel.meta.get("flow", "own")
    if flow == "own":
        v, tb, n = (_F(cx, cx.panel[k]) for k in ("volume", "taker_buy_volume", "trades"))
        raw = cx.panel.fields.get("taker_buy_volume_raw")
        if raw is not None:                                    # a venue that never reported taker-buy volume (so far): unknown, not 0
            tb = tb.where(np.maximum.accumulate(np.isfinite(raw), axis=0))
        return v, tb, n
    return (_F(cx, cx.panel[f"{flow}.{k}"]) for k in ("volume", "taker_buy_volume", "trades"))


@feature("tbi")
def tbi(cx: Context, bars: int, flow: str = "auto") -> np.ndarray:
    v, tb, _ = _flow(cx, flow); mp = max(1, bars // 2)
    sv = v.rolling(bars, min_periods=mp).sum(); st = tb.rolling(bars, min_periods=mp).sum()
    return ((2 * st - sv) / sv.where(sv > 0)).to_numpy()


@feature("tbi_chg")
def tbi_chg(cx: Context, flow: str = "auto") -> np.ndarray:
    b = cx.bpd
    return cx.get("tbi", bars=b, flow=flow) - cx.get("tbi", bars=7 * b, flow=flow)


@feature("cnt_z")
def cnt_z(cx: Context, flow: str = "auto") -> np.ndarray:
    b = cx.bpd; _, _, cnt = _flow(cx, flow); c = cnt.where(cnt > 0)
    return np.log(c / c.rolling(7 * b, min_periods=3 * b).mean()).to_numpy()


@feature("size_z")
def size_z(cx: Context, flow: str = "auto") -> np.ndarray:
    b = cx.bpd; v, _, cnt = _flow(cx, flow); c = cnt.where(cnt > 0)
    sz = np.log(v.where(v > 0) / c)
    return (sz - sz.rolling(7 * b, min_periods=3 * b).mean()).to_numpy()


@feature("xr")
def xr(cx: Context, name: str, **params) -> np.ndarray:
    """Cross-sectional percentile rank among universe members, minus 0.5."""
    return (_F(cx, cx.get(name, **params)).where(_u(cx)).rank(axis=1, pct=True) - 0.5).to_numpy()


@feature("funding_sum")
def funding_sum(cx: Context, bars: int) -> np.ndarray:
    """Sum of funding settled over the last `bars` bars (rate per unit of position; positive = longs pay)."""
    return _F(cx, cx.panel["funding"]).rolling(bars, min_periods=bars).sum().to_numpy()


@feature("funding_ann")
def funding_ann(cx: Context, bars: int) -> np.ndarray:
    return cx.get("funding_sum", bars=bars) * (365 * cx.bpd / bars)


_POS_OI = {"oi": "pos.oi", "oi_usd": "pos.oi_usd"}


def _ctx(cx: Context, name: str) -> pd.DataFrame:
    """A Hyperliquid asset-context field. On another exchange's panel (e.g. Binance rows a pooled model trains on) the
    inputs do not exist: missing values throughout. A Hyperliquid panel built without the table is a setup error.
    Open interest falls back to Binance's positioning snapshots when the panel has them and no asset contexts (Binance
    data with "positioning", or a panel joining it): oi and oi_usd from the snapshots, day_volume_usd as the traded
    dollar volume of the last day on the venue the open interest is from."""
    if f"ctx.{name}" not in cx.panel.fields and name in _POS_OI and _POS_OI[name] in cx.panel.fields:
        return _F(cx, cx.panel[_POS_OI[name]])
    if f"ctx.{name}" not in cx.panel.fields and name == "day_volume_usd" and "pos.oi_usd" in cx.panel.fields:
        a = (cx.panel.meta or {}).get("pos_from")
        qv = cx.panel[f"{a}.quote_volume"] if a and f"{a}.quote_volume" in cx.panel.fields else cx.panel["quote_volume"]
        return _F(cx, qv).rolling(cx.bpd, min_periods=cx.bpd).sum()
    if f"ctx.{name}" not in cx.panel.fields:
        if not any(str(i).startswith("hl:") for i in cx.panel.instruments):
            return _F(cx, np.full(cx.panel.shape, np.nan))
        raise ValueError("open interest, premium and spread features need the asset_ctx table: Hyperliquid data with "
                         "\"asset_ctx\" in its tables")
    return _F(cx, cx.panel[f"ctx.{name}"])


@feature("oi_chg")
def oi_chg(cx: Context, bars: int) -> np.ndarray:
    """Change in log open interest (in coins, so price moves do not count) over `bars` bars."""
    return np.log(_ctx(cx, "oi").where(_ctx(cx, "oi") > 0)).diff(bars).to_numpy()


@feature("oi_turn")
def oi_turn(cx: Context) -> np.ndarray:
    """log(open interest in dollars / 24h traded dollar volume): how much positioning there is per unit of trading."""
    v = _ctx(cx, "day_volume_usd")
    return np.log((_ctx(cx, "oi_usd") / v.where(v > 0)).where(lambda x: x > 0)).to_numpy()


@feature("spread")
def spread(cx: Context, bars: int = 6) -> np.ndarray:
    """log of the mean impact spread (bps) over `bars` bars: the cost of trading a standard size, a liquidity measure."""
    s = _ctx(cx, "spread_bps").where(lambda x: x > 0)
    return np.log(s.rolling(bars, min_periods=max(1, bars // 2)).mean()).to_numpy()


@feature("spread_chg")
def spread_chg(cx: Context, bars: int = 6, long: int = 42) -> np.ndarray:
    """spread(bars) minus the log mean spread over `long` bars: liquidity drying up (> 0) or improving."""
    s = _ctx(cx, "spread_bps").where(lambda x: x > 0)
    return cx.get("spread", bars=bars) - np.log(s.rolling(long, min_periods=max(1, long // 2)).mean()).to_numpy()


@feature("prem")
def prem(cx: Context, bars: int = 6) -> np.ndarray:
    """Mean premium of the perp over its oracle (spot index) price over `bars` bars."""
    return _ctx(cx, "premium").rolling(bars, min_periods=max(1, bars // 2)).mean().to_numpy()


def _join(cx: Context, field: str, join: str) -> pd.DataFrame:
    k = f"{join}.{field}"
    if k not in cx.panel.fields:
        if not any(str(i).startswith("hl:") for i in cx.panel.instruments):   # rows of another exchange (a pooled model's training data)
            return _F(cx, np.full(cx.panel.shape, np.nan))
        raise ValueError(f"this feature needs the data's join {join!r} with its {field} (the Hyperliquid data joins Binance as 'bn' with bars and funding)")
    return _F(cx, cx.panel[k])


@feature("fund_gap")
def fund_gap(cx: Context, bars: int, join: str = "bn") -> np.ndarray:
    """Funding paid on this market minus funding on the same asset on the joined exchange, summed over `bars` bars
    (fractions of notional; > 0: longs pay more here). The carry of a hedged pair short here and long there."""
    d = _F(cx, cx.panel["funding"]) - _join(cx, "funding", join)
    return d.rolling(bars, min_periods=bars).sum().to_numpy()


@feature("px_gap")
def px_gap(cx: Context, join: str = "bn") -> np.ndarray:
    """log(close here / close of the same asset on the joined exchange): the price gap between the two venues."""
    o = _join(cx, "close", join)
    return np.log(_F(cx, cx.panel["close"]) / o.where(o > 0)).to_numpy()


def _tab(cx: Context, key: str, venue: str, table: str) -> pd.DataFrame:
    """A field of an optional table: missing on another exchange's panel, an error on the table's own exchange without it."""
    if key not in cx.panel.fields:
        if not any(str(i).startswith(venue + ":") for i in cx.panel.instruments):
            return _F(cx, np.full(cx.panel.shape, np.nan))
        raise ValueError(f"this feature needs the {table} table: data with \"{table}\" in its tables")
    return _F(cx, cx.panel[key])


_LS = {"accounts": "ls_accounts", "top_accounts": "top_ls_accounts", "top_positions": "top_ls_positions"}


def _ls(cx, kind):
    if kind not in _LS:
        raise ValueError(f"kind must be one of {sorted(_LS)}")
    r = _tab(cx, f"pos.{_LS[kind]}", "binance", "positioning")
    return np.log(r.where(r > 0))


@feature("ls_ratio")
def ls_ratio(cx: Context, kind: str = "accounts") -> np.ndarray:
    """log of Binance's long/short ratio: 'accounts' (all accounts with a position), 'top_accounts' or 'top_positions'
    (the top 20% of traders by margin, counted by accounts or by position size); > 0: more long than short."""
    return _ls(cx, kind).to_numpy()


@feature("ls_chg")
def ls_chg(cx: Context, bars: int, kind: str = "accounts") -> np.ndarray:
    """Change of log long/short ratio (as ls_ratio) over `bars` bars: positioning turning long (> 0) or short."""
    return _ls(cx, kind).diff(bars).to_numpy()


@feature("taker_ls")
def taker_ls(cx: Context, bars: int) -> np.ndarray:
    """Mean over `bars` bars of log(taker buy volume / taker sell volume) from Binance's hourly positioning snapshots."""
    r = _tab(cx, "pos.taker_ls_ratio", "binance", "positioning")
    return np.log(r.where(r > 0)).rolling(bars, min_periods=max(1, bars // 2)).mean().to_numpy()


def _hlflow(cx, k):
    return _tab(cx, f"flow.{k}", "hl", "hl_flow")


@feature("liq")
def liq(cx: Context, bars: int, side: str = "long") -> np.ndarray:
    """Liquidated notional on Hyperliquid over `bars` bars as a share of the coin's dollar volume over them: side 'long'
    (longs liquidated: forced selling), 'short' (forced buying) or 'net' (long minus short)."""
    if side not in ("long", "short", "net"):
        raise ValueError("side must be 'long', 'short' or 'net'")
    a = _hlflow(cx, "liq_long") if side == "long" else _hlflow(cx, "liq_short") if side == "short" else _hlflow(cx, "liq_long") - _hlflow(cx, "liq_short")
    dv = _dv(cx).rolling(bars, min_periods=bars).sum()
    return (a.rolling(bars, min_periods=bars).sum() / dv.where(dv > 0)).to_numpy()


@feature("open_flow")
def open_flow(cx: Context, bars: int) -> np.ndarray:
    """Hyperliquid taker notional opening longs minus opening shorts over `bars` bars, as a share of dollar volume:
    new positions taken aggressively (> 0: new longs)."""
    d = (_hlflow(cx, "tk_open_long") - _hlflow(cx, "tk_open_short")).rolling(bars, min_periods=bars).sum()
    dv = _dv(cx).rolling(bars, min_periods=bars).sum()
    return (d / dv.where(dv > 0)).to_numpy()


@feature("close_flow")
def close_flow(cx: Context, bars: int) -> np.ndarray:
    """Hyperliquid taker notional closing shorts (buying) minus closing longs (selling) over `bars` bars, as a share of
    dollar volume: positions abandoned aggressively (> 0: shorts covering)."""
    d = (_hlflow(cx, "tk_close_short") - _hlflow(cx, "tk_close_long")).rolling(bars, min_periods=bars).sum()
    dv = _dv(cx).rolling(bars, min_periods=bars).sum()
    return (d / dv.where(dv > 0)).to_numpy()


@feature("ext")
def ext(cx: Context, name: str, field: str) -> np.ndarray:
    """A field of an approved external table (the data desk's new sources), aligned to the bar: ext(name='...', field='...')."""
    k = f"ext.{name}.{field}"
    if k not in cx.panel.fields:
        raise ValueError(f"no external field {name}.{field} in this data (tables needs \"ext:{name}\")")
    return cx.panel[k]


def _unlock_events(cx: Context, min_size: float, kind: str):
    """Per column: (event times, sizes) of the asset's scheduled unlocks of at least min_size and the kind, or None when
    the asset has no documented schedule. A schedule is known ahead, so future dates may be read."""
    u = cx.panel.meta.get("unlocks")
    if u is None:
        raise ValueError("unlock features need the unlocks table: data with \"unlocks\" in its tables")
    if kind not in ("any", "insider", "other"):
        raise ValueError("unlock kind must be 'any', 'insider' or 'other'")
    out = []
    for i in cx.panel.instruments:
        d = u.get(i)
        if d is None:
            out.append(None); continue
        k = d["size"] >= min_size
        if kind != "any":
            k &= d["insider"] if kind == "insider" else ~d["insider"]
        t, sz = d["time"][k], d["size"][k]
        if len(t):                                                            # an insider and an other row on one day: one event
            ut, inv = np.unique(t, return_inverse=True)
            t, sz = ut, np.bincount(inv, weights=sz)
        out.append((t, sz))
    return out


@feature("unlock_days")
def unlock_days(cx: Context, min_size: float = 0.01, kind: str = "any") -> np.ndarray:
    """Days until the asset's next scheduled unlock (cliff) of at least min_size of the supply unlocked before it
    (kind 'any', 'insider': team, investors, private sale; 'other'); missing when none is scheduled or the asset has no
    documented schedule."""
    T = cx.panel.times; out = np.full(cx.panel.shape, np.nan)
    for j, ev in enumerate(_unlock_events(cx, min_size, kind)):
        if ev is None or not len(ev[0]):
            continue
        k = np.searchsorted(ev[0], T, side="right")
        ok = k < len(ev[0])
        out[ok, j] = (ev[0][k[ok]] - T[ok]) / 86_400e9
    return out


@feature("unlock_since")
def unlock_since(cx: Context, min_size: float = 0.01, kind: str = "any") -> np.ndarray:
    """Days since the asset's last scheduled unlock of at least min_size (as unlock_days); missing before the first."""
    T = cx.panel.times; out = np.full(cx.panel.shape, np.nan)
    for j, ev in enumerate(_unlock_events(cx, min_size, kind)):
        if ev is None or not len(ev[0]):
            continue
        k = np.searchsorted(ev[0], T, side="right") - 1
        ok = k >= 0
        out[ok, j] = (T[ok] - ev[0][k[ok]]) / 86_400e9
    return out


@feature("unlock_size")
def unlock_size(cx: Context, days: int = 14, kind: str = "any") -> np.ndarray:
    """Total size (fraction of the supply unlocked before) of the asset's scheduled unlocks in the next `days` days;
    0 when none, missing when the asset has no documented schedule."""
    T = cx.panel.times; out = np.full(cx.panel.shape, np.nan); w = int(days * 86_400e9)
    for j, ev in enumerate(_unlock_events(cx, 0.0, kind)):
        if ev is None:
            continue
        cs = np.concatenate([[0.0], np.cumsum(ev[1])])
        out[:, j] = cs[np.searchsorted(ev[0], T + w, side="right")] - cs[np.searchsorted(ev[0], T, side="right")]
    return out


@feature("listing_age_days")
def listing_age_days(cx: Context) -> np.ndarray:
    """Days since the instrument's first bar in the snapshot; NaN where it was present from the data's first bar."""
    ft = cx.panel.meta.get("first_time")
    out = np.full(cx.panel.shape, np.nan)
    if ft is None:
        return out
    k = ft >= 0
    out[:, k] = (cx.panel.times[:, None] - ft[None, k]) / 86400e9
    out[out < 0] = np.nan                                      # before the first bar: not listed yet (and its date not yet known)
    return out


@feature("resid_lret2")
def resid_lret2(cx: Context) -> np.ndarray:
    """Log return minus two-factor betas x (factor log return, log alt-index return)."""
    lr = _F(cx, cx.get("lret")); f = lr[cx.fi]
    a = pd.Series(np.log1p(cx.get("alt_ret")))
    prev = np.vstack([np.zeros((1, cx.universe.shape[1]), bool), cx.universe[:-1]])
    a[prev.sum(1) < 15] = np.nan
    return (lr - _F(cx, cx.get("beta_btc2")).mul(f, axis=0) - _F(cx, cx.get("beta_alt2")).mul(a, axis=0)).to_numpy()


# ---------------------------------------------------------------------------------------------- the portable64 set
_OWN = []
for n, k in LOOK.items():
    _OWN += [(f"mom_{n}", "mom", {"bars": k}), (f"res_{n}", "res", {"bars": k})]
_OWN += [("volr", "volr", {}), ("vsurge", "vsurge", {}), ("cloc_1d", "cloc", {"bars": 6}), ("cloc_7d", "cloc", {"bars": 42}), ("pvcorr", "pvcorr", {}),
         ("range", "range", {}), ("beta", "beta", {}), ("logadv", "logadv_rel", {}), ("logsig", "logsig", {})]
_CTX = [("mkt_4h", "mkt", {"bars": 1}), ("alt_4h", "alt", {"bars": 1}), ("mkt_1d", "mkt", {"bars": 6}), ("alt_1d", "alt", {"bars": 6}),
        ("mkt_7d", "mkt", {"bars": 42}), ("alt_7d", "alt", {"bars": 42}), ("mkt_volr", "mkt_volr", {}), ("disp", "disp", {})]
_FLOW = [("tbi_4h", "tbi", {"bars": 1}), ("tbi_1d", "tbi", {"bars": 6}), ("tbi_3d", "tbi", {"bars": 18}), ("tbi_7d", "tbi", {"bars": 42}),
         ("tbi_chg", "tbi_chg", {}), ("cnt_z", "cnt_z", {}), ("size_z", "size_z", {})]


def portable64(flow: str = "auto") -> list[tuple[str, str, dict]]:
    """[(column name, feature, params)] in model C's column order. flow: 'own' (Binance) or the join alias holding the
    Binance bars of each coin (Hyperliquid). xr_logadv ranks log ADV itself (as the research did), not the relative one."""
    own = [(n, f, dict(p)) for n, f, p in _OWN]
    xr_own = [("xr_" + n, "xr", {"name": "logadv" if n == "logadv" else f, **p}) for n, f, p in _OWN]
    fl = [(n, f, dict(p, flow=flow)) for n, f, p in _FLOW]
    xr_fl = [("xr_" + n, "xr", {"name": f, **p}) for n, f, p in fl]
    return own + xr_own + _CTX + fl + xr_fl


_CTXF = [("oi_chg_1d", "oi_chg", {"bars": 6}), ("oi_chg_3d", "oi_chg", {"bars": 18}), ("oi_chg_7d", "oi_chg", {"bars": 42}),
         ("oi_turn", "oi_turn", {}), ("spread_1d", "spread", {"bars": 6}), ("spread_chg", "spread_chg", {"bars": 6, "long": 42})]


def portable64_ctx(flow: str = "auto") -> list[tuple[str, str, dict]]:
    """portable64 plus Hyperliquid open interest and impact spread (needs the asset_ctx table), each also as a rank."""
    return portable64(flow) + [(n, f, dict(p)) for n, f, p in _CTXF] + [("xr_" + n, "xr", {"name": f, **p}) for n, f, p in _CTXF]


SETS = {"portable64": portable64, "portable64_ctx": portable64_ctx}


def matrix(cx: Context, columns: list[tuple[str, str, dict]]) -> dict[str, np.ndarray]:
    return {n: cx.get(f, **p) for n, f, p in columns}
