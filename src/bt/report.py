"""Run reports: one self-contained report.html (inline SVG charts with hover, light and dark), plus CSV files.

Charts: cumulative net P&L (fixed capital, so the curve is the sum of returns), drawdown from the running peak, and net
P&L per calendar month. A metrics table and the monthly table give the same figures as text.
"""
from __future__ import annotations
import html, json, os
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from . import metrics as M

DAY_NS = 86400 * 10**9

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666666;--grid:#e6e6e6;
 --series-1:#257de0;--neg:#ec4647;--mid:#efefef;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--surface-1);color:var(--text-primary)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;--neg:#eb6263;--mid:#383838}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --grid:#333333;--series-1:#338ced;--neg:#eb6263;--mid:#383838}
body{margin:0}.viz-root{min-height:100vh;padding:24px 16px;box-sizing:border-box}.wrap{max-width:1000px;margin:0 auto}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 8px}.sub{color:var(--text-secondary);margin:0 0 16px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}@media (max-width:600px){.kpis{grid-template-columns:repeat(2,1fr)}}.kpi{background:var(--surface-2);border-radius:8px;padding:10px 12px}
.kpi b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.kpi span{color:var(--text-secondary);font-size:12px}
.chart{position:relative}.chart svg{width:100%;height:auto;display:block}.tip{position:absolute;pointer-events:none;background:var(--surface-1);
 border:1px solid var(--grid);border-radius:6px;padding:4px 8px;font-size:12px;display:none;white-space:nowrap;box-shadow:0 2px 6px rgba(0,0,0,.12)}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}td,th{padding:3px 10px;text-align:right;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}.alarm{color:var(--neg)}
"""

JS = """
document.querySelectorAll('.chart').forEach(function(box){
  var d=JSON.parse(box.dataset.series), svg=box.querySelector('svg'), tip=box.querySelector('.tip'), x0=+box.dataset.x0, x1=+box.dataset.x1, W=+box.dataset.w;
  var cross=svg.querySelector('.cross');
  svg.addEventListener('mousemove',function(e){
    var r=svg.getBoundingClientRect(), px=(e.clientX-r.left)/r.width*W; if(px<x0||px>x1){tip.style.display='none';cross.style.display='none';return}
    var i=Math.round((px-x0)/(x1-x0)*(d.length-1)); i=Math.max(0,Math.min(d.length-1,i)); var p=d[i];
    tip.textContent=p[0]+'  '+p[1]; tip.style.display='block';
    var cx=(x0+(x1-x0)*i/Math.max(d.length-1,1)); cross.setAttribute('x1',cx); cross.setAttribute('x2',cx); cross.style.display='block';
    var left=cx/W*r.width; tip.style.left=Math.min(left+10,r.width-tip.offsetWidth-4)+'px'; tip.style.top='8px';
  });
  svg.addEventListener('mouseleave',function(){tip.style.display='none';cross.style.display='none'});
});
"""


def _ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n; mag = 10 ** np.floor(np.log10(raw)); step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    a, b = np.floor(lo / step + 1e-9), np.ceil(hi / step - 1e-9)
    return np.arange(a, b + 1) * step


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _xlabels(dates):
    """(index, label) at period starts: every quarter (year on January) for spans up to 3 years, else every January."""
    span_years = len({d[:4] for d in dates})
    out, prev = [], None
    for i, d in enumerate(dates):
        ym = d[:7]
        if ym == prev:
            continue
        first = prev is None; prev = ym; m = int(d[5:7])
        if first:
            continue
        if span_years <= 3 and m in (1, 4, 7, 10):
            out.append((i, d[:4] if m == 1 else MON[m - 1]))
        elif span_years > 3 and m == 1:
            out.append((i, d[:4]))
    return out


def _line_chart(dates, values, kind, title, fmt="{:+.1f}%"):
    W, H, L, R, T, B = 960, 260, 56, 12, 12, 28
    v = np.asarray(values, float); n = len(v)
    lo, hi = min(0.0, v.min()), max(0.0, v.max()); ts = _ticks(lo, hi); lo, hi = ts[0], ts[-1]
    X = lambda i: L + (W - L - R) * i / max(n - 1, 1); Y = lambda y: T + (H - T - B) * (hi - y) / (hi - lo)
    g = [f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)" stroke-width="1"/>'
         f'<text x="{L-6}" y="{Y(t)+4:.1f}" text-anchor="end" font-size="11" fill="var(--text-secondary)">{t:g}%</text>' for t in ts]
    for i, lab in _xlabels(dates):
        g.append(f'<text x="{X(i):.1f}" y="{H-8}" text-anchor="middle" font-size="11" fill="var(--text-secondary)">{lab}</text>')
    pts = " ".join(f"{X(i):.1f},{Y(y):.1f}" for i, y in enumerate(v))
    color = "var(--series-1)" if kind == "line" else "var(--neg)"
    mark = (f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>' if kind == "line" else
            f'<polygon points="{X(0):.1f},{Y(0):.1f} {pts} {X(n-1):.1f},{Y(0):.1f}" fill="{color}" fill-opacity="0.25" stroke="{color}" stroke-width="1.5"/>')
    zero = f'<line x1="{L}" x2="{W-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="var(--text-secondary)" stroke-width="1"/>'
    series = json.dumps([[d, fmt.format(y)] for d, y in zip(dates, v)])
    return (f'<h2>{html.escape(title)}</h2><div class="chart" data-series=\'{html.escape(series)}\' data-x0="{L}" data-x1="{W-R}" data-w="{W}">'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">{"".join(g)}{zero}{mark}'
            f'<line class="cross" y1="{T}" y2="{H-B}" stroke="var(--text-secondary)" stroke-width="1" stroke-dasharray="3 3" style="display:none"/></svg>'
            f'<div class="tip"></div></div>')


def _bar_chart(labels, values, title):
    W, H, L, R, T, B = 960, 240, 56, 12, 12, 28
    v = np.asarray(values, float); n = len(v)
    ts = _ticks(min(0.0, v.min()), max(0.0, v.max())); lo, hi = ts[0], ts[-1]
    Y = lambda y: T + (H - T - B) * (hi - y) / (hi - lo)
    slot = (W - L - R) / max(n, 1); bw = max(1.0, slot - 2)                         # 2px surface gap between bars
    g = [f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)"/>'
         f'<text x="{L-6}" y="{Y(t)+4:.1f}" text-anchor="end" font-size="11" fill="var(--text-secondary)">{t:g}%</text>' for t in ts]
    for i, (lab, y) in enumerate(zip(labels, v)):
        x = L + slot * i + 1; y0, y1 = sorted((Y(0), Y(y)))
        g.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(y1-y0, 0.5):.1f}" rx="{min(2, bw/2):.1f}" '
                 f'fill="{"var(--series-1)" if y >= 0 else "var(--neg)"}"/>')
    for i, lab in _xlabels([l + "-01" for l in labels]):
        g.append(f'<text x="{L + slot * i + 1 + bw / 2:.1f}" y="{H-8}" text-anchor="middle" font-size="11" fill="var(--text-secondary)">{lab}</text>')
    g.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="var(--text-secondary)"/>')
    series = json.dumps([[a, f"{y:+.1f}%"] for a, y in zip(labels, v)])
    return (f'<h2>{html.escape(title)}</h2><div class="chart" data-series=\'{html.escape(series)}\' data-x0="{L}" data-x1="{W-R}" data-w="{W}">'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">{"".join(g)}'
            f'<line class="cross" y1="{T}" y2="{H-B}" stroke="var(--text-secondary)" stroke-dasharray="3 3" style="display:none"/></svg><div class="tip"></div></div>')


def _engine_block(e) -> str:
    """Event-engine counters (stops, maker fills, liquidation, kill switch); nothing for the vectorized engine."""
    if not e or e.get("engine") != "event":
        return ""
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in e.items() if k != "engine" and v is not None)
    return f'<h2>Event engine</h2><div class="scroll"><table>{rows}</table></div>'


def render(run_dir: str) -> dict:
    res = json.load(open(os.path.join(run_dir, "result.json"))); man = json.load(open(os.path.join(run_dir, "manifest.json")))
    bars = pq.read_table(os.path.join(run_dir, "ledger", "bars.parquet")).to_pandas()
    bars = bars[bars["phase"] == "measure"]
    bi = pq.read_table(os.path.join(run_dir, "ledger", "by_instrument.parquet")).to_pandas()
    day = pd.to_datetime((bars["time"].to_numpy() - 1) // DAY_NS * DAY_NS, unit="ns", utc=True).strftime("%Y-%m-%d")
    daily = bars.groupby(day)[["gross", "fees", "slippage", "funding", "net"]].sum()
    eq = daily["net"].cumsum() * 100
    pb = bars["net"].cumsum().to_numpy() * 100; pdd = pb - np.maximum(np.maximum.accumulate(pb), 0.0)   # per bar, as metrics.maxdd
    dd = pd.Series(pdd, index=day).groupby(level=0).min().reindex(eq.index)   # each day's deepest point
    monthly = M.by_month(bars) * 100
    out = os.path.join(run_dir, "report"); os.makedirs(out, exist_ok=True)
    daily.assign(cum_net=eq / 100).to_csv(os.path.join(out, "daily.csv"), float_format="%.8g")
    monthly.rename("net_pct").to_csv(os.path.join(out, "monthly.csv"), float_format="%.6g")
    m = res["metrics"]; s = man["inputs"]["strategy"]
    kp = [("Net", f"{m['net']:+.1f}%/yr"), ("Sharpe", f"{m['sharpe']:.2f}"), ("Max drawdown", f"{m['maxdd']:.1f}%"), ("Worst day", f"{m['worst_day']:.1f}%"),
          ("Gross", f"{m['gross']:+.1f}%/yr"), ("Costs", f"{m['cost']:.1f}%/yr"), ("Funding", f"{m['funding']:+.1f}%/yr"), ("Turnover", f"{m['turn_day']:.2f}/day")]
    kpis = "".join(f'<div class="kpi"><b>{v}</b><span>{k}</span></div>' for k, v in kp)
    al = "".join(f'<li class="alarm">{html.escape(a)}</li>' for a in res["alarms"]) or "<li>none</li>"
    top = bi.sort_values("net", ascending=False)
    inst_rows = "".join(f"<tr><td>{html.escape(r.instrument)}</td><td>{r.net*100:+.2f}</td><td>{r.gross*100:+.2f}</td><td>{r.cost*100:.2f}</td><td>{r.funding*100:+.2f}</td></tr>"
                        for r in pd.concat([top.head(8), top.tail(5)]).drop_duplicates("instrument").itertuples())
    yrs = sorted({k[:4] for k in monthly.index}); months = [f"{i:02d}" for i in range(1, 13)]
    mt = "".join("<tr><td>" + y + "</td>" + "".join(f"<td>{monthly.get(f'{y}-{mm}', float('nan')):+.1f}</td>" if f"{y}-{mm}" in monthly else "<td></td>" for mm in months)
                 + f"<td><b>{monthly[[k for k in monthly.index if k.startswith(y)]].sum():+.1f}</b></td></tr>" for y in yrs)
    w = res["window"]; dev = " · dev run (uncommitted code)" if res.get("dev") else ""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run {res['run_id']}</title><style>{CSS}</style></head><body><div class="viz-root"><div class="wrap">
<h1>{html.escape(s.get('name', 'strategy'))}</h1>
<p class="sub">Run {res['run_id']} · {w['first_measured'][:10]} to {w['last_measured'][:10]} · {html.escape(str(man['inputs']['execution'].get('name', 'execution')))} costs · snapshot {man['snapshot']['id']}{dev}</p>
<div class="kpis">{kpis}</div>
{_line_chart(list(eq.index), eq.to_numpy(), "line", "Cumulative net P&L, % of capital")}
{_line_chart(list(dd.index), dd.to_numpy(), "area", "Drawdown from peak, % of capital")}
{_bar_chart(list(monthly.index), monthly.to_numpy(), "Net P&L per month, % of capital")}
<h2>Alarms</h2><ul>{al}</ul>
<h2>Monthly net P&L, %</h2><div class="scroll"><table><tr><th>Year</th>{''.join(f'<th>{x}</th>' for x in months)}<th>Year</th></tr>{mt}</table></div>
<h2>Instruments, % of capital over the window</h2><div class="scroll"><table><tr><th>Instrument</th><th>Net</th><th>Gross</th><th>Costs</th><th>Funding</th></tr>{inst_rows}</table></div>
<h2>All metrics</h2><div class="scroll"><table>{''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in m.items())}</table></div>
{_engine_block(res.get('engine'))}</div></div><script>{JS}</script></body></html>"""
    p = os.path.join(out, "report.html")
    with open(p, "w") as f:
        f.write(page)
    return {"report": p, "files": sorted(os.listdir(out))}


def _fmt(v, nd=2):
    return "" if v is None else (f"{v:+.{nd}f}" if isinstance(v, (int, float)) else str(v))


def render_validation(run_dir: str) -> dict:
    """report.html for a validation: verdict and reasons, pass rule, windows, cumulative net per window, the search,
    robustness variants, baseline, deflated Sharpe and governance."""
    res = json.load(open(os.path.join(run_dir, "result.json"))); man = json.load(open(os.path.join(run_dir, "manifest.json")))
    out = os.path.join(run_dir, "report"); os.makedirs(out, exist_ok=True)
    name = res.get("strategy_name") or man["inputs"]["strategy"].get("name", "strategy")
    cols = [("net", "Net %/yr"), ("sharpe", "Sharpe"), ("maxdd", "Max DD %"), ("worst_day", "Worst day %"), ("gross", "Gross"), ("cost", "Costs"), ("funding", "Funding")]
    wrows = "".join("<tr><td>" + html.escape(w["name"]) + "</td><td>" + html.escape(", ".join(g for g in w["groups"] if not g.startswith("step_"))) + "</td><td>"
                    + html.escape(w["from"][:10]) + "</td>" + "".join(f"<td>{_fmt(w['metrics'].get(k))}</td>" for k, _ in cols) + "</tr>" for w in res["windows"])
    charts = []
    for w in res["windows"]:
        p = os.path.join(run_dir, "ledger", f"{w['name'].replace(':', '_')}.parquet")
        if not os.path.exists(p):
            continue
        b = pq.read_table(p).to_pandas()
        if not len(b):
            continue
        day = pd.to_datetime((b["time"].to_numpy() - 1) // DAY_NS * DAY_NS, unit="ns", utc=True).strftime("%Y-%m-%d")
        eq = b.groupby(day)["net"].sum().cumsum() * 100
        charts.append(_line_chart(list(eq.index), eq.to_numpy(), "line", f"{w['name']}: cumulative net P&L, % of capital"))
    cand = sorted(res.get("candidates", []), key=lambda c: -(c["metrics"].get("sharpe") or -1e9))[:15]
    crows = "".join(f"<tr><td>{html.escape(c['scope'])}</td><td>{html.escape(json.dumps(c['overrides'], sort_keys=True))}</td><td>{_fmt(c['metrics'].get('net'))}</td><td>{_fmt(c['metrics'].get('sharpe'))}</td></tr>" for c in cand)
    rrows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(r['window'])}</td><td>{_fmt(r['metrics'].get('net', r['metrics'].get('net_p50')))}</td><td>{_fmt(r['metrics'].get('sharpe', r['metrics'].get('sharpe_p05')))}</td></tr>"
                    for k, rs in (res.get("robustness") or {}).items() for r in rs)
    d = res.get("deflated_sharpe") or {}; g = res.get("governance") or {}
    reasons = "".join(f"<li>{html.escape(x)}</li>" for x in res.get("reasons", [])) or "<li>none</li>"
    alarms = "".join(f'<li class="alarm">{html.escape(a)}</li>' for a in res.get("alarms", [])) or "<li>none</li>"
    base = res.get("baseline")
    btxt = f"<p>Paired daily difference against the baseline: t = {_fmt(base['vs_baseline'].get('t'))}, mean {_fmt(base['vs_baseline'].get('mean'))} %/yr over {base['vs_baseline'].get('days')} days.</p>" if base else "<p>No baseline in this scheme.</p>"
    sel = res.get("selected")
    kp = [("Verdict", res["verdict"]), ("Pass rule", "holds" if res["pass"]["value"] else "does not hold"), ("Deflated Sharpe", _fmt(d.get("dsr"), 3).lstrip("+")),
          ("Trials counted", str(d.get("trials")))]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Validation {res['run_id']}</title><style>{CSS}</style></head><body><div class="viz-root"><div class="wrap">
<h1>{html.escape(name)}</h1>
<p class="sub">Validation {res['run_id']} · scheme {html.escape(man['inputs']['scheme'].get('name', ''))} · campaign {html.escape(str(res.get('campaign')))}{' · dev run (uncommitted code)' if res.get('dev') else ''}</p>
<div class="kpis">{''.join(f'<div class="kpi"><b>{html.escape(v)}</b><span>{k}</span></div>' for k, v in kp)}</div>
<h2>Why</h2><ul>{reasons}</ul>
<p><code>{html.escape(res['pass']['rule'])}</code></p>
<h2>Windows</h2><div class="scroll"><table><tr><th>Window</th><th>Group</th><th>From</th>{''.join(f'<th>{h}</th>' for _, h in cols)}</tr>{wrows}</table></div>
{''.join(charts)}
<h2>Search</h2><p>Selected: <code>{html.escape(json.dumps(sel, sort_keys=True))}</code></p>
{'<div class="scroll"><table><tr><th>Scope</th><th>Overrides</th><th>Net</th><th>Sharpe</th></tr>' + crows + '</table></div>' if crows else '<p>No search in this scheme.</p>'}
<h2>Robustness</h2>{'<div class="scroll"><table><tr><th>Variant</th><th>Window</th><th>Net (median for bootstrap)</th><th>Sharpe (5th pct for bootstrap)</th></tr>' + rrows + '</table></div>' if rrows else '<p>None.</p>'}
<h2>Baseline</h2>{btxt}
<h2>Luck adjustment</h2><p>Sharpe {_fmt(d.get('sharpe_ann'))} on {d.get('days')} days; the best of {d.get('trials')} tries would reach {_fmt(d.get('sharpe_expected_max_ann'))} by luck alone; probability the true Sharpe is above that: {_fmt(d.get('dsr'), 3).lstrip('+')}.</p>
<h2>Governance</h2><p>Spec registered {html.escape(str(g.get('spec_registered')))} (registry line {g.get('spec_registry_line')}); earlier results on pass windows: {len(g.get('prior_results') or [])}; vault releases used: {len(g.get('vault_releases') or [])}.</p>
<h2>Alarms</h2><ul>{alarms}</ul>
</div></div><script>{JS}</script></body></html>"""
    p = os.path.join(out, "report.html")
    with open(p, "w") as f:
        f.write(page)
    return {"report": p}


# ------------------------------------------------------------------------------------------------ price and trades chart
def _finite(o):
    """NaN and infinity become null: the chart's data must be valid JSON."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _trips(fills: pd.DataFrame) -> tuple[list, list | None]:
    """Round trips of one instrument from its fills: a trip opens when the position leaves zero and closes when it
    returns to zero (or changes side). Entry and exit prices are volume-weighted over the fills that added to and took
    from the position (a staggered or scaled position enters and leaves over several fills). Rows: [t_open, entry
    price, t_close, exit price, price move % in the trip's direction, side]. Also returns the still-open entry
    [t_open, entry price so far], if any."""
    pos, out = 0.0, []
    t0 = None; inq = inv = outq = outv = 0.0
    for t, q, px in zip(fills["time"], fills["qty"], fills["price"]):
        t, q, px = int(t), float(q), float(px)
        new = pos + q
        if abs(new) < 1e-9:
            new = 0.0
        if pos != 0.0 and (new == 0.0 or new * pos < 0 or abs(new) < abs(pos)):     # takes from the position
            x = abs(pos) if (new == 0.0 or new * pos < 0) else abs(pos) - abs(new)
            outq += x; outv += x * px
        if pos != 0.0 and (new == 0.0 or new * pos < 0):                             # the trip ends
            side = 1.0 if pos > 0 else -1.0; ep, xp = inv / inq, outv / outq
            out.append([t0, ep, t, xp, side * (xp / ep - 1) * 100, side])
            t0 = None; inq = inv = outq = outv = 0.0
        if new != 0.0 and (pos == 0.0 or new * pos < 0 or abs(new) > abs(pos)):
            x = abs(new) if (pos == 0.0 or new * pos < 0) else abs(new) - abs(pos)     # adds to the position (or opens it)
            if t0 is None:
                t0 = t
            inq += x; inv += x * px
        pos = new
    return out, ([t0, inv / inq] if t0 is not None and inq > 0 else None)


def render_chart(run_dir: str, store, baseline_dir: str | None = None, avg_bars: list | None = None) -> dict:
    """For a run that traded one instrument: report/chart.html (price, moving averages named in the strategy's rule,
    every trade, cumulative P&L; one self-contained file, no network needed for the data), trades.csv (round trips),
    fills.csv and bars.csv (per bar: price, position, P&L). baseline_dir: another run over the same bars to draw as the
    comparison line. avg_bars: moving-average lengths to draw; default: every mean(field('close'), N) in the strategy."""
    import re, socket
    from .data import panel as P
    man = json.load(open(os.path.join(run_dir, "manifest.json"))); res = json.load(open(os.path.join(run_dir, "result.json")))
    led = {k: pq.read_table(os.path.join(run_dir, "ledger", f"{k}.parquet")).to_pandas() for k in ("bars", "fills", "positions")}
    traded = sorted(set(led["fills"]["instrument"]) | set(led["positions"]["instrument"]))
    if len(traded) != 1:
        return {"chart": None, "reason": f"the run traded {len(traded)} instruments; the price-and-trades chart is for single-instrument runs"}
    ins = traded[0]; s = man["inputs"]["strategy"]; ds = man["inputs"]["data"]
    pn = P.build(store, ds); close = pn["close"][:, list(pn.instruments).index(ins)]
    b = led["bars"]; b = b[b["phase"] == "measure"].reset_index(drop=True)
    bar_ns = int(pn.times[1] - pn.times[0]); bpd = 86400 * 10**9 // bar_ns
    allf = led["fills"]; allf = allf[allf["qty"].abs() > 1e-9]
    trips, still = _trips(allf)                               # from the first fill of the run, so a position carried into the window keeps its side
    trips = [r for r in trips if r[2] >= b["time"].iloc[0] - bar_ns]
    f = allf[allf["time"] >= b["time"].iloc[0] - bar_ns].reset_index(drop=True)
    ix = np.searchsorted(pn.times, b["time"].to_numpy())
    pos = led["positions"]; held = pd.Series(pos["weight"].to_numpy(), index=pos["time"].to_numpy()).reindex(b["time"].to_numpy()).fillna(0.0).to_numpy()
    rule = " ".join(x for x in (s["signal"].get("expr"), s["portfolio"].get("when")) if x)
    if avg_bars is None:
        avg_bars = sorted({int(n) for n in re.findall(r"mean\(\s*field\(\s*'close'\s*\)\s*,\s*(\d+)", rule)})
    span = lambda n: f"{n // bpd}-day" if n % bpd == 0 else f"{n}-bar"
    avgs = [{"bars": n, "label": f"{span(n)} average", "short": span(n),
             "v": [None if not np.isfinite(v) else float(f"{v:.6g}") for v in pd.Series(close).rolling(n).mean().to_numpy()[ix]]} for n in sorted(avg_bars)]
    keys = ("net", "sharpe", "maxdd", "cost", "funding", "gross", "gross_exposure", "worst_day", "years")
    hold = hm = base_id = base_label = None
    if baseline_dir:
        bm = json.load(open(os.path.join(baseline_dir, "manifest.json"))); br = json.load(open(os.path.join(baseline_dir, "result.json")))
        hb = pq.read_table(os.path.join(baseline_dir, "ledger", "bars.parquet")).to_pandas(); hb = hb[hb["phase"] == "measure"]
        if list(hb["time"]) != list(b["time"]):
            raise ValueError("the baseline run covers different bars; run it with the same data spec, --from and --to")
        hold = np.round(np.cumsum(hb["net"].to_numpy()) * 100, 2).tolist(); hm = {k: round(float(br["metrics"][k]), 2) for k in keys}
        base_id = br["run_id"]; base_label = (bm["inputs"]["strategy"].get("name") or "Baseline").split(":")[0].replace(ins.split(":")[-1].replace("USDT", ""), "").strip().capitalize() or "Baseline"
    sec = lambda t: int(t // 10**9); day = lambda t: str(np.datetime64(int(t), "ns"))[:10]
    name = s.get("name") or "Backtest"; sym = ins.split(":")[-1]
    data = {"title": name.split(":")[0], "subtitle": f"{name}. {ins}, {pn.bar} bars, {day(b['time'].iloc[0])} to {day(b['time'].iloc[-1])}, "
            f"{man['inputs']['execution'].get('name', 'execution')} costs, actual funding.", "rule": rule or None,
            "instrument": sym[:-4] if sym.endswith("USDT") else sym, "quote": "USD", "run_id": res["run_id"], "baseline_run_id": base_id, "base_label": base_label,
            "host": socket.gethostname(), "commit": man["code"]["commit"], "dev": bool(res.get("dev")), "snapshot": man["snapshot"]["id"],
            "t": [sec(t) for t in b["time"]], "price": [float(f"{v:.6g}") if np.isfinite(v) else None for v in close[ix]], "avgs": avgs,
            "pnl": np.round(np.cumsum(b["net"].to_numpy()) * 100, 2).tolist(), "hold": hold, "pos": np.round(held, 4).tolist(),
            "fills": [[sec(t), float(f"{px:.6g}"), 1 if q > 0 else -1] for t, q, px in zip(f["time"], f["qty"], f["price"]) if np.isfinite(px)],
            "trips": [[sec(r[0]), float(f"{r[1]:.6g}"), sec(r[2]), float(f"{r[3]:.6g}"), round(r[4], 2)] for r in trips],
            "open": [sec(still[0]), still[1]] if still else None,
            "metrics": {"trend": {k: round(float(res["metrics"][k]), 2) for k in keys}, "hold": hm}}
    out = os.path.join(run_dir, "report"); os.makedirs(out, exist_ok=True)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "chart.html")).read()
    page = tpl.replace("__TITLE__", html.escape(data["title"])).replace("__DATA__", json.dumps(_finite(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/"))
    with open(os.path.join(out, "chart.html"), "w") as fh:
        fh.write(page)
    ts = lambda t: pd.to_datetime(t, unit="ns").strftime("%Y-%m-%d %H:%M")
    tsv = lambda v: pd.to_datetime(v.to_numpy(), unit="ns").strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([{"opened": ts(r[0]), "price_open": r[1], "closed": ts(r[2]), "price_close": r[3], "side": "long" if r[5] > 0 else "short",
                   "days_held": round((r[2] - r[0]) / 86400e9, 2), "price_move_pct": round(r[4], 3)} for r in trips]).to_csv(os.path.join(out, "trades.csv"), index=False)
    f.assign(time=tsv(f["time"])).to_csv(os.path.join(out, "fills.csv"), index=False)
    bars = pd.DataFrame({"time": tsv(b["time"]), "price": close[ix], "position": held, "net": b["net"], "gross": b["gross"], "fees": b["fees"], "slippage": b["slippage"],
                         "funding": b["funding"], "cum_net_pct": np.cumsum(b["net"].to_numpy()) * 100})
    for a_ in avgs:
        bars[f"avg_{a_['bars']}"] = a_["v"]
    bars.to_csv(os.path.join(out, "bars.csv"), index=False)
    return {"chart": os.path.join(out, "chart.html"), "files": ["chart.html", "trades.csv", "fills.csv", "bars.csv"], "trades": len(trips), "instrument": ins}
