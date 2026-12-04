"""What a model may read from the knowledge base. A View is a list of visible windows (venue, from, to); a result is
shown only when every venue it read lies inside a visible window for its whole measured span, a validation only when
all its windows do, an insight only when its scope does. A View refuses visible windows that overlap the windows that
will judge the reader (its confirmation windows and the holdout), so results from those can never reach its prompts.

When a later holdout is opened and the next generation is judged on newer data, the older confirmation windows can
be made visible for that generation: the rule is about overlap with the reader's own judging windows, not about age."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from bt import registry as R, api
from bt.util import to_ns
from .store import KB, DAY

BIG = 2**62


def _win(w: dict) -> dict:
    t0 = w["t0"] if "t0" in w else to_ns(w["from"])
    t1 = w.get("t1") if "t0" in w else (to_ns(w["to"]) if w.get("to") else None)
    return {"venue": w["venue"], "t0": int(t0), "t1": None if t1 is None else int(t1)}


def windows_for(cfg: dict, others=()) -> tuple[list[dict], list[dict]]:
    """(visible, judging) windows of a pilot config: visible = kb.visible if given, else the development window;
    judging = the validation windows (shown to the proposers only as passed or not), the holdout windows and the vault's
    holdout start, on every venue their data reads. others: the campaign's other timeframes' configs, whose judging
    windows judge this reader too (every member sees every timeframe's development results)."""
    vis = None
    judge = []
    for c in (cfg, *others):
        ds = c["data"]
        exp = lambda w: [{"venue": v, "from": w["from"], "to": w.get("to")} for v in api.venues(ds[w["data"]])]
        if vis is None:
            vis = (c.get("kb") or {}).get("visible") or exp(c["dev"])
        judge += [x for w in c["validation"]["windows"] for x in exp(w)] + [x for w in c["holdout"]["windows"] for x in exp(w)]
        last = c["holdout"]["windows"] or c["validation"]["windows"]           # without a holdout, the validation windows judge
        venues = sorted({x["venue"] for w in last for x in exp(w)})
        start = min(last, key=lambda w: to_ns(w["from"]))["from"]
        judge += [{"venue": v, "from": start, "to": None} for v in venues]
    return vis, judge


class View:
    def __init__(self, kb: KB, visible: list[dict], judge: list[dict] = (), sources=("research",), include_tests: bool = False, exclude_campaigns=(),
                 bar: str | None = None):
        """bar: show only strategies on this bar (a 1-minute search reads 1-minute results, a 4-hour one 4-hour results)."""
        self.kb, self.sources, self.include_tests, self.exclude = kb, tuple(sources), include_tests, set(exclude_campaigns)
        self.bar_configs = None
        if bar:
            st = kb.q("SELECT config, strategy FROM strategies")
            self.bar_configs = {c for c, s in zip(st["config"], st["strategy"]) if (json.loads(s) if s else {}).get("bar") == bar}
        self.visible = [_win(w) for w in visible]
        self.judge = [_win(x) for x in judge]
        if any(v["t1"] is None for v in self.visible):
            raise ValueError("a visible window needs an end: an open one would include the holdout")
        for v in self.visible:
            for j in (_win(x) for x in judge):
                if v["venue"] == j["venue"] and v["t0"] < (j["t1"] or BIG) and j["t0"] < v["t1"]:
                    raise ValueError(f"visible window {v['venue']} {pd.Timestamp(v['t0'], tz='UTC')} .. {pd.Timestamp(v['t1'], tz='UTC')} overlaps a window "
                                     f"that judges the reader ({j['venue']} from {pd.Timestamp(j['t0'], tz='UTC')}): its results would leak into the search")

    def ok(self, venues: str, t0, t1) -> bool:
        if t0 is None or t1 is None or (isinstance(t1, float) and not np.isfinite(t1)):
            return False
        return all(any(v["venue"] == ven and v["t0"] <= t0 and t1 <= v["t1"] for v in self.visible) for ven in str(venues).split(","))

    def scope(self) -> list[dict]:
        return [dict(v) for v in self.visible]

    # ---------------------------------------------------------------- tables
    def results(self, kinds=("run", "validate_window")) -> pd.DataFrame:
        df = self.kb.q(f"SELECT * FROM results WHERE source IN ({','.join('?' * len(self.sources))}) AND kind IN ({','.join('?' * len(kinds))})"
                       + ("" if self.include_tests else " AND is_test=0"), (*self.sources, *kinds))
        if self.exclude:
            df = df[~df["campaign"].isin(self.exclude)]
        if self.bar_configs is not None:
            df = df[df["config"].isin(self.bar_configs)]
        return df[[self.ok(v, a, b) for v, a, b in zip(df["venues"], df["t0"], df["t1"])]] if len(df) else df

    def validations(self) -> pd.DataFrame:
        df = self.kb.q(f"SELECT * FROM validations WHERE source IN ({','.join('?' * len(self.sources))})" + ("" if self.include_tests else " AND is_test=0"),
                       self.sources)
        if len(df) and self.exclude:
            df = df[~df["campaign"].isin(self.exclude)]
        if len(df) and self.bar_configs is not None:
            df = df[df["config"].isin(self.bar_configs)]
        keep = [bool(ws) and all(self.ok(",".join(w["venues"]), w["t0"], w["t1"]) for w in ws) for ws in (json.loads(x) for x in df["windows"])] if len(df) else []
        return df[keep] if len(df) else df

    def insights(self) -> pd.DataFrame:
        df = self.kb.q("SELECT * FROM insights ORDER BY id DESC")
        keep = [bool(sc) and all(self.ok(w["venue"], w["t0"], w["t1"]) for w in sc) for sc in (json.loads(x) for x in df["scope"])] if len(df) else []
        return df[keep] if len(df) else df

    def daily(self, ids) -> pd.DataFrame:
        ids = [int(i) for i in ids]
        if not ids:
            return pd.DataFrame()
        d = self.kb.q(f"SELECT result_id, day, net FROM daily WHERE result_id IN ({','.join('?' * len(ids))})", ids)
        return d.pivot(index="day", columns="result_id", values="net").sort_index() if len(d) else pd.DataFrame()

    def main_window(self, res: pd.DataFrame) -> pd.DataFrame:
        """Results on the most common measured window (the development window), one per configuration (the latest).
        Windows that end on the same day on the same venues count as one: model strategies start later (when their
        first training period ends) but belong to the same period."""
        if res.empty:
            return res
        ven = res["venues"].map(lambda v: ",".join(sorted(str(v).split(","))))
        vend = max((w["t1"] or 0) for w in self.visible) // DAY               # windows that end where the visible window ends (within a day)
        vv = ",".join(sorted({w["venue"] for w in self.visible}))
        near = (ven == vv) & ((res["t1"] // DAY - vend).abs() <= 1)
        if near.any():
            m = res[near]
        else:
            key = ven + "|" + (res["t1"] // DAY).astype(str)
            m = res[key == key.mode()[0]]
        # one per configuration: its longest run (then the latest); a run much shorter than the visible window (a tail
        # sub-window that ends on the same day) does not stand for the development window
        span = max((w["t1"] or 0) - w["t0"] for w in self.visible)
        m = m[(m["t1"] - m["t0"]) >= span / 2] if near.any() else m
        return m.sort_values(["t0", "id"], ascending=[True, False]).drop_duplicates("config", keep="first").sort_values("id")

    def judged_configs(self) -> set:
        """Configurations already judged: validated, or run on a window that judges this reader (an audit). Governance
        information: it marks ideas that cannot be sent again; how they did is never shown."""
        v = self.kb.q(f"SELECT config FROM validations WHERE source IN ({','.join('?' * len(self.sources))}) AND is_test=0", self.sources)
        out = set(v["config"].dropna())
        r = self.kb.q(f"SELECT config, venues, t0, t1 FROM results WHERE source IN ({','.join('?' * len(self.sources))}) AND is_test=0", self.sources)
        for c, vs, a, b in zip(r["config"], r["venues"], r["t0"], r["t1"]):
            if c is None or a is None:
                continue
            b = b if b is not None and np.isfinite(b) else BIG
            if any(j["venue"] in str(vs).split(",") and a < (j["t1"] or BIG) and j["t0"] < b for j in self.judge):
                out.add(c)
        return out

    def table(self, corr: float = 0.7) -> tuple[pd.DataFrame, list[list[str]]]:
        """Every configuration on the main visible window with its description, proposer and idea; ideas as lists of
        configs, best first (each idea's first member is its best strategy; no chaining)."""
        m = self.main_window(self.results())
        if m.empty:
            return m, []
        st = self.kb.q("SELECT * FROM strategies"); pr = self.kb.q("SELECT config, campaign AS p_campaign, n, proposer, model, hypothesis FROM proposals ORDER BY campaign, n")
        pr = pr.dropna(subset=["config"]); pr = pr[pr["p_campaign"].isin(set(m["campaign"]))].drop_duplicates("config")   # not a baseline's proposal
        t = m.merge(st[["config", "name", "signal", "features", "book", "portfolio", "hold_bars"]], on="config", how="left").merge(pr, on="config", how="left")
        t = t.sort_values("sharpe", ascending=False).reset_index(drop=True)
        D = self.daily(t["id"]); D.columns = [t.set_index("id").loc[c, "config"] for c in D.columns] if len(D.columns) else D.columns
        ideas: list[list[str]] = []
        with np.errstate(invalid="ignore", divide="ignore"):
            for c in t["config"]:
                for g in ideas:
                    if c in D and g[0] in D:
                        r = D[c].corr(D[g[0]], min_periods=30)
                        if np.isfinite(r) and r >= corr:
                            g.append(c); break
                else:
                    ideas.append([c])
        t["idea"] = t["config"].map({c: i + 1 for i, g in enumerate(ideas) for c in g})
        t["judged"] = t["config"].isin(self.judged_configs())          # that it was judged, never how: an idea is judged once
        t.attrs["daily"] = D
        return t, ideas

    # ---------------------------------------------------------------- the digest models read
    def digest(self, chars: int = 12000, corr: float = 0.7, top: int = 12, worst: int = 6, insights: int = 5) -> str:
        t, ideas = self.table(corr)
        span = "; ".join(f"{v['venue']} {pd.Timestamp(v['t0'], tz='UTC'):%Y-%m-%d} .. {pd.Timestamp(v['t1'], tz='UTC'):%Y-%m-%d}" for v in self.visible)
        if t.empty:
            return f"KNOWLEDGE BASE ({span}): no strategies recorded on this period yet."
        D = t.attrs["daily"]; by = t.set_index("config")
        camps = t["campaign"].value_counts()
        who = t["model"].fillna(t["proposer"]).fillna("other").value_counts()
        L = [f"KNOWLEDGE BASE: every strategy tried so far on the development period ({span}), all earlier campaigns. Results on later",
             "periods are never included here.",
             f"{len(t)} strategies in {len(ideas)} ideas (an idea = strategies whose daily returns correlate {corr} or more with its best one); "
             f"campaigns: {', '.join(f'{k} {v}' for k, v in camps.items())}; proposers: {', '.join(f'{k} {v}' for k, v in who.items())}.",
             f"Share with positive net: {(t['net'] > 0).mean():.0%}; median Sharpe {t['sharpe'].median():.2f}; Sharpe >= 1: {(t['sharpe'] >= 1).sum()}.", ""]

        def years(c):
            if c not in D:
                return ""
            x = D[c].dropna(); yr = pd.to_datetime(x.index.to_numpy() * DAY, utc=True).year
            return " ".join(f"{str(y)[2:]}:{v:+.0f}" for y, v in (x.groupby(yr).sum() / x.groupby(yr).count() * 365 * 100).items())

        def idea_line(i, g, full=True):
            b = by.loc[g[0]]; sh = by.loc[g, "sharpe"]
            head = (f"{i}. Sharpe {b['sharpe']:.2f}, net {b['net']:.1f}%/yr, maxDD {b['maxdd']:.0f}%, cost {b['cost']:.1f}, funding {b['funding']:.1f}, "
                    f"turnover {b['turn_day']:.2f}/day; by year {years(g[0])}; {len(g)} strateg{'y' if len(g) == 1 else 'ies'}"
                    + (f" (median Sharpe {sh.median():.2f})" if len(g) > 1 else "")
                    + (" (ALREADY JUDGED: variants of this idea cannot be sent again)" if by.loc[g, "judged"].any() else ""))
            src = f"{b['p_campaign']} #{int(b['n'])}" if pd.notna(b.get("n")) else str(b["campaign"])
            out = [head, f"   signal: {str(b['signal'])[:260]}", f"   book: {b['book']} | from {src}"]
            if full and isinstance(b.get("hypothesis"), str) and b["hypothesis"]:
                out.append(f"   hypothesis: {b['hypothesis'][:240]}")
            if full and isinstance(b.get("top_instrument_share"), float) and b["top_instrument_share"] > 0.3:
                out.append(f"   one coin made {b['top_instrument_share']:.0%} of the profit")
            return out

        L.append(f"BEST IDEAS (best strategy of each; development results):")
        for i, g in enumerate(ideas[:top], 1):
            L += idea_line(i, g)
        if len(ideas) > top:
            L += ["", "WORST IDEAS (what did not work):"]
            for i, g in list(enumerate(ideas, 1))[-worst:]:
                L += idea_line(i, g, full=False)
        # features and books
        f = t.assign(feature=t["features"].fillna("").str.split(",")).explode("feature")
        f = f[f["feature"] != ""]
        if len(f):
            g = f.groupby("feature").agg(count=("sharpe", "size"), med=("sharpe", "median"), best=("sharpe", "max"), pos=("net", lambda x: (x > 0).mean()))
            g = g[g["count"] >= 3].sort_values("med", ascending=False)
            if len(g):
                L += ["", "BY FEATURE (strategies using it: count, median Sharpe, best Sharpe, share with positive net):",
                      "; ".join(f"{k} {int(r['count'])}, {r['med']:.2f}, {r['best']:.2f}, {r['pos']:.0%}" for k, r in g.iterrows())]
        hb = pd.cut(t["hold_bars"].fillna(1), [0, 3, 12, 42, 10**6], labels=["1-3", "4-12", "13-42", ">42"])
        tb = pd.cut(t["turn_day"].fillna(0), [-1, 0.3, 1, 10**6], labels=["<=0.3", "0.3-1", ">1"])
        L += ["", "BY BOOK: " + "; ".join(f"{k} {len(x)}: median Sharpe {x['sharpe'].median():.2f}" for k, x in t.groupby("portfolio")),
              "BY HOLDING (bars): " + "; ".join(f"{k} {len(x)}: median Sharpe {x['sharpe'].median():.2f}" for k, x in t.groupby(hb, observed=True)),
              "BY TURNOVER (per day): " + "; ".join(f"{k} {len(x)}: median net {x['net'].median():.1f}%/yr, median cost {x['cost'].median():.1f}"
                                                   for k, x in t.groupby(tb, observed=True))]
        from pilot.catalog import HIDDEN
        from bt.features import FEATURES
        used = f["feature"].value_counts() if len(f) else pd.Series(dtype=int)
        rare = sorted(k for k in FEATURES if k not in HIDDEN and used.get(k, 0) < 2)
        if rare:
            L += ["", "RARELY OR NEVER USED FEATURES: " + ", ".join(rare)]
        ins = self.insights().head(insights)
        if len(ins):
            L += ["", "ANALYST NOTES (from earlier reviews of this knowledge base):"]
            for _, r in ins.iterrows():
                L += [f"[{r['created'][:10]}, {r['author']}]", r["text"]]
        out = "\n".join(L)
        if len(out) > chars and top > 3:                                     # shorten the idea lists to fit
            return self.digest(chars, corr, top - 2, max(2, worst - 1), insights)
        return out[:chars]

    # ---------------------------------------------------------------- governance side (never shown as results)
    def prior(self, window: list[dict], *more: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Development daily returns of visible strategies from earlier campaigns measured on `window` (or on any of
        `more`: model strategies start their development later), with each one's family, label and whether it was
        already judged (governance information: it decides whether a new strategy of the same idea is sent to
        confirmation, and is never shown as a result)."""
        res = self.results(kinds=("run", "validate_window"))
        if res.empty:
            return pd.DataFrame(), pd.DataFrame()
        ws = [[_win(x) for x in w] for w in (window, *more)]
        res = res[[any(R.same_windows([{"venue": v, "t0": a, "t1": b} for v in str(vs).split(",")], w) for w in ws)
                   for vs, a, b in zip(res["venues"], res["t0"], res["t1"])]]
        res = res.sort_values("id").drop_duplicates("config", keep="last")
        if res.empty:
            return pd.DataFrame(), pd.DataFrame()
        D = self.daily(res["id"]); ix = res.set_index("id")
        D.columns = [ix.loc[c, "config"] for c in D.columns]
        judged = self.judged_configs()
        pr = self.kb.q("SELECT config, campaign, n FROM proposals ORDER BY campaign, n").dropna(subset=["config"])
        pr = pr[pr["campaign"].isin(set(res["campaign"]))].drop_duplicates("config").set_index("config")   # the campaign that recorded it, not a baseline
        st = self.kb.q("SELECT config, name FROM strategies").set_index("config")
        meta = pd.DataFrame({"config": res["config"], "family": res["family"], "campaign": res["campaign"],
                             "label": [f"{pr.loc[c, 'campaign']} #{int(pr.loc[c, 'n'])}" if c in pr.index else f"{cp} '{st.loc[c, 'name'] if c in st.index else c}'"
                                       for c, cp in zip(res["config"], res["campaign"])],
                             "judged": res["config"].isin(judged)}).set_index("config")
        return D, meta
