"""Validation: one strategy file, one scheme, several windows; governance enforced.

bt validate <strategy> --data key=spec.json ... --exec <spec> --scheme <scheme>

  1. windows from the split; the frozen spec is registered (or found) and prior results of the family on the pass
     windows are looked up; vault windows need a release
  2. walk-forward model predictions for model_spec signals (refit schedule from the scheme)
  3. search: every candidate on the search windows (each is a trial); selection rule; the choice is fixed before any
     other window is evaluated
  4. the selected setting on the other windows; robustness variants and the baseline on the primary group
  5. pass rule, deflated Sharpe at the family's trial count, alarms -> verdict
Verdicts: pass (exit 0), fail (1), unfrozen / vault (3). A run from uncommitted code ('dev') cannot pass.
"""
from __future__ import annotations
import copy, uuid, json, os, itertools
import numpy as np, pandas as pd
from ..util import hash_obj, to_ns, BAR_NS
from ..data import panel as P, snapshot as snap, scores as SC
from .. import api, registry as R, metrics as M, execution as EX, strategy as ST, train as TR, labels as LB
from . import splits, rules, stats, governance as GV

DAY = 86400 * 10**9


def _obj(x):
    return json.load(open(x)) if isinstance(x, str) else copy.deepcopy(x)


def apply_overrides(obj: dict, ov: dict) -> dict:
    """Dotted paths into a copy of obj; a value of null removes the key."""
    out = copy.deepcopy(obj)
    for path, val in (ov or {}).items():
        cur, keys = out, path.split(".")
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        if val is None:
            cur.pop(keys[-1], None)
        else:
            cur[keys[-1]] = copy.deepcopy(val)
    return out


def candidates(search: dict) -> list[dict]:
    if "list" in search:
        return [dict(c) for c in search["list"]]
    keys = list(search["grid"]); vals = [search["grid"][k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def daily(bars: pd.DataFrame) -> pd.Series:
    b = bars[bars["phase"] == "measure"] if "phase" in bars else bars
    return b["net"].groupby((b["time"].to_numpy() - 1) // DAY).sum()


def prediction_path(store, s: dict, key: str, refit: dict, datas: dict) -> str:
    """Where the walk-forward predictions of a model_spec strategy on data `key` are cached: a pure function of the
    model spec, universe, refit block, data specs, snapshot contents and training code, so predictions made by a job on
    another machine at the same code are found here (bt.jobs)."""
    ms = s["signal"]["model_spec"]
    snaps = {k: snap.load(store, datas[k]["snapshot"])["content_hash"] for k in {key} | {src["data"] for src in ms["train"]}}
    cache_key = hash_obj({"ms": ms, "universe": s["universe"], "refit": refit, "test": datas[key],
                          "train": {src["data"]: datas[src["data"]] for src in ms["train"]}, "snapshots": snaps, "code": TR.code_fingerprint(),
                          "libs": TR.lib_versions(), "v": 3})[:16]
    return os.path.join(store.root, "cache", "predictions", f"{cache_key}.json")


class Session:
    """Caches panels, contexts and model predictions for one validation."""

    def __init__(self, store, datas: dict, log):
        self.store, self.datas, self.log = store, datas, log
        self.panels, self.ctx, self.preds, self.refits, self.fits = {}, {}, {}, {}, {}

    def panel(self, key):
        if key not in self.panels:
            self.log(f"building panel {key}")
            self.panels[key] = P.build(self.store, self.datas[key])
        return self.panels[key]

    def factor(self, key):
        ds = self.datas[key]
        return ds.get("factor") or api.DEFAULT_FACTOR[ds["venue"]]

    def context(self, key, s):
        from ..features import Context
        pn = self.panel(key); mv = pn.main_view()
        ck = (key, hash_obj(s["universe"]))
        if ck not in self.ctx:
            self.ctx[ck] = Context(mv, ST.build.universe_mask(s, mv), self.factor(key))
        return self.ctx[ck]

    @staticmethod
    def _pk(s, key, refit):
        return (key, hash_obj(s["signal"]["model_spec"]), hash_obj(s["universe"]), hash_obj(refit))

    def _note_refit(self, pk, ms, s, sid, blocks, cached):
        """Every walk-forward fit made in the validation, by data key, with the model spec and universe it was for
        (a search or a universe_sample variant fits again): result.json lists them all under refits_all."""
        row = {"scores_id": sid, "blocks": blocks, "model_spec": hash_obj(ms)[:12], "universe": hash_obj(s["universe"])[:12]}
        if cached:
            row["cached"] = True
        self.fits[pk] = row
        lst = self.refits.setdefault(pk[0], [])
        if not any(r["scores_id"] == sid for r in lst):
            lst.append(row)

    def fit_for(self, s, key, refit):
        """The fit whose predictions the strategy s used on data key (None for strategies without a model_spec)."""
        if s["signal"].get("model_spec") is None or not refit:
            return None
        return self.fits.get(self._pk(s, key, refit))

    def model_signal(self, s, key, refit: dict | None):
        ms = s["signal"].get("model_spec")
        if ms is None:
            return None
        if not refit:
            raise ValueError("a model_spec signal needs a refit block in the scheme")
        pk = self._pk(s, key, refit)
        if pk in self.preds:
            return self.preds[pk]
        TR.check_model(ms)
        if refit.get("embargo") is not None:
            raise ValueError("refit.embargo has no effect: walk-forward refits train only on rows before each block (less refit.purge); remove it")
        lab_h = LB.horizon(ms["label"])
        if refit.get("purge", "auto") != "auto" and int(refit["purge"]) < lab_h + 1:
            raise ValueError(f"refit.purge {refit['purge']} bars is shorter than the label horizon + 1 ({lab_h + 1} bars): training labels would see the test block")
        if not refit.get("seeds", ms.get("seeds", [0, 1, 2])):
            raise ValueError("refit seeds is empty: at least one seed is needed")
        for src in ms["train"]:
            if self.datas[src["data"]]["bar"] != self.datas[key]["bar"]:
                raise ValueError(f"training data {src['data']!r} has {self.datas[src['data']]['bar']} bars and the test data {key!r} "
                                 f"{self.datas[key]['bar']}: the label horizon and the purge are counted in bars, so the bars must match")
        pn = self.panel(key); mv = pn.main_view(); bar_ns = BAR_NS[pn.bar]
        cpath = prediction_path(self.store, s, key, refit, self.datas)
        if os.path.exists(cpath):                             # walk-forward predictions are a pure function of their inputs
            c = json.load(open(cpath)); sc = SC.get(self.store, c["scores_id"])
            self.log(f"walk-forward predictions on {key} from cache ({c['scores_id']})")
            wide = SC.wide(sc, mv.times, mv.instruments)
            self.preds[pk] = wide; self._note_refit(pk, ms, s, c["scores_id"], c["blocks"], True)
            return wide
        cols = TR.columns(ms["features"], 86400 * 10**9 // bar_ns); lab = ms["label"]
        parts = []
        for src in ms["train"]:
            ds = self.datas[src["data"]]
            self.log(f"training rows from {src['data']}")
            parts.append(TR.rows(self.store, ds, src["universe"], cols, lab, src.get("rows_from"), src.get("rows_to"),
                                 ds.get("factor") or api.DEFAULT_FACTOR[ds["venue"]], labels_to=src.get("labels_to")))
        train = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "y", "t", "ins")}
        u = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}
        test = TR.rows(self.store, self.datas[key], u, cols, None, refit["from"], None, self.factor(key), panel=pn)
        every = splits.duration_ns(refit["every"], pn.bar)
        purge = (lab_h + 1) * bar_ns if refit.get("purge", "auto") == "auto" else int(refit["purge"]) * bar_ns
        tw = None if refit.get("train_window", "expanding") == "expanding" else splits.duration_ns(refit["train_window"], pn.bar)
        blk = TR.blocks(to_ns(refit["from"]), int(mv.times[-1]) + bar_ns, every)
        self.log(f"walk-forward refits on {key}: {len(blk)} blocks, train rows {len(train['t'])}, test rows {len(test['t'])}")
        pred, info = TR.walk_forward(self.store, ms, train, test, blk, purge, ms.get("subsample_every_bars"), bar_ns,
                                     tuple(refit.get("seeds", ms.get("seeds", [0, 1, 2]))), ms.get("min_train_rows", 5000), self.log, train_window_ns=tw,
                                     listed=ms.get("train_listed"))
        wide = np.full(mv.shape, np.nan)
        ti = np.searchsorted(mv.times, test["t"]); ii = pd.Categorical(test["ins"], categories=list(mv.instruments)).codes
        ok = np.isfinite(pred)
        wide[ti[ok], ii[ok]] = pred[ok]
        sid = SC.put(self.store, pd.DataFrame({"time": test["t"][ok], "instrument": test["ins"][ok], "score": pred[ok]}))
        self.preds[pk] = wide; self._note_refit(pk, ms, s, sid, info, False)
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        tmp = f"{cpath}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"          # concurrent writers never share a temporary file
        with open(tmp, "w") as f:
            json.dump({"scores_id": sid, "blocks": info}, f)
        os.replace(tmp, cpath)
        return wide


def evaluate(sess: Session, s: dict, ex: dict, w: dict, refit: dict | None) -> dict:
    s = ST.load(apply_overrides(s, {k: v for k, v in w["overrides"].items() if not k.startswith("execution.")}))
    ex = EX.load(apply_overrides(ex, {k[len("execution."):]: v for k, v in w["overrides"].items() if k.startswith("execution.")}))
    key = w["data"]; sig = sess.model_signal(s, key, refit)
    cx = sess.context(key, s)
    if len(w["segments"]) == 1:
        out = api.backtest(s, sess.datas[key], ex, sess.store, w["from"], w["to"], sess.panel(key), signal=sig, cx=cx, _recorded=True)
        out["bars"] = out["ledger"].bars[out["ledger"].bars["phase"] == "measure"]
        return out
    # several segments (k-fold training windows on both sides of the held-out fold): one backtest per segment, each
    # with its own build period, so no position, stop, cool-off or kill-switch state crosses the held-out fold
    parts = [api.backtest(s, sess.datas[key], ex, sess.store, splits.iso(a), splits.iso(z) if z is not None else None, sess.panel(key),
                          signal=sig, cx=cx, _recorded=True) for a, z in w["segments"]]
    out = dict(parts[0])
    b = pd.concat([p["ledger"].bars[p["ledger"].bars["phase"] == "measure"] for p in parts], ignore_index=True)
    out["bars"] = b
    out["factor_ret"] = np.concatenate([p["factor_ret"] for p in parts]); out["alt_ret"] = np.concatenate([p["alt_ret"] for p in parts])
    out["alarms"] = sorted({a for p in parts for a in p["alarms"]})
    out["metrics"] = M.compute(b, sess.panel(key).bar, out["factor_ret"], out["alt_ret"])
    bi = pd.concat([p["ledger"].by_instrument for p in parts], ignore_index=True).groupby("instrument", as_index=False).sum(numeric_only=True)
    out["metrics"].update(M.concentration(bi, b))
    return out


def _mean_metrics(ms: list[dict]) -> dict:
    keys = set().union(*[m.keys() for m in ms]) if ms else set()
    out = {}
    for k in keys:
        v = [m[k] for m in ms if isinstance(m.get(k), (int, float)) and m.get(k) is not None]
        if v:
            out[k] = float(np.mean(v))
    return out


def select(cands: list[dict], scored: list[dict], sel: dict):
    """First candidate (in grid order) with the best value of `maximize` (or lowest `minimize`) among those meeting `where`."""
    where = rules.parse(sel["where"]) if sel.get("where") else None
    goal = sel.get("maximize") or sel.get("minimize"); sign = 1 if "maximize" in sel else -1
    tree = rules.parse(goal); best, bi = None, None
    env = {"windows": {}, "groups": {}}
    for i, m in enumerate(scored):
        try:
            if where is not None and not rules.evaluate(where, env, m):
                continue
            v = rules.evaluate(tree, env, m)
        except rules.RuleError:                                # a candidate without the metric cannot be selected
            continue
        if v is None or not np.isfinite(v):
            continue
        if best is None or sign * v > sign * best:
            best, bi = v, i
    return (cands[bi], bi) if bi is not None else (None, None)


def pool_daily(series: list) -> np.ndarray:
    """Daily returns of several windows as one sample for the deflated Sharpe: windows on different days are joined,
    and on a day that several windows share (another venue over the same period) their returns are averaged, so a
    calendar day is one observation, never two."""
    series = [x for x in series if len(x)]
    if not series:
        return np.array([])
    return pd.concat(series, axis=1).mean(axis=1, skipna=True).sort_index().to_numpy()


def model_data_windows(s: dict, datas: dict, keys) -> list[dict]:
    """For a model_spec strategy, the whole span of every data spec its walk-forward reads (training sources, and the
    test data, whose refit blocks run to the end of its panel), so a holdout inside them is caught by the vault check
    like a measured window. Empty for other strategies."""
    ms = (s.get("signal") or {}).get("model_spec")
    if not ms:
        return []
    ks = set(keys) | {src["data"] for src in ms.get("train") or [] if src.get("data") in datas}
    return [{"venue": v, "t0": to_ns(datas[k]["from"]), "t1": to_ns(datas[k]["to"]) if datas[k].get("to") else None, "bar": datas[k].get("bar")}
            for k in sorted(ks) for v in api.venues(datas[k])]


def ref_windows(sch: dict, datas: dict, bar: str) -> list[dict]:
    """The windows whose trials are comparable with a validation under this scheme: the search windows (where the
    choice among trials is made), or the pass windows when there is no search or the search runs per step; one entry
    per venue each window's data reads."""
    windows, groups, primary = splits.make(sch["split"], bar)
    search = sch.get("search")
    per_step = bool(search) and search["on"] == "trains" and any(g.startswith("step_") for w in windows for g in w["groups"])
    names = set(groups.get(search["on"], [])) if search and not per_step else set(groups.get(primary, []))
    end = lambda w: w["t1"] if w["t1"] is not None else (to_ns(datas[w["data"]]["to"]) if datas[w["data"]].get("to") else None)   # never the clock
    return [{"venue": v, "t0": w["t0"], "t1": end(w), "bar": datas[w["data"]].get("bar")} for w in windows if w["name"] in names for v in api.venues(datas[w["data"]])]


def trial_sharpes(reg, campaign: str | None, fams, ref: list[dict]) -> tuple[list[float], str, int]:
    """Daily Sharpes for the spread of Sharpes across trials, from comparable trials only: tried on the same windows
    (ref_windows) in the same campaign, else in the same family; test runs left out. Sharpes measured on other periods
    or venues, or from test runs, are not draws of the same statistic. With fewer than two, the deflated Sharpe uses
    the null variance 1/T. The trial count itself still comes from the whole registry. Returns (Sharpes, the pool they
    came from, how many comparable trials of that pool were left out as test runs) so a result shows any exclusion."""
    for src, kw in (("campaign", {"campaign": campaign}), ("family", {"families": fams})):
        if src == "campaign" and campaign is None:
            continue
        sh = reg.trial_sharpes(ref, **kw)
        if len(sh) >= 2:
            return sh, src, len(reg.trial_sharpes(ref, include_tests=True, **kw)) - len(sh)
    return [], "null", 0


def holdout_judgements(runs: str, windows: list[dict]) -> int:
    """How many times the holdout these windows touch has been looked at: distinct runs and validations that consumed a
    release of any vault reservation the windows overlap (all timeframes and venues together; this validation included
    once its first result is recorded). At least 1."""
    v = GV.Vault(runs).list(); ids = {r["id"] for r in GV.Vault(runs).touches(windows)}
    return max(1, len({x["used_by"] for x in v["releases"] if x["vault_id"] in ids and x["used_by"] is not None}))


def load_scheme(x) -> dict:
    s = _obj(x)
    from ..schemas import validate as vs
    vs(s, "validation")
    rules.parse(s["pass"])
    if s.get("search"):
        sel = s["search"].get("select", {})
        if not (sel.get("maximize") or sel.get("minimize")):
            raise ValueError("search.select needs maximize or minimize")
    return s


def validate(strategy, data: dict, execution, scheme, store, runs: str = "runs", log=None, campaign: str = "default", session=None,
             planned_trials: int | None = None, also_families=None) -> dict:
    """campaign: trials are also counted across every strategy validated under this name (default: one campaign per
    runs directory), and the deflated Sharpe uses the larger of the family and campaign counts.
    planned_trials: the number of strategies the search will try in all. The deflated Sharpe never uses fewer, so the
    first strategies of a batch are judged against the whole batch, not against the few tried so far.
    session: a Session shared by several validations of the same data (panels and features are built once).
    also_families: family ids of other strategies judged to be the same idea (e.g. highly correlated returns); their
    trials count as this family's and their results on pass windows make the spec unfrozen, like the family's own."""
    log = log or (lambda m: None)
    base = ST.load(_obj(strategy)); ex = EX.load(_obj(execution)); sch = load_scheme(scheme)
    if sch.get("baseline"):                                  # baseline files are part of the spec: hashed by content, not by path
        sch = dict(sch, baseline={k: (_obj(v) if k in ("strategy", "execution") else v) for k, v in sch["baseline"].items()})
    datas = {k: _obj(v) for k, v in data.items()}
    from ..schemas import validate as vs
    for k, d in datas.items():
        vs(d, "data")
    windows, groups, primary = splits.make(sch["split"], base["bar"])
    for w in windows:
        if w["data"] not in datas:
            raise ValueError(f"window {w['name']} uses data {w['data']!r}, which was not given (--data {w['data']}=spec.json)")
        w["venue"] = datas[w["data"]]["venue"]
    if sch["split"]["type"] == "purged_kfold":              # a training segment after a fold builds its book before it starts
        emb = splits.duration_ns(sch["split"].get("embargo", "0d"), base["bar"])
        cs = candidates(sch["search"]) if sch.get("search") else [{}]
        need = max(api.to_ns("2000-01-01") - api.build_start(apply_overrides(base, c), ex, api.to_ns("2000-01-01")) for c in cs)
        if emb < need:
            raise ValueError(f"purged_kfold: embargo {sch['split'].get('embargo', '0d')} is shorter than the {need // BAR_NS[base['bar']]} bars a training "
                             "segment builds its book over (hold_bars + delay + 1): that segment would trade on the held-out fold")
    if sch["split"]["type"] == "dev_confirm":                # the development window may not overlap a confirmation window on a venue
        for a in windows:
            for b in windows:
                if "dev" in a["groups"] and "confirm" in b["groups"] and set(api.venues(datas[a["data"]])) & set(api.venues(datas[b["data"]])) \
                        and a["t0"] < (b["t1"] or float("inf")) and b["t0"] < (a["t1"] or float("inf")):
                    raise ValueError(f"window {a['name']} overlaps confirmation window {b['name']} on the same venue")
    search = sch.get("search"); on = search["on"] if search else None
    if search and on not in groups:
        raise ValueError(f"search.on {on!r} is not a window group of this split ({sorted(groups)})")
    search_names = set(groups.get(on, [])) if search else set()
    if search and (on in ("windows", primary) or search_names & set(groups.get(primary, []))):
        raise ValueError(f"search.on {on!r} would select on the windows the pass rule judges ({primary}); search on the development or training windows")
    pass_windows = [w for w in windows if w["name"] not in search_names]
    if not pass_windows:
        raise ValueError("every window is searched on: nothing is left for the pass rule")
    reg = R.Registry(runs); code = R.code_state()
    cands = candidates(search) if search else [{}]
    # family: the base strategy with the searched paths left out; every recorded line also lists the family the
    # evaluated strategy has on its own (a plain bt run of it), and prior results and trials match any of them, with
    # the ids older registry lines used (family_ids), so earlier peeks are not missed
    popped = apply_overrides(base, {p: None for p in (search.get("grid") or {}) or {}}) if search else base
    fam = R.family_id(popped)
    fams = R.family_ids(popped) | R.family_ids(base) | {f for c in cands for f in R.family_ids(apply_overrides(base, c))} | set(also_families or ())
    for w in windows:                                         # a window's own strategy overrides evaluate another strategy there
        ov = {k: v for k, v in (w.get("overrides") or {}).items() if not k.startswith("execution.")}
        if ov:
            fams |= {f for c in cands for f in R.family_ids(apply_overrides(apply_overrides(base, c), ov))}
    snaps = {k: snap.load(store, d["snapshot"])["content_hash"] for k, d in datas.items()}
    hashes = {"strategy": hash_obj(base), "execution": hash_obj(ex), "scheme": hash_obj(sch), "data": {k: hash_obj(d) for k, d in datas.items()}}
    spec_id = hash_obj(hashes)[:16]
    vid = hash_obj({"spec": spec_id, "snapshots": snaps, "commit": code["commit"]})[:16]
    reasons, verdict = [], None
    lines = reg.lines()
    wend = lambda w: w["t1"] if w["t1"] is not None else (to_ns(datas[w["data"]]["to"]) if datas[w["data"]].get("to") else None)   # never the clock
    xw = lambda ws: [dict(w, venue=v, t1=wend(w)) for w in ws for v in api.venues(datas[w["data"]])]     # every venue a window's data reads
    variants = [apply_overrides(base, c) for c in cands]               # every strategy this validation may evaluate
    variants += [apply_overrides(v, {k: x for k, x in (w.get("overrides") or {}).items() if not k.startswith("execution.")})
                 for v in list(variants) for w in windows if w.get("overrides")]
    if sch.get("baseline"):
        variants.append(sch["baseline"]["strategy"])
    span = lambda d: api.vault_windows(datas[d], *api.read_span(datas[d]))
    vw = [x for d in sorted({w["data"] for w in windows}) for x in span(d)]      # what the panels read
    vw += [x for v in variants for x in model_data_windows(v, datas, [w["data"] for w in windows])]
    try:
        releases = GV.Vault(runs).check(vw, consume_for=None)        # spent by the first result recorded on reserved data
    except GV.GovernanceError as e:
        reg.append({"run_id": vid, "family": fam, "kind": "validate", "status": "refused", "trial": False, "detail": str(e)})
        return {"run_id": vid, "verdict": "refused", "exit_code": 3, "reasons": [str(e)]}
    if session is not None and session.datas != datas:
        raise ValueError("a shared session must use the same data specs")
    frozen = GV.FrozenSpecs(runs).register(spec_id, fam, hashes)      # frozen only once the checks let it run
    judged_w = [w for w in pass_windows if w["name"] in set(groups.get(primary, []))] or pass_windows   # what the pass rule judges,
    prior = GV.prior_results(lines, fams, frozen["registry_line"], xw(judged_w))      # not a development window one may look at
    sess = session or Session(store, datas, log); refit = sch.get("refit")
    wres, cand_out, selected, main_fits = {}, [], {}, {}

    consumed = []

    def record(s, exs, ws, ms, trial, kind, family=None):
        reads = [x for d in sorted({w["data"] for w in ws}) for x in span(d)]
        reads += model_data_windows(s, datas, [w["data"] for w in ws])           # a model trained on reserved data read it too
        if releases and not consumed and (GV.Vault(runs).touches(reads) or kind == "validate_eval"):   # a result after reading reserved data: spent
            consumed.append(GV.Vault(runs).check(vw, consume_for=vid))
        f0 = family or fam
        reg.append({"run_id": vid, "family": f0, "families": sorted({f0, R.family_id(s)}), "config": R.config_id(s, exs), "kind": kind, "status": "ok",
                    "trial": trial, "campaign": campaign, "dev": code["dev"], "sharpe_daily": ms.get("sharpe_daily"), "net": ms.get("net"), "strategy": s.get("name"),
                    "windows": [{"venue": w["venue"], "t0": w["t0"], "t1": w["t1"]} for w in xw(ws)]})

    # ---- search (per step for walk-forward / k-fold when searching on the training windows)
    steps = sorted({g for w in windows for g in w["groups"] if g.startswith("step_")}, key=lambda x: int(x.split("_")[1]))
    per_step = bool(search) and on == "trains" and steps
    scopes = [(st_, [w for w in windows if st_ in w["groups"] and w["name"] in search_names],
               [w for w in windows if st_ in w["groups"] and w["name"] not in search_names]) for st_ in steps] if per_step else \
             [("all", [w for w in windows if w["name"] in search_names], pass_windows)]
    for scope, sw, tw in scopes:
        if search:
            scored = []
            for c in cands:
                sc = ST.load(apply_overrides(base, c)); ms = []
                for w in sw:
                    r = evaluate(sess, sc, ex, w, refit); ms.append(r["metrics"])
                mm = _mean_metrics(ms); scored.append(mm)
                record(sc, ex, sw, mm, True, "validate_candidate")
                cand_out.append({"scope": scope, "overrides": c, "metrics": {k: round(v, 6) for k, v in mm.items() if k in ("net", "sharpe", "sharpe_daily", "maxdd", "gross", "cost", "funding")}})
            pick, _ = select(cands, scored, search.get("select", {}))
            selected[scope] = pick
            log(f"selected on {scope}: {pick}")
            if pick is None:
                reasons.append(f"no candidate met the selection rule on {scope}")
                continue
        else:
            pick = {}; selected[scope] = pick
        sp = ST.load(apply_overrides(base, pick))
        evw = tw if search else windows
        allw = (sw if search else []) + evw
        for w in allw:
            r = evaluate(sess, sp, ex, w, refit)
            wres[w["name"]] = {"window": w, "metrics": r["metrics"], "alarms": r["alarms"], "bars": r["bars"], "strategy": sp}
            if sess.fit_for(sp, w["data"], refit) is not None:          # the fit behind the reported results (last step's, per step)
                main_fits[w["data"]] = sess.fit_for(sp, w["data"], refit)
        if evw:
            record(sp, ex, evw, _mean_metrics([wres[w["name"]]["metrics"] for w in evw if w["name"] in wres]), True, "validate_eval")
    done = [w for w in windows if w["name"] in wres]
    env = {"windows": {w["name"]: wres[w["name"]]["metrics"] for w in done}, "groups": {g: [n for n in ns if n in wres] for g, ns in groups.items()}, "primary": primary}
    prim = [w for w in done if w["name"] in groups.get(primary, [])]
    # ---- robustness
    rob_out, env["robust"] = {}, {}
    for var in sch.get("robustness", []):
        key = rules.variant_key(var); grp = rules.Group(); rows = []
        for w in prim:
            sp = wres[w["name"]]["strategy"]
            if "bootstrap" in var:
                m = stats.block_bootstrap_sharpe(daily(wres[w["name"]]["bars"]).to_numpy(), int(var["bootstrap"]), int(var.get("seed", 0)))
            else:
                # the window's own execution overrides first, then the stress on top (evaluate would otherwise apply
                # them after the stress and undo it)
                ov = w["overrides"] or {}
                exv = EX.load(apply_overrides(ex, {k[len("execution."):]: v for k, v in ov.items() if k.startswith("execution.")}))
                exv = copy.deepcopy(exv); sv = copy.deepcopy(sp)
                w = dict(w, overrides={k: v for k, v in ov.items() if not k.startswith("execution.")})
                if "delay_bars" in var:
                    exv["fill"]["delay_bars"] = int(exv["fill"].get("delay_bars", 0)) + int(var["delay_bars"])
                if "cost_multiplier" in var:
                    exv["cost_multiplier"] = float(exv.get("cost_multiplier", 1.0)) * float(var["cost_multiplier"])
                if "universe_sample" in var:
                    sv["universe"]["sample"] = {"share": float(var["universe_sample"]), "seed": int(var.get("seed", 0))}
                if "through_bps" in var:                          # maker fills: how far the next bar must trade through the limit
                    if exv["fill"]["type"] != "maker":
                        raise ValueError("the through_bps variant applies to maker fills; this execution spec is " + exv["fill"]["type"])
                    exv["fill"]["through_bps"] = float(var["through_bps"])
                r = evaluate(sess, sv, exv, w, refit); m = r["metrics"]
                record(sv, exv, [w], m, False, "validate_robustness")
            grp.append(m); rows.append({"window": w["name"], "metrics": m})
        env["robust"][key] = grp; rob_out[key] = rows
    # ---- baseline
    base_out = None
    if sch.get("baseline"):
        bs = ST.load(_obj(sch["baseline"]["strategy"])); bex = EX.load(_obj(sch["baseline"].get("execution", ex)))
        grp, da, db = rules.Group(), {}, {}
        for w in prim:
            r = evaluate(sess, bs, bex, w, refit); grp.append(r["metrics"])
            record(bs, bex, [w], r["metrics"], False, "validate_baseline", family=R.family_id(bs))
            for d, v in daily(r["bars"]).items():
                db.setdefault(d, []).append(v)
            for d, v in daily(wres[w["name"]]["bars"]).items():
                da.setdefault(d, []).append(v)
        # a calendar day is one observation: windows on other venues over the same days are averaged (as pool_daily)
        da = {d: float(np.mean(v)) for d, v in da.items()}; db = {d: float(np.mean(v)) for d, v in db.items()}
        env["baseline"] = grp; env["vs_baseline"] = stats.paired(da, db)
        base_out = {"windows": [{"window": w["name"], "metrics": m} for w, m in zip(prim, grp)], "vs_baseline": env["vs_baseline"]}
    # ---- deflated Sharpe, pass rule, verdict
    tr = reg.trials_union(fams, campaign)
    pooled = pool_daily([daily(wres[w["name"]]["bars"]) for w in prim])
    # every trial in the registry counts, whatever campaign it was filed under: a new campaign name is not a clean slate
    df = sch.get("deflate") or {}
    if df.get("trials") == "holdout_judgements":
        n_tr = holdout_judgements(runs, vw); n_from = "holdout_judgements"
    else:
        n_tr = max(tr["this_strategy_family"] or 1, tr["campaign"] or 1, tr["registry_total"] or 1, int(planned_trials or 1)); n_from = "registry"
    if df.get("variance") == "null":
        sh, sh_from, sh_tests = [], "null", 0
    else:
        sh, sh_from, sh_tests = trial_sharpes(reg, campaign, fams, ref_windows(sch, datas, base["bar"]))
    dsr = stats.deflated_sharpe(pooled, n_tr, [x / np.sqrt(365) for x in sh])
    dsr.update({"trials_from": n_from, "variance_from": sh_from, "variance_trials": len(sh), "variance_test_runs_left_out": sh_tests})
    env["scalars"] = {"dsr": dsr.get("dsr"), "trials": float(n_tr)}
    pass_value = None
    if not reasons:
        try:
            pv = rules.evaluate(rules.parse(sch["pass"]), env)
            if not isinstance(pv, (bool, np.bool_)):                 # a number (or NaN, which bool() calls true) is not a verdict
                raise rules.RuleError(f"the pass rule gives {pv!r}, not true or false")
            pass_value = bool(pv)
        except rules.RuleError as e:
            reasons.append(f"pass rule could not be evaluated: {e}")
    alarms = sorted({f"{w['name']}: {a}" for w in done for a in wres[w["name"]]["alarms"]})
    if prior:
        verdict = "unfrozen"; reasons.append("the family had results on pass windows before this spec was registered: " +
                                             ", ".join(f"{p['window']} (registry line {p['registry_line']})" for p in prior))
    elif reasons:
        verdict = "fail"
    elif not pass_value:
        verdict = "fail"; reasons.append("pass rule did not hold")
    elif code["dev"]:
        verdict = "fail"; reasons.append("run from uncommitted code (dev): it cannot pass")
    else:
        verdict = "pass"
    exit_code = {"pass": 0, "fail": 1, "unfrozen": 3}[verdict]
    result = {"schema": "validation-result/1", "run_id": vid, "spec_id": spec_id, "family": fam, "strategy_name": base.get("name"), "verdict": verdict, "exit_code": exit_code,
              "reasons": reasons, "pass": {"rule": sch["pass"], "value": pass_value}, "selected": selected if per_step else selected.get("all"),
              "candidates": cand_out,
              "windows": [{"name": w["name"], "data": w["data"], "from": w["from"], "to": w["to"], "groups": w["groups"],
                           "metrics": {k: v for k, v in wres[w["name"]]["metrics"].items()}} for w in done],
              "robustness": rob_out, "baseline": base_out, "deflated_sharpe": dsr, "alarms": alarms, "trials": tr, "campaign": campaign, "dev": code["dev"],
              "governance": {"spec_registered": frozen["registered"], "spec_registry_line": frozen["registry_line"], "prior_results": prior, "vault_releases": releases},
              "refits": main_fits, "refits_all": sess.refits}
    d = reg.run_dir(vid)
    reg.append({"run_id": vid, "family": fam, "kind": "validate", "status": "ok", "trial": False, "verdict": verdict, "dev": code["dev"], "spec_id": spec_id,
                "campaign": campaign, "run_dir": os.path.abspath(d)})
    os.makedirs(os.path.join(d, "ledger"), exist_ok=True)
    manifest = {"schema": "manifest/1", "run_id": vid, "kind": "validate", "inputs": {"strategy": base, "execution": ex, "scheme": sch, "data": datas},
                "hashes": hashes, "snapshots": snaps, "code": code, "versions": R.versions()}
    for name, obj in (("manifest.json", manifest), ("result.json", result)):
        with open(os.path.join(d, name), "w") as f:
            f.write(json.dumps(obj, sort_keys=True, indent=1, default=float) + "\n")
    for w in done:
        R._parquet(wres[w["name"]]["bars"].reset_index(drop=True), os.path.join(d, "ledger", f"{w['name'].replace(':', '_')}.parquet"))
    result["run_dir"] = d
    return result
