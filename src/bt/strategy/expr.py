"""Expression language for signals and conditions. A formula is parsed into a tree of registered functions only:
no attribute access, no imports, no Python evaluation.

  numbers, strings ('...'), + - * /, unary -, comparisons < <= > >= == !=, parentheses
  feature access     name or name(param=value, ...)            e.g. sigma, mom(bars=18), funding_ann(bars=42)
  raw panel fields   field('close'), field('spot.quote_volume')
  cross-section      rank, zscore, demean, demean_within(x, by), winsor(x, p), top(x, n), bottom(x, n),
                     xs_mean(x), xs_median(x)  (the universe's mean / median at each bar: one number, the same for every coin)
  time series        mean, std, sum (x, n[, min_periods]), delay, delta, ema, ts_rank, ts_min, ts_max (x, n), corr(x, y, n)
  arithmetic         abs, sign, log, exp, sqrt, clip(x, lo, hi), where(c, a, b), notna(x), min(a, b), max(a, b),
                     and(a, b, ...), or(a, b, ...), not(a)

Cross-sectional functions work among universe members only. Limits (invalid input beyond them): 40 nodes, 6 levels of
nesting, look-backs (n, bars) up to 180 days.
"""
from __future__ import annotations
import re, warnings
import numpy as np, pandas as pd
from ..features import Context, FEATURES

MAX_NODES, MAX_DEPTH, MAX_DAYS = 40, 6, 180
TOKEN = re.compile(r"\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?|\d*\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)|('[^']*')|([A-Za-z_][A-Za-z_0-9]*)|(<=|>=|==|!=|[-+*/(),<>=]))")


class ExprError(ValueError):
    pass


def tokenize(s: str) -> list[tuple[str, str]]:
    out, i = [], 0
    s = s.strip()
    while i < len(s):
        m = TOKEN.match(s, i)
        if not m or m.end() == i:
            raise ExprError(f"cannot read the formula at {s[i:i + 12]!r}")
        num, st, name, op = m.groups()
        out.append(("num", num) if num else ("str", st[1:-1]) if st else ("name", name) if name else ("op", op))
        i = m.end()
        while i < len(s) and s[i].isspace():
            i += 1
    return out


class Parser:
    def __init__(self, s: str):
        self.t = tokenize(s); self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, kind=None, val=None):
        k, v = self.peek()
        if k is None or (kind and k != kind) or (val and v != val):
            raise ExprError(f"expected {val or kind} at token {self.i + 1}, found {v!r}")
        self.i += 1
        return v

    def parse(self):
        node = self.cmp()
        if self.i != len(self.t):
            raise ExprError(f"unexpected {self.peek()[1]!r} at token {self.i + 1}")
        return node

    def cmp(self):
        a = self.add()
        k, v = self.peek()
        if k == "op" and v in ("<", "<=", ">", ">=", "==", "!="):
            self.i += 1
            return ("op", v, [a, self.add()])
        return a

    def add(self):
        a = self.mul()
        while self.peek() in (("op", "+"), ("op", "-")):
            v = self.take(); a = ("op", v, [a, self.mul()])
        return a

    def mul(self):
        a = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            v = self.take(); a = ("op", v, [a, self.unary()])
        return a

    def unary(self):
        if self.peek() == ("op", "-"):
            self.i += 1
            return ("neg", None, [self.unary()])
        return self.atom()

    def atom(self):
        k, v = self.peek()
        if k == "num":
            self.i += 1; return ("num", float(v), [])
        if k == "str":
            self.i += 1; return ("str", v, [])
        if (k, v) == ("op", "("):
            self.i += 1; n = self.cmp(); self.take("op", ")"); return n
        if k == "name":
            self.i += 1
            args, kw = [], {}
            if self.peek() == ("op", "("):
                self.i += 1
                if self.peek() != ("op", ")"):
                    while True:
                        if self.peek()[0] == "name" and self.i + 1 < len(self.t) and self.t[self.i + 1] == ("op", "="):
                            key = self.take("name"); self.take("op", "="); kw[key] = self.literal()
                        else:
                            args.append(self.cmp())
                        if self.peek() == ("op", ","):
                            self.i += 1; continue
                        break
                self.take("op", ")")
            return ("call", v, args, kw)
        raise ExprError(f"unexpected {v!r} at token {self.i + 1}")

    def literal(self):
        k, v = self.peek()
        if k == "num":
            self.i += 1; f = float(v); return int(f) if f.is_integer() else f
        if k in ("str", "name"):
            self.i += 1; return v
        if (k, v) == ("op", "-") and self.i + 1 < len(self.t) and self.t[self.i + 1][0] == "num":
            self.i += 2; f = -float(self.t[self.i - 1][1]); return int(f) if f.is_integer() else f
        raise ExprError(f"parameter values must be numbers or names, found {v!r}")


CS = {"rank", "zscore", "demean", "demean_within", "winsor", "top", "bottom", "xs_mean", "xs_median"}
TS = {"mean", "std", "sum", "delay", "delta", "ema", "ts_rank", "ts_min", "ts_max", "corr"}
EL = {"abs", "sign", "log", "exp", "sqrt", "clip", "where", "notna", "min", "max", "and", "or", "not", "field"}
ARITY = {"xs_mean": 1, "xs_median": 1, "rank": 1, "zscore": 1, "demean": 1, "demean_within": 2, "winsor": 2, "top": 2, "bottom": 2, "delay": 2, "delta": 2, "ema": 2,
         "ts_rank": 2, "ts_min": 2, "ts_max": 2, "corr": 3, "abs": 1, "sign": 1, "log": 1, "exp": 1, "sqrt": 1, "clip": 3, "where": 3,
         "notna": 1, "min": 2, "max": 2, "not": 1, "field": 1}


def _walk(node, depth=1):
    """(nodes, max depth) of a tree."""
    kids = node[2]
    if not kids:
        return 1, depth
    n, d = 1, depth
    for k in kids:
        kn, kd = _walk(k, depth + (1 if node[0] == "call" else 0))
        n += kn; d = max(d, kd)
    return n, d


def parse(s: str, bpd: int = 6):
    """Parse and check a formula; returns the tree. Raises ExprError on syntax, unknown names, arity or limits."""
    tree = Parser(s).parse()
    n, d = _walk(tree)
    if n > MAX_NODES:
        raise ExprError(f"formula has {n} nodes; the limit is {MAX_NODES}")
    if d > MAX_DEPTH:
        raise ExprError(f"formula nests {d} levels; the limit is {MAX_DEPTH}")
    _check(tree, bpd)
    return tree


def _const(node):
    if node[0] == "num":
        return node[1]
    if node[0] == "neg" and node[2][0][0] == "num":
        return -node[2][0][1]
    return None


def _check(node, bpd):
    kind = node[0]
    for k in node[2]:
        _check(k, bpd)
    if kind != "call":
        return
    name, args, kw = node[1], node[2], node[3]
    lim = MAX_DAYS * bpd
    if name in CS | TS | EL:
        if kw:
            raise ExprError(f"{name}() takes no keyword parameters")
        if name in ARITY and len(args) != ARITY[name]:
            raise ExprError(f"{name}() takes {ARITY[name]} arguments, got {len(args)}")
        if name in ("mean", "std", "sum") and len(args) not in (2, 3):
            raise ExprError(f"{name}() takes 2 or 3 arguments")
        if name in ("and", "or") and len(args) < 2:
            raise ExprError(f"{name}() takes at least 2 arguments")
        if name == "winsor":
            q = _const(args[1])
            if q is None or not 0 < q < 0.5:
                raise ExprError("winsor(x, q): q must be a number between 0 and 0.5 (the share clipped at each end)")
        if name in ("top", "bottom"):
            n = _const(args[1])
            if n is None or n < 1 or n != int(n):
                raise ExprError(f"{name}(x, n): n must be a whole number of at least 1")
        if name in TS:
            n = _const(args[2] if name == "corr" else args[1])
            if n is None or n < 1 or n != int(n):
                raise ExprError(f"{name}(): the window must be a whole number of bars")
            if n > lim:
                raise ExprError(f"{name}(): window of {int(n)} bars is beyond the limit of {MAX_DAYS} days")
            if name in ("mean", "std", "sum") and len(args) == 3:
                mp = _const(args[2])
                if mp is None or mp != int(mp) or not 1 <= mp <= n:
                    raise ExprError(f"{name}(): min_periods must be a whole number of bars between 1 and the window ({int(n)})")
        if name == "field" and args[0][0] != "str":
            raise ExprError("field() takes a quoted field name")
        return
    if name not in FEATURES:
        raise ExprError(f"unknown function or feature {name!r}")
    if args:
        raise ExprError(f"feature {name}() takes keyword parameters only, e.g. {name}(bars=6)")
    import inspect
    sig = inspect.signature(FEATURES[name]["fn"]); ps = [p for p in list(sig.parameters.values())[1:] if p.kind is p.POSITIONAL_OR_KEYWORD or p.kind is p.KEYWORD_ONLY]
    allowed = {p.name: p for p in ps}
    bad = [k for k in kw if k not in allowed]
    if bad and not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        raise ExprError(f"{name}() has no parameter {bad[0]!r}" + (f" (it takes {', '.join(allowed)})" if allowed else " (it takes none)"))
    miss = [p.name for p in ps if p.default is p.empty and p.name not in kw]
    if miss:
        raise ExprError(f"{name}() needs {', '.join(f'{m}=...' for m in miss)}")
    for k, v in kw.items():
        p = allowed.get(k)
        if p is not None and (p.annotation in (int, "int") or (isinstance(p.default, int) and not isinstance(p.default, bool))) and isinstance(v, float) and v != int(v):
            raise ExprError(f"{name}({k}={v}) must be a whole number")
    for k, v in kw.items():
        if k == "bars" and isinstance(v, (int, float)) and v > lim:
            raise ExprError(f"{name}(bars={v}) is beyond the limit of {MAX_DAYS} days")
        if k in ("days", "lookback_days") and isinstance(v, (int, float)) and v > MAX_DAYS:
            raise ExprError(f"{name}({k}={v}) is beyond the limit of {MAX_DAYS} days")
        if k in ("bars", "days", "lookback_days") and isinstance(v, (int, float)) and v < 1:
            raise ExprError(f"{name}({k}={v}) must be at least 1")


def truth(x) -> np.ndarray:
    """A condition as booleans: a number is true when finite and non-zero; NaN (unknown) is false."""
    a = np.asarray(x)
    if a.dtype == bool:
        return a
    a = a.astype(float)
    return np.isfinite(a) & (a != 0)


def evaluate(tree, cx: Context):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _ev(tree, cx)


def _num(x):
    """A condition used as a number is 1 or 0 (numpy would add two booleans as a logical OR and refuse to subtract them)."""
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return x.astype(float) if isinstance(x, np.ndarray) and x.dtype == bool else x


def _arr(x, cx):
    return np.broadcast_to(np.asarray(x, float), cx.panel.shape) if np.ndim(x) == 0 else x


MAX_GROUPS = 64


def demean_groups(x: np.ndarray, by: np.ndarray) -> np.ndarray:
    """x minus its mean within each group of `by` at each bar. `by` must be a grouping (a bucket feature): a continuous
    feature has a group per value, which would take days to compute, so more than MAX_GROUPS distinct values is an error."""
    ks = np.unique(by[np.isfinite(by)])
    if len(ks) > MAX_GROUPS:
        raise ValueError(f"demean_within groups by a feature with at most {MAX_GROUPS} distinct values (a bucket feature such as "
                         f"vol_bucket); this one has {len(ks)}: it is continuous")
    out = np.full(x.shape, np.nan)
    for k in ks:
        m = (by == k) & np.isfinite(x)
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(np.where(m, x, np.nan), axis=1, keepdims=True)
        out = np.where(m, x - mu, out)
    return out


def _cs_mask(x, cx):
    return np.where(cx.universe, x, np.nan)


def _ev(node, cx: Context):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "str":
        return node[1]
    if kind == "neg":
        return -_num(_ev(node[2][0], cx))
    if kind == "op":
        a, b = (_num(_ev(k, cx)) for k in node[2]); op = node[1]
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/": return np.true_divide(a, b)            # x / 0 is inf or NaN, not a crash (also for two constants)
        out = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}[op](a, b)
        if op == "!=":                                        # unknown (NaN) is false in every condition, also for !=
            with np.errstate(invalid="ignore"):
                out = out & ~(np.isnan(np.asarray(a, float)) | np.isnan(np.asarray(b, float)))
        return out
    name, args, kw = node[1], node[2], node[3]
    if name not in CS | TS | EL:
        v = cx.get(name, **kw)
        return np.broadcast_to(v[:, None], cx.panel.shape) if np.ndim(v) == 1 else v      # per-bar features (factor_ret, alt_ret)
    if name == "field":
        return cx.panel[args[0][1]]
    v = [_num(_ev(a, cx)) for a in args]
    if name in TS:
        x = pd.DataFrame(_arr(v[0], cx)); n = int(_const(args[2] if name == "corr" else args[1]))
        if name in ("mean", "std", "sum"):
            mp = int(_const(args[2])) if len(args) == 3 else n
            return getattr(x.rolling(n, min_periods=mp), name)().to_numpy()
        if name == "delay": return x.shift(n).to_numpy()
        if name == "delta": return x.diff(n).to_numpy()
        if name == "ema": return x.ewm(span=n, min_periods=n, adjust=False).mean().to_numpy()
        if name == "ts_rank": return x.rolling(n, min_periods=n).rank(pct=True).to_numpy()
        if name == "ts_min": return x.rolling(n, min_periods=n).min().to_numpy()
        if name == "ts_max": return x.rolling(n, min_periods=n).max().to_numpy()
        if name == "corr": return x.rolling(n, min_periods=n).corr(pd.DataFrame(_arr(v[1], cx))).to_numpy()
    if name in CS:
        x = _cs_mask(_arr(v[0], cx), cx)
        x = np.where(np.isfinite(x), x, np.nan)              # an infinite value (x / 0) is unknown: it would wipe out a bar's mean or take a top rank
        if name == "rank": return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy() - 0.5
        if name in ("xs_mean", "xs_median"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)              # a bar with no value is NaN
                m = (np.nanmean if name == "xs_mean" else np.nanmedian)(x, axis=1, keepdims=True)
            return np.broadcast_to(m, x.shape).copy()
        if name == "demean": return x - np.nanmean(x, axis=1, keepdims=True)
        if name == "zscore": return (x - np.nanmean(x, axis=1, keepdims=True)) / np.nanstd(x, axis=1, keepdims=True)
        if name == "demean_within":
            return demean_groups(x, _arr(v[1], cx))
        if name == "winsor":
            p = float(v[1]); lo = np.nanquantile(x, p, axis=1, keepdims=True); hi = np.nanquantile(x, 1 - p, axis=1, keepdims=True)
            return np.clip(x, lo, hi)
        r = pd.DataFrame(x).rank(axis=1, ascending=(name == "bottom"), method="first").to_numpy()
        return np.where(np.isfinite(x), (r <= float(v[1])).astype(float), np.nan)
    if name == "abs": return np.abs(v[0])
    if name == "sign": return np.sign(v[0])
    if name == "log": return np.log(v[0])
    if name == "exp": return np.exp(v[0])
    if name == "sqrt": return np.sqrt(v[0])
    if name == "clip": return np.clip(v[0], v[1], v[2])
    if name == "where": return np.where(truth(v[0]), v[1], v[2])
    if name == "notna": return np.isfinite(_arr(v[0], cx))
    if name == "min": return np.fmin(v[0], v[1])
    if name == "max": return np.fmax(v[0], v[1])
    if name == "not":                                        # not(NaN) stays false: unknown is not true
        a = np.asarray(v[0])
        return ~truth(a) if a.dtype == bool else (~truth(a) & np.isfinite(a.astype(float)))   # x / 0 is unknown too
    if name in ("and", "or"):
        out = truth(v[0])
        for w in v[1:]:
            out = (out & truth(w)) if name == "and" else (out | truth(w))
        return out
    raise ExprError(f"unknown function {name!r}")
