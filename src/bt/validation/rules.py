"""Rule language for pass rules and search selection.

  all(G, cond)  any(G, cond)  share(G, cond)  count(G, cond)  mean(G, x)  min(G, x)  max(G, x)  sum(G, x)
  G = a window group (dev, confirm, train, test, tests, folds, regimes, windows), robust(delay_bars=1), baseline
  inside a group function, metric names (net, sharpe, maxdd, ...) refer to each window in turn
  G.metric = the mean of the metric over the group; window_name.metric = one window's value
  a bare metric name at the top level = its mean over the primary group (confirm, test, tests, folds or regimes)
  vs_baseline.t, vs_baseline.mean: paired daily difference against the baseline, pooled over the primary group
  dsr: deflated Sharpe of the primary group at the trial count; trials: that count
  and, or, not, comparisons, + - * /, true, false
"""
from __future__ import annotations
import re
import numpy as np

TOK = re.compile(r"\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?|\d*\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*)|(<=|>=|==|!=|[-+*/(),.<>=]))")
GROUP_FNS = {"all", "any", "share", "count", "mean", "min", "max", "sum"}


class RuleError(ValueError):
    pass


def _tokens(s):
    out, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1; continue
        m = TOK.match(s, i)
        if not m or m.end() == i:
            raise RuleError(f"cannot read the rule at {s[i:i + 12]!r}")
        n, name, op = m.groups()
        out.append(("num", float(n)) if n else ("name", name) if name else ("op", op)); i = m.end()
    return out


class _P:
    def __init__(self, s):
        self.t = _tokens(s); self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def eat(self, kind, val=None):
        k, v = self.peek()
        if k != kind or (val is not None and v != val):
            raise RuleError(f"expected {val or kind}, found {v!r}")
        self.i += 1; return v

    def parse(self):
        n = self.or_()
        if self.i != len(self.t):
            raise RuleError(f"unexpected {self.peek()[1]!r}")
        return n

    def or_(self):
        a = self.and_()
        while self.peek() == ("name", "or"):
            self.i += 1; a = ("or", a, self.and_())
        return a

    def and_(self):
        a = self.not_()
        while self.peek() == ("name", "and"):
            self.i += 1; a = ("and", a, self.not_())
        return a

    def not_(self):
        if self.peek() == ("name", "not"):
            self.i += 1; return ("not", self.not_())
        return self.cmp()

    def cmp(self):
        a = self.add(); k, v = self.peek()
        if k == "op" and v in ("<", "<=", ">", ">=", "==", "!="):
            self.i += 1; return ("cmp", v, a, self.add())
        return a

    def add(self):
        a = self.mul()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.eat("op"); a = ("bin", op, a, self.mul())
        return a

    def mul(self):
        a = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.eat("op"); a = ("bin", op, a, self.unary())
        return a

    def unary(self):
        if self.peek() == ("op", "-"):
            self.i += 1; return ("neg", self.unary())
        return self.postfix()

    def postfix(self):
        a = self.atom()
        while self.peek() == ("op", "."):
            self.i += 1; a = ("attr", a, self.eat("name"))
        return a

    def atom(self):
        k, v = self.peek()
        if k == "num":
            self.i += 1; return ("num", v)
        if (k, v) == ("op", "("):
            self.i += 1; n = self.or_(); self.eat("op", ")"); return n
        if k == "name":
            self.i += 1
            if v in ("true", "false"):
                return ("num", 1.0 if v == "true" else 0.0)
            if self.peek() == ("op", "("):
                self.i += 1; args, kw = [], {}
                if self.peek() != ("op", ")"):
                    while True:
                        if self.peek()[0] == "name" and self.peek(1) == ("op", "="):
                            key = self.eat("name"); self.eat("op", "=")
                            neg = self.peek() == ("op", "-")
                            if neg:
                                self.i += 1
                            kk, vv = self.peek(); self.i += 1
                            kw[key] = (-vv if neg else vv) if kk == "num" else vv
                        else:
                            args.append(self.or_())
                        if self.peek() == ("op", ","):
                            self.i += 1; continue
                        break
                self.eat("op", ")")
                return ("call", v, args, kw)
            return ("name", v)
        raise RuleError(f"unexpected {v!r}")


def parse(s: str):
    return _P(s).parse()


class Group(list):
    """A list of window metric dicts."""


def _mean(g: Group, metric: str) -> float:
    """A metric over a group: every window must have it (a missing value is an error, never skipped)."""
    vals = [w.get(metric) for w in g]
    if not vals or any(x is None or (isinstance(x, float) and np.isnan(x)) for x in vals):
        raise RuleError(f"metric {metric!r} is not available in every window")
    return float(np.mean([float(x) for x in vals]))


def _num(v, node):
    """A value used in arithmetic or a comparison: a number (bools count), never None or NaN."""
    if isinstance(v, (Group, dict)):
        raise RuleError(f"{_show(node)} is a window or group, not a number; take a metric of it (e.g. .sharpe)")
    if v is None or (isinstance(v, float) and np.isnan(v)):
        raise RuleError(f"{_show(node)} is not available (missing or NaN)")
    return v


def _show(node) -> str:
    if isinstance(node, tuple) and node and node[0] == "name":
        return node[1]
    if isinstance(node, tuple) and node and node[0] == "attr":
        return f"{_show(node[1])}.{node[2]}"
    return "a value"


def _truth(v, node) -> bool:
    """A value used as a condition: a missing or NaN value is an error, never true or false."""
    if v is None or (isinstance(v, float) and v != v):
        raise RuleError(f"{_show(node)} is missing (None or NaN): a condition cannot be unknown")
    return bool(v)


def evaluate(tree, env: dict, scope: dict | None = None):
    """env: {"windows": {name: metrics}, "groups": {name: [window names]}, "primary": name, "robust": {key: Group},
    "baseline": Group, "vs_baseline": {...}}"""
    k = tree[0]
    if k == "num":
        return tree[1]
    if k == "neg":
        return -_num(evaluate(tree[1], env, scope), tree[1])
    if k == "not":
        return not _truth(evaluate(tree[1], env, scope), tree[1])
    if k == "and":
        return _truth(evaluate(tree[1], env, scope), tree[1]) and _truth(evaluate(tree[2], env, scope), tree[2])
    if k == "or":
        return _truth(evaluate(tree[1], env, scope), tree[1]) or _truth(evaluate(tree[2], env, scope), tree[2])
    if k == "bin":
        a, b = _num(evaluate(tree[2], env, scope), tree[2]), _num(evaluate(tree[3], env, scope), tree[3])
        return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else float("nan")}[tree[1]]
    if k == "cmp":
        # a missing or NaN value is an error, not False: 'not (x < 0)' must not hold because x is missing
        a, b = _num(evaluate(tree[2], env, scope), tree[2]), _num(evaluate(tree[3], env, scope), tree[3])
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[tree[1]]
    if k == "name":
        n = tree[1]
        if scope is not None and n in scope:
            return scope[n]
        if scope is None and n in env.get("scalars", {}):          # dsr, trials
            return env["scalars"][n]
        if n in env["groups"]:
            return Group(env["windows"][w] for w in env["groups"][n])
        if n in env["windows"]:
            return env["windows"][n]
        if n == "baseline" and env.get("baseline") is not None:
            return env["baseline"]
        if n == "vs_baseline" and env.get("vs_baseline") is not None:
            return env["vs_baseline"]
        if scope is None and env.get("primary"):
            return _mean(Group(env["windows"][w] for w in env["groups"][env["primary"]]), n)
        raise RuleError(f"unknown name {n!r}")
    if k == "attr":
        obj = evaluate(tree[1], env, scope)
        if isinstance(obj, Group):
            return _mean(obj, tree[2])
        if isinstance(obj, dict):
            if tree[2] not in obj:
                raise RuleError(f"{tree[2]!r} is not available")
            return obj[tree[2]]
        raise RuleError(f"cannot take .{tree[2]} of a number")
    if k == "call":
        name, args, kw = tree[1], tree[2], tree[3]
        if name == "robust":
            key = variant_key(kw)
            if key not in env.get("robust", {}):
                raise RuleError(f"robust({key}) was not run; add it to the scheme's robustness list")
            return env["robust"][key]
        if name in GROUP_FNS:
            if len(args) != 2:
                raise RuleError(f"{name}() takes a group and an expression")
            g = evaluate(args[0], env, scope)
            if not isinstance(g, Group):
                raise RuleError(f"{name}(): the first argument must be a window group")
            if not len(g):
                raise RuleError(f"{name}(): the window group is empty")
            vals = [evaluate(args[1], env, w) for w in g]
            if name in ("all", "any", "share", "count"):
                bs = [_truth(v, args[1]) for v in vals]                   # a missing value in any window is an error
                return {"all": all(bs), "any": any(bs), "share": float(np.mean(bs)), "count": float(sum(bs))}[name]
            nums = [float(_num(v, args[1])) for v in vals]              # a missing value in any window is an error
            return float({"mean": np.mean, "min": np.min, "max": np.max, "sum": np.sum}[name](nums))
        raise RuleError(f"unknown function {name!r}")
    raise RuleError(f"cannot evaluate {k}")


def variant_key(kw: dict) -> str:
    return ",".join(f"{k}={kw[k]:g}" if isinstance(kw[k], (int, float)) else f"{k}={kw[k]}" for k in sorted(kw))


def names(tree, out=None) -> set:
    out = set() if out is None else out
    if isinstance(tree, tuple):
        if tree[0] == "name":
            out.add(tree[1])
        for x in tree[1:]:
            if isinstance(x, tuple):
                names(x, out)
            elif isinstance(x, list):
                for y in x:
                    names(y, out)
    return out
