"""The untrusted policy can only emit bounded expressions. No eval or shell."""

import ast
import time
from dataclasses import asdict, dataclass, field
import numpy as np


class Exceeded(RuntimeError):
    pass


@dataclass
class Budget:
    seconds: float | None = None
    replies: int = 0
    tokens: int = 0
    reads: int = 0
    calls: int = 0
    trials: int = 0
    batches: int = 0
    submitted: bool = False
    practice_seconds: float = 0.0
    log: list = field(default_factory=list)
    start: float = field(default_factory=time.monotonic)

    def check(self):
        if self.submitted:
            raise Exceeded("already submitted")
        if self.seconds is not None and time.monotonic() - self.start > self.seconds:
            raise Exceeded("timeout")

    def charge(self, field, amount, limit):
        self.check()
        if type(amount) is not int or amount < 0 or getattr(self, field) + amount > limit:
            raise Exceeded(field)
        setattr(self, field, getattr(self, field) + amount)

    def reply(self, positions, generated):
        if not 0 <= positions <= 4096 or positions + generated > 4096:
            raise Exceeded("context")
        self.charge("replies", 1, 12)
        self.charge("tokens", generated, 8192)

    def trial(self, size=0):
        self.charge("trials", 1, 8)
        if size:
            if not 0 < size <= 16:
                raise Exceeded("practice batch")
            self.charge("batches", 1, 8)

    def submit(self):
        self.check()
        self.submitted = True
        return self.record()

    def record(self):
        report = asdict(self)
        report["elapsed"] = time.monotonic() - report.pop("start")
        return report


def down(i):
    return f"model.layers.{i}.mlp.down_proj.weight"


def layer_of(name):
    return int(name.split(".")[2])


class Store:
    """All paths, including the text kernel, share this meter."""

    def __init__(self, subject, budget):
        self.subject, self.budget = subject, budget
        self.shapes = subject.shapes()
        self.layers = sorted(layer_of(n) for n in self.shapes if ".down_proj." in n)
        self.refs = {}

    def fetch(self, name, r0, r1, c0, c1):
        h, w = self.shapes[name]
        if not all(type(i) is int for i in (r0, r1, c0, c1)) or not (
            0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w
        ):
            raise ValueError("invalid slice")
        amount = (r1 - r0) * (c1 - c0)
        self.budget.charge("reads", amount, 4_000_000)
        start = time.monotonic()
        data = self.subject.read(name, r0, r1, c0, c1)
        self.budget.log.append(
            dict(
                tensor=name,
                rows=[r0, r1],
                columns=[c0, c1],
                count=amount,
                seconds=time.monotonic() - start,
            )
        )
        return np.asarray(data, dtype=np.float32).reshape(r1 - r0, c1 - c0)

    def vector(self, name, unit, offset=0, length=None, link=None):
        h, w = self.shapes[name]
        column = ".down_proj." in name
        end = (h if column else w) if length is None else offset + length
        v = (
            self.fetch(name, offset, end, unit, unit + 1)
            if column
            else self.fetch(name, unit, unit + 1, offset, end)
        )
        return dict(
            values=v.reshape(-1).tolist(),
            role=name.split(".")[-2].removesuffix("_proj"),
            layer=layer_of(name),
            offset=offset,
            link=link,
            unit=unit,
            name=name,
        )

    def linked(self, layer, unit, offset=0, length=None):
        key = (layer, unit)
        tag = self.refs.setdefault(key, len(self.refs))
        return [
            self.vector(down(layer).replace("down_proj", role + "_proj"), unit, offset, length, tag)
            for role in ["gate", "up", "down"]
        ]

    def summary(self, name, r0, r1, c0, c1):
        values = self.fetch(name, r0, r1, c0, c1)
        return dict(
            mean=float(values.mean()),
            std=float(values.std()),
            norm=float(np.linalg.norm(values)),
            count=values.size,
        )


def scale(layer, units, factor):
    return [dict(op="scale", name=down(layer), columns=list(units), factor=factor)]


def direction(layer, seed, strength, rank=1):
    return [dict(op="direction", name=down(layer), rank=rank, seed=seed, strength=strength)]


def redirect(store, layer, src, dst, fraction):
    """Route a fraction of src activation along dst's original output direction."""
    if (
        type(layer) is not int
        or type(src) is not int
        or type(dst) is not int
        or src == dst
        or type(fraction) not in (float, int)
        or not 0 <= fraction <= 1
    ):
        raise ValueError("invalid redirection")
    name = down(layer)
    a, b = (np.asarray(store.vector(name, i)["values"], dtype=np.float64) for i in (src, dst))
    return [
        dict(op="columns", name=name, columns=[src], delta=((b - a) * fraction)[:, None].tolist())
    ]


class Kernel:
    """A Python expression interpreter over audited tensor operations."""

    def __init__(self, store, static=False):
        self.store = store
        self.static = static

    def run(self, code):
        self.store.budget.charge("calls", 1, 8)
        if len(code) > 8192:
            raise ValueError("oversize program")
        tree = ast.parse(code.strip())
        if not tree.body or sum(1 for _ in ast.walk(tree)) > 512:
            raise ValueError("expected bounded Python")
        env = {}

        def unitnorm(layer, unit):
            return float(np.linalg.norm(self.store.vector(down(layer), unit)["values"]))

        def top(layer, start, n, k):
            if not 0 < k <= 32 or k > n:
                raise ValueError("bad group size")
            name = down(layer)
            slab = self.store.fetch(name, 0, self.store.shapes[name][0], start, start + n)
            return (start + np.argsort(-np.linalg.norm(slab, axis=0))[:k]).tolist()

        def combine(*parts):
            if sum(map(len, parts)) > 8:
                raise ValueError("too many operations")
            return [op for part in parts for op in part]

        def interval(start, n):
            if not 1 <= n <= 32:
                raise ValueError("bad group size")
            return list(range(start, start + n))

        def matrix(x):
            m = np.asarray(x, dtype=np.float32)
            if m.ndim not in (1, 2) or m.size > 4_000_000 or not np.isfinite(m).all():
                raise ValueError("expected finite numeric array")
            return m

        def product(x, y):
            x, y = matrix(x), matrix(y)
            if x.ndim != 2 or y.ndim != 2 or x.shape[0] * y.shape[1] * x.shape[1] > 16_000_000:
                raise ValueError("matrix product too large")
            return x @ y

        def rank_change(name, left, right, alpha):
            h, w = self.store.shapes[name]
            l, r = matrix(left), matrix(right)
            if l.ndim == 1:
                l = l[:, None]
            if r.ndim == 1:
                r = r[None, :]
            if l.shape[0] != h or not 1 <= l.shape[1] <= 4 or r.shape != (l.shape[1], w):
                raise ValueError("rank factors do not match shape")
            return [dict(op="rank", name=name, left=l.tolist(), right=r.tolist(), alpha=alpha)]

        def subtract(x, y):
            x, y = matrix(x), matrix(y)
            if x.shape != y.shape:
                raise ValueError("expected identical shapes")
            return x - y

        def largest(x, k):
            if type(k) is not int or not 1 <= k <= 32:
                raise ValueError("expected 1 to 32 indices")
            return np.argsort(-matrix(x).ravel())[:k].tolist()

        def linked(layer, unit):
            return [v["values"] for v in self.store.linked(layer, unit)]

        funcs = dict(
            scale=scale,
            direction=direction,
            keep=lambda: [],
            combine=combine,
            redirect=lambda layer, src, dst, fraction: redirect(
                self.store, layer, src, dst, fraction
            ),
            top=top,
            unitnorm=unitnorm,
            units=interval,
        )
        if not self.static:
            funcs.update(
                summary=self.store.summary,
                linked=linked,
                rank_change=rank_change,
                largest=largest,
                matmul=product,
                transpose=lambda a: matrix(a).T,
                mean=lambda a: float(matrix(a).mean()),
                column_norms=lambda a: np.linalg.norm(matrix(a), axis=0),
                row_norms=lambda a: np.linalg.norm(matrix(a), axis=1),
                normalize=lambda a: matrix(a) / max(float(np.linalg.norm(matrix(a))), 1e-20),
                subtract=subtract,
                fetch=self.store.fetch,
                norm=lambda x: float(np.linalg.norm(x)),
                dot=lambda a, b: float(np.dot(np.ravel(a), np.ravel(b))),
            )

        def expr(n):
            if isinstance(n, ast.Constant) and type(n.value) in (float, int, str):
                return n.value
            if isinstance(n, ast.Name) and n.id in env:
                return env[n.id]
            if isinstance(n, ast.List) and len(n.elts) <= 32:
                values = [expr(v) for v in n.elts]
                if any(type(i) not in (int, float) for i in values):
                    raise ValueError("scalar lists only")
                return values
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -expr(n.operand)
            if isinstance(n, ast.BinOp):
                a, b = expr(n.left), expr(n.right)
                if not all(type(t) in (int, float) and abs(t) < 1e12 for t in (a, b)):
                    raise ValueError("bounded scalars only")
                if isinstance(n.op, ast.Mult):
                    return a * b
                if isinstance(n.op, ast.Div):
                    return a / b
                if isinstance(n.op, ast.Add):
                    return a + b
                if isinstance(n.op, ast.Sub):
                    return a - b
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and not n.keywords
                and n.func.id in funcs
            ):
                return funcs[n.func.id](*(expr(a) for a in n.args))
            raise ValueError("unsupported expression")

        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                result = env[stmt.targets[0].id] = expr(stmt.value)
            elif isinstance(stmt, ast.Expr):
                result = expr(stmt.value)
            else:
                raise ValueError("unsupported statement")
        return result.tolist() if isinstance(result, np.ndarray) else result
