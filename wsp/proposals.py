"""Reproducible controls, symmetries, and proposal distributions."""

from math import comb
from random import Random

import numpy as np

from .common import seedof
from .interface import direction, scale, down, layer_of


def code(patch):
    if not patch:
        return "keep()"
    pieces = []
    for op in patch:
        layer = layer_of(op["name"])
        if op["op"] == "scale":
            pieces.append(f"scale({layer},{op['columns']},{op['factor']})")
        elif op["op"] == "direction":
            pieces.append(f"direction({layer},{op['seed']},{op['strength']},{op.get('rank', 1)})")
        else:
            raise ValueError("not an action from this grammar")
    return "combine(" + ",".join(pieces) + ")" if len(pieces) > 1 else pieces[0]


def fixed(store, request):
    """The eight prespecified search probes, never conditioned on their scores."""
    rng = Random(seedof("fixed", request.id))
    n = len(store.layers)
    a, b, m = n // 3, 2 * n // 3, n // 2

    def group(i, k=1, f=0.0):
        return scale(i, sorted(rng.sample(range(store.shapes[down(i)][1]), k)), f)

    def write(i, s, r=1):
        return direction(i, rng.randrange(2**31), s, r)

    return [
        group(a),
        group(b, 8, 0.5),
        group(b),
        group(m, 16, 0.5),
        write(a, 0.03),
        write(b, -0.03),
        group(a) + group(b),
        write(a, 0.02, 2) + group(b, 1, 0.5),
    ]


def matched(store, patch, seed, draws=12):
    """Minimize norm mismatch among random groups, excluding original units."""
    rng = Random(seed)
    out = []
    diagnostics = []
    for op in patch:
        name = op["name"]
        if op["op"] == "direction":
            out.append(dict(op, seed=rng.randrange(2**31)))
            diagnostics.append({"norm_difference": 0.0, "matched": "relative strength"})
            continue
        cols = op["columns"]
        pool = sorted(set(range(store.shapes[name][1])) - set(cols))

        def norm(ids):
            return float(np.linalg.norm([store.vector(name, j)["values"] for j in ids]))

        reference = norm(cols)
        choices = [sorted(rng.sample(pool, len(cols))) for _ in range(draws)]
        error, i = min((abs(norm(c) - reference), i) for i, c in enumerate(choices))
        out.append(dict(op, columns=choices[i]))
        diagnostics.append(dict(norm_difference=error, reference=reference, draws=draws))
    return out, diagnostics


def candidates(store, r, discovery, *, held_out=False):
    """Stratified random half plus four guided probes. Probabilities are
    conditional on stratum, including column sets and random direction seeds.
    """
    rng = Random(seedof("bank", r.id))
    depth = len(store.layers)
    for k in [1, 8, 16, 32]:
        i = rng.randrange(depth)
        n = store.shapes[down(i)][1]
        cols = sorted(rng.sample(range(n), k))
        f = rng.choice([0.0, 0.5])
        yield scale(i, cols, f), "random", 1 / (2 * depth * comb(n, k))
    # Guided proposals only use tensor reads and disjoint discovery prompts.
    a, b = depth // 3, 2 * depth // 3
    n = store.shapes[down(a)][1]
    start = rng.randrange(n - 64 + 1)
    slab = store.fetch(down(a), 0, store.shapes[down(a)][0], start, start + 64)
    winner = start + int(np.linalg.norm(slab, axis=0).argmax())
    early = scale(a, [winner], 0.0)
    yield early, "guided", None
    amplitude = 0.025 if held_out else rng.choice([0.005, 0.01, 0.02])
    position = rng.choice([a, b])
    rank = rng.choice([1, 2, 4])
    seed = rng.randrange(2**31)
    base = np.array(store.subject.margins(discovery))

    def value(sign):
        p = direction(position, seed, sign * amplitude, rank)
        return float((np.array(store.subject.margins(discovery, p)) - base).mean())

    sign = max([-1, 1], key=value)
    write = direction(position, seed, sign * amplitude, rank)
    yield write, "guided", None
    # The largest column can exceed 5%. Keep its failed trial in the bank,
    # then choose a legal A for the later discovery from this same read.
    # The lightest column in a given slab may still be too large. In that
    # case preserve the invalid paired attempt without running a forbidden A.
    from .patches import InvalidPatch

    try:
        store.subject.validate(early)
    except InvalidPatch:
        early = scale(a, [start + int(np.linalg.norm(slab, axis=0).argmin())], 0.0)
    try:
        later = store.subject.discover(discovery, early, b, k=1)
    except InvalidPatch:
        later = [rng.randrange(store.shapes[down(b)][1])]
    yield early + scale(b, later, 0.0), "guided", None
    final = direction(b if position == a else a, rng.randrange(2**31), -sign * amplitude, rank)
    if held_out:
        extra = next(i for i in store.layers if i not in (a, b))
        final += direction(extra, seed, 0.015)
    yield write + final, "guided", None
