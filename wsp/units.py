"""Whole MLP units as token sequences, with matched scrambles. Numpy only.

One sequence shows what a unit reads and then what it writes, on the same few coordinates.
Controls keep every value and change only how vectors are paired or how values line up
with coordinates, so a model trained on a control sees the same marginal statistics.
The `noise` control differs: it swaps each vector for a random direction before the view,
which leaves only what the view's own axes impose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import seedof

BOS, WIDTH, DEPTH, IN, OUT, SCALE, BIAS, LEVEL = 0, 1, 9, 17, 18, 19, 67, 84
WIDTHS = (128, 192, 256, 384, 512, 768, 1024)
SCALES, BIASES = 48, 17  # quarter octaves from 2**-9. Bias bins of 0.05, last means absent.
NAME, NAMES = 256, 1024  # vocabulary entries a token view names its coordinates with
HEADER, READ, WRITE, READ_SCALE, WRITE_SCALE, THRESHOLD, NAMED = range(7)
CONTROLS = ("real", "pair", "coord", "mix", "noise")
VAL, HELD = 0.03, 0.10


@dataclass(frozen=True)
class View:
    """Which coordinates of each vector are shown."""

    # raw draws residual coordinates at random. spectral keeps the leading principal axes.
    # token projects onto embeddings of vocabulary entries drawn from the most frequent
    # ones and names each. common always shows the same few, the most frequent of all.
    basis: str = "raw"
    coords: int = 32
    group: int = 8  # units drawn together from one layer, sharing coordinates
    seed: int = 0

    def __post_init__(self):
        if self.basis not in ("raw", "spectral", "token", "common") or self.coords < 2:
            raise ValueError("unknown basis or too few coordinates")
        if self.group < 2 or self.group % 2:
            raise ValueError("groups must be even so controls can exchange halves")


@dataclass(frozen=True)
class Codec:
    """How a group becomes tokens. Nine levels reproduce `weight_signal.encode`."""

    levels: int = 9
    layout: str = "blocked"  # blocked shows all reads then all writes. interleaved alternates.
    units: int = 1  # units per sequence
    control: str = "real"

    def __post_init__(self):
        if self.levels < 3 or not self.levels % 2 or self.levels > 171:
            raise ValueError("levels must be odd and fit one byte")
        if self.layout not in ("blocked", "interleaved") or self.control not in CONTROLS:
            raise ValueError("unknown layout or control")
        if self.units < 1:
            raise ValueError("need at least one unit per sequence")

    @property
    def vocab(self):
        return LEVEL + self.levels

    @property
    def step(self):
        return 6.0 / (self.levels - 1)

    def length(self, coords, named=False):
        return 3 + self.units * ((3 if named else 2) * coords + 5)


def partition(bank, repo, layer):
    """Fixed split of one layer's units into training, validation and held-out sets."""
    n = bank.count(repo, layer)
    order = np.random.default_rng(seedof("unit-split-v1", repo, layer)).permutation(n)
    a, b = int(round(VAL * n)), int(round(HELD * n))
    return {"val": order[:a], "held": order[a:b], "train": order[b:]}


def draw(bank, repos, groups, view, split="train", *, balance=False, noise=False):
    """Sample groups of distinct units. No unit appears twice within a call.

    Uniform over units by default. `balance` gives every checkpoint the same number of
    groups instead, which suits small evaluation panels. `noise` is the control for what a
    view adds by itself: each vector becomes a random direction of the same length before
    the view is applied. Axes that are not orthogonal, such as vocabulary embeddings, make
    coordinates of any vector predict each other. Only the excess over that is the unit.
    """
    rng = np.random.default_rng(seedof("unit-draw-v1", view, split, tuple(repos), groups, balance))
    fog = np.random.default_rng(seedof("unit-noise-v1", view, split, tuple(repos), groups, balance))
    pools = []
    for i, repo in enumerate(repos):
        mine = []
        for layer in bank.layers(repo):
            ids = rng.permutation(partition(bank, repo, layer)[split])
            ids = ids[: len(ids) // view.group * view.group].reshape(-1, view.group)
            mine.extend((i, layer, row) for row in ids)
        pools.append([mine[j] for j in rng.permutation(len(mine))])
    if groups > sum(map(len, pools)):
        raise ValueError(
            f"requested {groups} groups, only {sum(map(len, pools))} disjoint groups exist"
        )
    if balance:
        # Equal shares, smallest checkpoints first so their shortfall passes to the rest.
        left, pool = groups, []
        for rank, i in enumerate(sorted(range(len(pools)), key=lambda i: len(pools[i]))):
            share = min(len(pools[i]), -(-left // (len(pools) - rank)))
            pool.extend(pools[i][:share])
            left -= share
    else:
        pool = [x for mine in pools for x in mine]
        pool = [pool[j] for j in rng.permutation(len(pool))[:groups]]
    pool.sort(key=lambda x: (x[0], x[1]))  # sequential reads from each mapped file
    n, g, m = len(pool), view.group, view.coords
    out = dict(
        zin=np.zeros((n, g, m), np.float16),
        zout=np.zeros((n, g, m), np.float16),
        sin=np.zeros((n, g), np.float32),
        sout=np.zeros((n, g), np.float32),
        bias=np.full((n, g), np.nan, np.float32),
        width=np.zeros(n, np.int32),
        depth=np.zeros(n, np.float32),
        repo=np.zeros(n, np.int32),
        layer=np.zeros(n, np.int32),
        unit=np.zeros((n, g), np.int32),
    )
    named = view.basis in ("token", "common")
    if named:
        out["name"] = np.zeros((n, m), np.int16)
    for j, (i, layer, ids) in enumerate(pool):
        repo = repos[i]
        d = bank.meta[repo]["width"]
        if m > (NAMES if named else d):
            raise ValueError(f"{repo} has too few coordinates for this view")
        ids = np.sort(ids)
        r = np.asarray(bank.array(repo, layer, "r")[ids], dtype=np.float64)
        w = np.asarray(bank.array(repo, layer, "w")[ids], dtype=np.float64)
        norm = np.linalg.norm(r, axis=1)
        if noise:
            r, w = (_redirect(x, fog) for x in (r, w))
        if view.basis == "spectral":
            axes = bank.basis(repo)[0][:, :m].astype(np.float64)
            r, w = r @ axes, w @ axes
        elif named:
            fixed = view.basis == "common"
            out["name"][j] = np.arange(m) if fixed else np.sort(rng.choice(NAMES, m, replace=False))
            axes = bank.lexicon(repo, NAMES)[out["name"][j]]
            r, w = r @ axes.T, w @ axes.T
        else:
            cols = np.sort(rng.choice(d, m, replace=False))
            r, w = r[:, cols], w[:, cols]
        for key, scale, x in (("zin", "sin", r), ("zout", "sout", w)):
            rms = np.sqrt((x**2).mean(1))
            out[key][j] = x / np.where(rms > 0, rms, 1)[:, None]
            out[scale][j] = np.log2(np.maximum(rms, 1e-12))
        b = bank.array(repo, layer, "b")
        if b is not None:
            out["bias"][j] = np.asarray(b[ids], dtype=np.float64) / np.maximum(norm, 1e-12)
        out["width"][j], out["depth"][j] = d, bank.depth(repo, layer)
        out["repo"][j], out["layer"][j], out["unit"][j] = i, layer, ids
    order = np.random.default_rng(seedof("unit-order-v1", view, split, n)).permutation(n)
    return {k: v[order] for k, v in out.items()}


def _redirect(x, rng):
    """Rows of the same length pointing in uniformly random directions."""
    g = rng.standard_normal(x.shape)
    return g * (np.linalg.norm(x, axis=1) / np.linalg.norm(g, axis=1))[:, None]


def quantize(z, codec):
    half = (codec.levels - 1) // 2
    return (np.clip(np.rint(z.astype(np.float32) / codec.step), -half, half) + half).astype(
        np.uint8
    )


def centers(codec):
    return (np.arange(codec.levels) - (codec.levels - 1) // 2) * codec.step


def render(data, codec, seed=0):
    """Tokens [sequences, length], the kind of every position and the write values.

    A group of g units yields g // units sequences. `pair` gives each read vector the
    write vector of a unit from the other half of its group, never one in the same
    sequence. `coord` permutes the coordinates of every vector independently, so a value
    no longer says anything about the coordinate it sits at. `mix` keeps every value at
    its coordinate and draws each from a different unit of the group, so the values of a
    sequence no longer belong together. `noise` changes nothing here: `draw` applied it.
    A token view puts the name of each coordinate before its two values.
    """
    n, g, m = data["zin"].shape
    k = codec.units
    named = "name" in data
    if g % k or (codec.control == "pair" and 2 * k > g):
        raise ValueError("units per sequence must divide the group and leave donors outside")
    if named and codec.layout != "interleaved":
        raise ValueError("named coordinates need the interleaved layout")
    zin, zout, sout = data["zin"], data["zout"], data["sout"]
    if codec.control == "pair":
        donor = (np.arange(g) + g // 2) % g
        zout, sout = zout[:, donor], sout[:, donor]
    elif codec.control == "coord":
        rng = np.random.default_rng(seedof("coord-control-v1", seed, n, g, m))
        zout = np.take_along_axis(zout, rng.random((n, g, m)).argsort(-1), -1)
        zin = np.take_along_axis(zin, rng.random((n, g, m)).argsort(-1), -1)
    elif codec.control == "mix":
        rng = np.random.default_rng(seedof("mix-control-v1", seed, n, g, m))
        zout = np.take_along_axis(zout, rng.random((n, g, m)).argsort(1), 1)
        zin = np.take_along_axis(zin, rng.random((n, g, m)).argsort(1), 1)
    qin, qout = quantize(zin, codec) + LEVEL, quantize(zout, codec) + LEVEL
    scale = lambda s: (SCALE + np.clip(np.rint((s + 9) * 4), 0, SCALES - 1)).astype(np.uint8)
    bias = data["bias"]
    code = np.clip(np.floor(np.nan_to_num(bias) * 20) + 8, 0, BIASES - 2)
    qbias = (BIAS + np.where(np.isnan(bias), BIASES - 1, code)).astype(np.uint8)
    one = lambda value: np.full((n, g, 1), value, np.uint8)
    if codec.layout == "blocked":
        parts = (one(IN), scale(data["sin"])[..., None], qin, qbias[..., None])
        parts += (one(OUT), scale(sout)[..., None], qout)
        kinds = [HEADER, READ_SCALE] + [READ] * m + [THRESHOLD, HEADER, WRITE_SCALE] + [WRITE] * m
    else:
        columns, each = (qin, qout), [READ, WRITE]
        if named:
            names = np.broadcast_to(NAME + data["name"][:, None, :], (n, g, m)).astype(np.uint16)
            columns, each = (names, *columns), [NAMED, *each]
        mixed = np.stack(columns, -1).reshape(n, g, len(columns) * m)
        parts = (one(IN), scale(data["sin"])[..., None], one(OUT), scale(sout)[..., None])
        parts += (qbias[..., None], mixed)
        kinds = [HEADER, READ_SCALE, HEADER, WRITE_SCALE, THRESHOLD] + each * m
    body = np.concatenate(parts, -1).reshape(n * g // k, -1)
    width = WIDTH + np.searchsorted(WIDTHS, data["width"])
    depth = DEPTH + np.minimum((data["depth"] * 8).astype(np.int64), 7)
    head = np.stack((np.full(n, BOS), width, depth), -1).astype(np.uint8)
    tokens = np.concatenate((np.repeat(head, g // k, 0), body), -1)
    slot = np.array([-1] * 3 + [u for u in range(k) for _ in range(len(kinds))], np.int8)
    kinds = np.array([HEADER] * 3 + kinds * k, np.int8)
    index = np.zeros(len(kinds), np.int16)  # which coordinate a position holds, from one
    for u in range(k):
        for kind in (READ, WRITE):
            index[(slot == u) & (kinds == kind)] = np.arange(1, m + 1)
    return dict(
        tokens=tokens,
        vocab=NAME + NAMES if named else codec.vocab,
        kinds=kinds,
        slot=slot,
        index=index,
        target=zout.reshape(n * g // k, k, m).astype(np.float32),
        group=np.repeat(np.arange(n), g // k),
        repo=np.repeat(data["repo"], g // k),
    )
