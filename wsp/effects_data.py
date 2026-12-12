"""Fresh intervention measurements, independent of the hosted prediction client."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from math import comb
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np

from .common import digest, lock, read, seedof, write
from .interface import Budget, Store, down, scale
from .patches import InvalidPatch
from .scoring import exact
from .tasks import Request, check_sources, panels, requests

SIZES = {"discovery": (12, 0, 0), "margin": (8, 0, 4)}
VERSION = "exploratory-effects-v1"


@lru_cache(maxsize=8)
def basis(width):
    # A fixed coordinate system shared across roles, tasks, edits and data splits.
    return np.random.default_rng(19039).choice([-1, 1], (width, 12)).astype(np.float64)


def evidence(store, layer, columns):
    """Signed 12-way sketches of linked rows/columns plus their joint geometry."""
    vectors = np.array(
        [[p["values"] for p in store.linked(layer, col)] for col in columns], dtype=np.float64
    )
    norms = np.linalg.norm(vectors, axis=-1)
    normalized = vectors / np.maximum(norms[:, :, None], 1e-12)
    sketches = normalized @ basis(vectors.shape[-1])
    geometry = normalized @ normalized.transpose(0, 2, 1)
    g, u, d = normalized.transpose(1, 0, 2)
    interaction = g * u
    interaction /= np.maximum(np.linalg.norm(interaction, axis=1, keepdims=True), 1e-12)

    def q(x, scale=12):
        return np.rint(np.clip(x * scale, -99, 99)).astype(int).ravel().tolist()

    return dict(
        gate=q(sketches[:, 0]),
        up=q(sketches[:, 1]),
        down=q(sketches[:, 2]),
        gate_times_up=q(interaction @ basis(vectors.shape[-1])),
        log_norm=q(np.log(np.maximum(norms, 1e-12)), 16),
        cosine=q(geometry[:, [0, 0, 1], [1, 2, 2]], 100),
        down_gram=q((d @ d.T)[np.triu_indices(len(columns), 0)], 100),
    )


def _measure(subject, req, info):
    start = monotonic()
    costs = {}

    def run(tag, fn, cases, *args):
        t = monotonic()
        out = fn(cases, *args)
        c = costs.setdefault(tag, dict(calls=0, cases=0, seconds=0.0))
        c["calls"] += 1
        c["cases"] += len(cases)
        c["seconds"] += monotonic() - t
        return out

    discovery = panels(req, "discovery", SIZES["discovery"])["target"]
    measured = panels(req, "margin", SIZES["margin"])
    cases = measured["target"] + measured["protected"]
    channels = ["target"] * len(measured["target"]) + ["protected"] * len(measured["protected"])
    store = Store(subject, Budget())
    rng = Random(seedof(VERSION, req.id))
    layers = rng.sample(store.layers, 2)
    scores = run("discovery", subject.activity, discovery, layers)
    # Separate candidate coordinates by split before selecting on discovery inputs.
    designs = []
    for guided in (False, True):
        for i, (layer, values) in enumerate(zip(layers, scores, strict=True)):
            width = store.shapes[down(layer)][1]
            if len(values) != width or not np.isfinite(values).all():
                raise ValueError("invalid discovery")
            pool = [
                j
                for j in range(width)
                if (seedof("partition", layer, j) % 4 == 0) == (req.split == "dev")
            ]
            ranked = sorted(pool, key=lambda j: -values[j])
            for j, k in enumerate([1, 4]):
                ood = req.split == "dev" and i == 1
                magnitude = (0.75 if k == 1 else 0.375) if ood else (1.0 if k == 1 else 0.5)
                sign = -1 if (i + j + req.index) % 2 else 1
                # Random and discovery-selected proposals have the same layer, strength and size.
                candidates = ranked[:k] if guided else sorted(rng.sample(pool, k))
                cols = sorted(candidates)
                if len(cols) != k:
                    raise ValueError("insufficient disjoint units")
                allowed = False
                rejected = []
                for _ in range(8):
                    f = round(1.0 + sign * magnitude, 9)
                    patch = scale(layer, cols, f)
                    try:
                        audit = subject.validate(patch)
                    except InvalidPatch as e:
                        rejected.append(dict(factor=f, reason=str(e)))
                        magnitude /= 2
                    else:
                        allowed = True
                        break
                if not allowed:
                    raise ValueError("no legal strength")
                ev = evidence(store, layer, cols)
                designs.append(
                    dict(
                        patch=patch,
                        intervention_hash=digest(patch),
                        family="single" if k == 1 else "group",
                        source="guided" if guided else "random",
                        probability=None if guided else 1 / comb(len(pool), k),
                        layer=layer,
                        k=k,
                        factor=f,
                        ood=ood,
                        columns=cols,
                        evidence=ev,
                        audit=audit,
                        rejected=rejected,
                    )
                )
    designs.append(
        dict(
            source="control",
            family="identity",
            patch=[],
            intervention_hash=digest([]),
            layer=-1,
            k=0,
            columns=[],
            factor=1.0,
            ood=False,
            evidence={},
        )
    )
    # No proposal may read outcomes on the measurement panel.
    before = run("stock", subject.margins, cases)
    stock = run("generate", subject.generate, cases)
    for d in designs:
        d["after"] = run("edit", subject.margins, cases, d["patch"])
        d["answers"] = run("generate", subject.generate, cases, d["patch"])
    # Reapply in reverse traversal after intervening operations, with identical batch layout.
    before2 = run("stock_repeat", subject.margins, cases)
    for d in reversed(designs):
        d["after2"] = run("edit_repeat", subject.margins, cases, d["patch"])
    rows = []
    for i, d in enumerate(designs):
        after, after2, answers = (d.pop(name) for name in ("after", "after2", "answers"))
        examples = [
            dict(
                prompt=c.prompt,
                channel=channel,
                source=c.source,
                skill=req.task if channel == "target" else req.protected,
                before=a,
                after=b,
                repeat_before=ar,
                repeat_after=br,
                stock_hit=exact(c, s),
                edited_hit=exact(c, t),
            )
            for c, channel, a, b, ar, br, s, t in zip(
                cases, channels, before, after, before2, after2, stock, answers, strict=True
            )
        ]
        rows.append(
            dict(
                id=f"{req.id}-{i}",
                request_id=req.id,
                task=req.task,
                split=req.split,
                instruction=req.instruction,
                subject=info["subject"],
                examples=examples,
                exploratory=True,
                **d,
            )
        )
    return dict(
        rows=rows,
        request=asdict(req),
        costs=costs,
        reads=store.budget.record(),
        seconds=monotonic() - start,
        discovery_sources=[c.source for c in discovery],
    )


def collect_block(subject, info, out, draws):
    root = Path(out)
    lock(root / "design.json", dict(info=info, draws=draws, version=VERSION))
    hashes = {}
    for draw in draws:
        req = Request(**draw)
        if (
            req.split not in ("train", "dev")
            or req != requests(req.split, req.seed, req.index + 1, [req.task])[-1]
        ):
            raise ValueError("invalid exploratory split or request")
        file = root / (req.id + ".json")
        if not file.exists():
            write(file, _measure(subject, req, info), immutable=True)
        hashes[req.id] = digest(read(file))
    return hashes


def collect(client, out, seed=91237, train=4, dev=2):
    """Run on Colab in small resumable blocks, never open confirmatory panels."""
    import tempfile

    root = Path(out)
    import uuid

    info = client.call("rendering", chat=True)
    # Each new local run has its own remote namespace. Only retries from
    # that same run may reuse a Colab block.
    nonce = root / "collection-id.json"
    if not nonce.exists():
        lock(nonce, {"id": uuid.uuid4().hex})
    run_id = read(nonce)["id"]
    draws = requests("train", seed, train) + requests("dev", seed + 1, dev)
    check_sources(draws, kinds=tuple(SIZES), sizes=SIZES)
    design = dict(info=info, draws=draws, version=VERSION, sizes=SIZES, exploratory=True)
    lock(root / "design.json", design)
    hashes = {}
    for i in range(0, len(draws), 4):
        part = draws[i : i + 4]
        name = f"block-{i:04d}"
        folder = root / name
        if not folder.exists():
            remote = f"/content/bank-effects-{digest([design, run_id])[:16]}-{i}"
            t = monotonic()
            receipts = client.call("effects", draws=[asdict(r) for r in part], out=remote)
            with tempfile.TemporaryDirectory(dir=root) as temp:
                dest = Path(temp) / "block"
                client.download(remote, dest)
                if {r.id: digest(read(dest / (r.id + ".json"))) for r in part} != receipts:
                    raise ValueError("corrupt transfer")
                lock(dest / "receipt.json", dict(hashes=receipts, seconds=monotonic() - t))
                dest.rename(folder)
        receipt = read(folder / "receipt.json")
        hashes.update(receipt["hashes"])
        print(name, round(receipt["seconds"], 1), "seconds", flush=True)
    lock(root / "manifest.json", dict(hashes=hashes, design=digest(design)))
    return load_rows(root)


def load_rows(root):
    root = Path(root)
    design = read(root / "design.json")
    manifest = read(root / "manifest.json")
    if (
        not design.get("exploratory")
        or design["version"] != VERSION
        or manifest["design"] != digest(design)
    ):
        raise ValueError("wrong or changed exploratory data")
    data = {"train": [], "dev": []}
    for i, r in enumerate(design["draws"]):
        block = read(root / f"block-{i // 4 * 4:04d}" / (r["id"] + ".json"))
        if digest(block) != manifest["hashes"][r["id"]] or block["request"] != r:
            raise ValueError("changed measurement block")
        data[r["split"]].extend(block["rows"])
    return data["train"], data["dev"]


def local_blocks(subject, root, info, seed=91237, train=4, dev=2):
    """Offline fallback, keep each hardware configuration in its own locked bank."""
    root = Path(root)
    draws = requests("train", seed, train) + requests("dev", seed + 1, dev)
    check_sources(draws, kinds=tuple(SIZES), sizes=SIZES)
    design = dict(info=info, draws=draws, version=VERSION, sizes=SIZES, exploratory=True)
    lock(root / "design.json", design)
    hashes = {}
    for i in range(0, len(draws), 4):
        start = monotonic()
        dest = root / f"block-{i:04d}"
        group = collect_block(subject, info, dest, [asdict(x) for x in draws[i : i + 4]])
        if not (dest / "receipt.json").exists():
            lock(dest / "receipt.json", dict(hashes=group, seconds=monotonic() - start))
        if read(dest / "receipt.json")["hashes"] != group:
            raise ValueError("changed local block")
        hashes.update(group)
        print(dest, round(monotonic() - start, 1), flush=True)
    lock(root / "manifest.json", dict(hashes=hashes, design=digest(design)))
    return load_rows(root)
