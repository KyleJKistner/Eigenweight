"""Within-checkpoint test of signed weights. No SDK, model or service on import."""

from dataclasses import replace
from functools import lru_cache
from random import Random
import re
import numpy as np

from . import tasks
from .common import digest, seedof
from .interface import Budget, Store, down, scale

SEED = 773
SIZES = {"train": 1024, "dev": 64, "confirm": 256}  # panels of eight units
WIDTH = 1024
ROLES = ("gate", "up", "down")


@lru_cache(maxsize=1)
def design():
    """Reserve disjoint units including replacements. Never touch private test tasks."""
    rng = Random(seedof("weight-signal-v1", SEED))
    layers = rng.sample(range(28), 28)
    pools = {i: rng.sample(range(3072), 3072) for i in layers}
    result = {}
    for name, count in SIZES.items():
        split = "train" if name == "train" else "dev"
        offset = SIZES["dev"] // 4 if name == "confirm" else 0
        by_task = [
            tasks.requests(split, SEED, offset + count // 4, (task,))[offset:]
            for task in tasks.TASKS
        ]
        groups = []
        for j, quartet in enumerate(zip(*by_task, strict=True)):
            for k, request in enumerate(quartet):
                layer = layers[(j + 7 * k + offset) % 28]
                units = tuple(pools[layer].pop() for _ in range(16))
                groups.append((request, layer, units))
        result[name] = tuple(groups)
    return result


def contrast(skill, case):
    """Only the exploratory margin panel changes. Exact-match benchmarks stay intact."""
    if skill in ("carry", "nocarry"):
        alt = str(int(case.answer) + (-10 if skill == "carry" else 10))
    elif skill == "substitute":
        match = re.fullmatch(r"Replace (.) with (.) in (.{5}):", case.prompt)
        if not match or match[3].replace(match[1], match[2]) != case.answer:
            raise ValueError("unknown substitution format")
        alt = match[3]
    elif skill == "copy":
        i = seedof("copy-foil", case.source) % len(case.answer)
        alt = case.answer[:i] + ("X" if case.answer[i] != "X" else "Y") + case.answer[i + 1 :]
    else:
        alt = case.alternative
    if alt == case.answer:
        raise ValueError("degenerate contrast")
    return replace(case, alternative=alt)


def probes(request):
    groups = tasks.panels(request, "margin", sizes=(8, 0, 4))
    return [contrast(request.task, c) for c in groups["target"]] + [
        contrast(request.protected, c) for c in groups["protected"]
    ]


def encode(linked):
    """Nine ordered levels, step 0.75 RMS, clipped at ±3 RMS. Store all three scales."""
    if (
        tuple(s["role"] for s in linked) != ROLES
        or len({(s["layer"], s["unit"], s["link"]) for s in linked}) != 1
    ):
        raise ValueError("expected one complete linked triplet")
    v = np.asarray([s["values"] for s in linked], dtype=np.float64)
    if v.shape != (3, WIDTH) or not np.isfinite(v).all():
        raise ValueError("unexpected projection width or nonfinite values")
    rms = np.sqrt(np.mean(v**2, axis=1))
    z = v / np.where(rms > 0, rms, 1)[:, None]
    q = np.clip(np.rint(z / 0.75), -4, 4).astype(np.int16) + 4
    return rms.tolist(), ["".join(map(str, row.tolist())) for row in q]


def _margins(subject, cases, patch=None):
    m = np.asarray(subject.margins(cases, patch), dtype=np.float64)
    if m.shape != (12,) or not np.isfinite(m).all():
        raise ValueError("invalid subject margins")
    return m


def panel(subject, split, index):
    """The caller supplies the original Verifier or its chat wrapper."""
    from .patches import InvalidPatch

    request, layer, units = design()[split][index]
    cases = probes(request)
    store = Store(subject, Budget())
    if store.shapes[down(layer)] != (1024, 3072):
        raise ValueError("requires the pinned Qwen3-0.6B dimensions")
    clean = _margins(subject, cases)
    rows, rejected = [], []
    for unit in units:
        patch = scale(layer, [unit], 0.5)
        try:
            changed = _margins(subject, cases, patch)  # applied() validates and restores
        except InvalidPatch as exc:
            rejected.append([unit, str(exc)])
            continue
        rms, directions = encode(store.linked(layer, unit))
        rows.append(
            dict(unit=unit, rms=rms, directions=directions, changes=(changed - clean).tolist())
        )
        if len(rows) == 8:
            break
    if len(rows) != 8:
        raise ValueError("too few legal candidates, inspect rejected units")
    return dict(
        split=split,
        index=index,
        request=request.id,
        layer=layer,
        task=request.task,
        protected=request.protected,
        case_hash=digest(cases),
        rows=rows,
        rejected=rejected,
        clean=clean.tolist(),
    )


def validate(group, split, index):
    req, layer, reserved = design()[split][index]
    if (
        group["split"],
        group["index"],
        group["layer"],
        group["request"],
        group["task"],
        group["protected"],
        group["case_hash"],
    ) != (split, index, layer, req.id, req.task, req.protected, digest(probes(req))):
        raise ValueError("panel mismatch")
    clean = np.asarray(group["clean"], dtype=float)
    if clean.shape != (12,) or not np.isfinite(clean).all():
        raise ValueError("invalid baseline measurements")
    rejected = set(x[0] for x in group["rejected"])
    if len(rejected) != len(group["rejected"]) or not rejected.issubset(
        reserved[: 8 + len(rejected)]
    ):
        raise ValueError("invalid rejection list")
    if (
        not rejected <= set(reserved)
        or [r["unit"] for r in group["rows"]] != [u for u in reserved if u not in rejected][:8]
        or len(group["rows"]) != 8
    ):
        raise ValueError("wrong candidates")
    for r in group["rows"]:
        if (
            len(r["directions"]) != 3
            or any(not re.fullmatch("[0-8]{1024}", s) for s in r["directions"])
            or len(r["rms"]) != 3
            or min(r["rms"]) < 0
            or len(r["changes"]) != 12
            or not np.isfinite(r["rms"] + r["changes"]).all()
        ):
            raise ValueError("bad measurement")


def targets(group, half=None):
    """One target and one protection delta per candidate. Split halves check repeatability."""
    x = np.asarray([row["changes"] for row in group["rows"]])
    if half not in (None, 0, 1):
        raise ValueError("invalid half")
    sl = slice(None) if half is None else slice(half, None, 2)
    return np.column_stack([x[:, :8][:, sl].mean(1), x[:, 8:][:, sl].mean(1)])


def partners(group):
    """No fixed points. Pair whole triplets by similar log scales, ignoring labels."""
    z = np.log(np.maximum([r["rms"] for r in group["rows"]], 1e-12))
    result = [None] * 8
    left = set(range(8))
    while left:
        _, i, j = min((np.sum((z[a] - z[b]) ** 2), a, b) for a in left for b in left if a < b)
        result[i], result[j] = j, i
        left.difference_update((i, j))
    return result


def encode_ids(tokenizer, text):
    if hasattr(tokenizer, "encode_ordinary"):
        return list(tokenizer.encode_ordinary(text))
    return list(tokenizer.encode(text, add_special_tokens=False))


def inputs(group, tokenizer, treatment="correct"):
    """Context contains only task, layer, fixed edit, roles, scales and ordered values."""
    if treatment not in ("correct", "swapped", "masked"):
        raise ValueError("unknown treatment")
    codes = [encode_ids(tokenizer, str(i)) for i in range(9)]
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 9:
        raise ValueError("need nine atomic digits")
    flat = [int(c[0]) for c in codes]
    req, layer, _ = design()[group["split"]][group["index"]]
    before = encode_ids(
        tokenizer,
        req.instruction + f" Layer {layer}. "
        "One MLP unit. Digits 0..8 mean -3..+3 RMS. 4 means zero.",
    )
    action = encode_ids(
        tokenizer,
        "\nHalve this unit's output. Predict mean change in target and protected answer margins.",
    )
    swap = partners(group)
    data = []
    for i, own in enumerate(group["rows"]):
        donor = group["rows"][swap[i] if treatment == "swapped" else i]
        tokens = list(before)
        for role, rms, v in zip(ROLES, own["rms"], donor["directions"], strict=True):
            tokens.extend(encode_ids(tokenizer, f"\n{role} rms={rms:.6g}\n"))
            tokens.extend(
                [flat[4]] * WIDTH if treatment == "masked" else [flat[ord(c) - 48] for c in v]
            )
        data.append(dict(prefix_ids=tokens, action_ids=action))
    return data


def compare(groups, predictions):
    """Keep paired losses per panel. The evaluator never sends labels to the encoder."""
    y = np.stack([targets(g) for g in groups])
    result = {}
    for name, values in dict(predictions, zero=np.zeros_like(y)).items():
        p = np.asarray(values, dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("bad prediction panel")
        residual = p - y
        # Candidate differences remove task and layer offsets shared by all eight.
        centered = residual - residual.mean(axis=1, keepdims=True)
        result[name] = dict(
            mse=(residual**2).mean(1).tolist(),
            centered_mse=(centered**2).mean(1).tolist(),
            picked=y[np.arange(len(y)), np.argmax(p[:, :, 0], axis=1)].tolist()
            if name != "zero"
            else y.mean(axis=1).tolist(),
        )
    return result
