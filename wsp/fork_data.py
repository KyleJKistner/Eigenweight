"""Repeated prompt panels on a single subject. No hosted programmer dependencies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import numpy as np

from .common import read, lock, digest
from .panels import QWEN_SHA
from .precision import validate, expanded_cases, targets, reliability, compare_precision
from .weight_signal import design, targets as base_targets

STUDY = "exploratory_fp32_fork_v1"
FOLDS = 4
# Shards are balanced quartets. Measure folds in a single call on each precision.
SHARDS = (
    ("train", 0, "float32"),
    ("train", 8, "float32"),
    ("dev", 0, "float32"),
    ("train", 0, "float16"),
)


def _settings(machine, split, start, dtype):
    return dict(machine=machine, split=split, start=start, folds=FOLDS, compute_dtype=dtype)


def _file(root, split, start, dtype):
    return Path(root) / f"{split}-{start:04d}-{dtype}.json"


def _check(rows, split, start):
    for i, row in zip(range(start, start + 8), rows, strict=True):
        validate(row, split, i, FOLDS)


def _load(root, machine, split, start, dtype):
    row = read(_file(root, split, start, dtype))
    if digest([_settings(machine, split, start, dtype), row["panels"]]) != row["hash"]:
        raise ValueError("measurement digest mismatch")
    _check(row["panels"], split, start)
    return row["panels"]


def _validate_machine(info):
    if (
        info["subject"] != QWEN_SHA
        or info["rendering"] != "chat"
        or info["dtype"] != "float16"
        or info["device"] != "cuda"
        or info["batch_size"] < 12 * FOLDS
        or "A100" not in info["gpu"]
    ):
        raise ValueError("need pinned chat Qwen on A100 with matched batches")


def collect(client, root):
    root = Path(root)
    info = client.call("rendering", chat=True)
    _validate_machine(info)
    design_path = root / "design.json"
    if not design_path.exists():
        lock(design_path, dict(study=STUDY, info=info, nonce=uuid4().hex))
    spec = read(design_path)
    if spec["info"] != info or spec["study"] != STUDY:
        raise ValueError("different study or device")
    for split, start, dtype in SHARDS:
        dest = _file(root, split, start, dtype)
        if not dest.exists():
            t = monotonic()
            settings = _settings(info, split, start, dtype)
            remote = "/content/bank-precision-" + digest([spec, settings])[:24]
            signature = client.call(
                "precision", out=remote, split=split, start=start, folds=FOLDS, dtype=dtype
            )
            with TemporaryDirectory() as temp:
                client.download(remote, temp)
                rows = read(Path(temp) / "panels.json")
                if read(Path(temp) / "settings.json") != settings or signature != digest(rows):
                    raise ValueError("changed transfer")
            _check(rows, split, start)
            lock(dest, dict(panels=rows, hash=digest([settings, rows]), seconds=monotonic() - t))
        _load(root, info, split, start, dtype)
        print(split, start, dtype, "complete", flush=True)
    load(root)


def collapse(group):
    """Map 4 x (8 target, 4 guard) to 12 fold means, preserving both aggregate targets."""

    def reduce(values):
        return np.array(values, dtype=float).reshape(FOLDS, 12).mean(0).tolist()

    rows = [dict(r, changes=reduce(r["changes"])) for r in group["rows"]]
    packed = dict(
        group,
        rows=rows,
        clean=reduce(group["clean"]),
        folds=FOLDS,
        aggregation="fold_means",
        measurement_sha256=digest(group),
    )
    if not np.allclose(targets(group), base_targets(packed), rtol=0, atol=1e-12):
        raise ValueError("changed channel targets")
    return packed


def load(root):
    spec = read(Path(root) / "design.json")
    if spec["study"] != STUDY:
        raise ValueError("expected a separate exploratory bank")
    info = spec["info"]
    _validate_machine(info)
    a, b, held, low = [_load(root, info, *args) for args in SHARDS]
    train = a + b
    source = set()
    locations = set()
    for g in train + held:
        req = design()[g["split"]][g["index"]][0]
        for c in expanded_cases(req, FOLDS):
            if c.source in source:
                raise ValueError("reused prompt source")
            source.add(c.source)
        for r in g["rows"]:
            coord = (g["layer"], r["unit"])
            if coord in locations:
                raise ValueError("reused unit")
            locations.add(coord)
    summary = dict(
        study=STUDY,
        training=reliability(train),
        held_out=reliability(held),
        precision=compare_precision(a, low),
        fp16=reliability(low),
        paired_fp32=reliability(a),
        unique_sources=len(source),
        unique_units=len(locations),
    )
    lock(Path(root) / "reliability.json", summary)
    return list(map(collapse, train)), list(map(collapse, held))


def _collect_local(path, root, dtype, counts):
    """Use the same checked model and batch layout for either local dtype."""
    from .precision import expanded_panel
    from .rendering import ChatSubject, fingerprint
    from .verifier import Verifier

    if fingerprint(path) != QWEN_SHA:
        raise ValueError("expected pinned Qwen")
    with Verifier(path, device="cpu", dtype=dtype, batch_size=64, max_new_tokens=8) as v:
        subject = ChatSubject(v)
        lock(
            root / "design.json",
            dict(subject=QWEN_SHA, config=v.spec, folds=FOLDS, split="train", rendering="chat"),
        )
        for split, n in counts:
            for i in range(n):
                file = root / (f"{i}.json" if split == "train" else f"dev-{i}.json")
                if not file.exists():
                    t = monotonic()
                    group = expanded_panel(subject, split, i, FOLDS)
                    lock(file, dict(panel=group, seconds=monotonic() - t))
                validate(read(file)["panel"], split, i, FOLDS)
                print(split, i, flush=True)


def collect_cpu(path, root):
    """Independent full-precision reference for the same draws."""
    _collect_local(path, root, "float32", (("train", 16), ("dev", 8)))
    return cpu_panels(root)


def collect_half(path, root):
    """Replay the first 64 training examples on the same CPU in half precision."""
    train, _ = cpu_panels(root / "cpu")
    out = root / "half"
    _collect_local(path, out, "float16", (("train", 8),))
    original = read(root / "cpu" / "design.json")
    if read(out / "design.json") != dict(
        original, config=dict(original["config"], dtype="float16")
    ):
        raise ValueError("precision comparison requires otherwise identical settings")
    groups = [read(out / f"{i}.json")["panel"] for i in range(8)]
    lock(out / "reliability.json", reliability(groups))
    lock(out / "compare.json", compare_precision(train[:8], groups))


def cpu_panels(root):
    spec = read(root / "design.json")
    cfg = spec["config"]
    if (
        spec["subject"] != QWEN_SHA
        or spec["rendering"] != "chat"
        or spec["folds"] != FOLDS
        or cfg["device"] != "cpu"
        or cfg["dtype"] != "float32"
        or cfg["batch_size"] != 64
    ):
        raise ValueError("wrong CPU reference")
    train = [read(root / f"{i}.json")["panel"] for i in range(16)]
    dev = [read(root / f"dev-{i}.json")["panel"] for i in range(8)]
    for split, groups in (("train", train), ("dev", dev)):
        for i, g in enumerate(groups):
            validate(g, split, i, FOLDS)
        lock(root / f"reliability-{split}.json", reliability(groups))
    lock(root / "manifest.json", dict(train=digest(train), dev=digest(dev), design=digest(spec)))
    return train, dev


def load_reference(root):
    train, dev = cpu_panels(root)
    return list(map(collapse, train)), list(map(collapse, dev))


def cross_device(root):
    """Check transfer of labels at fixed precision and unchanged input encoding."""
    cpu = cpu_panels(root / "cpu")
    bank = root / "bank"
    info = read(bank / "design.json")["info"]
    _validate_machine(info)
    a, b, dev = [_load(bank, info, *args) for args in SHARDS[:3]]
    out = {}
    for split, ref, observed in zip(("train", "dev"), cpu, (a + b, dev), strict=True):
        report = compare_precision(ref, observed)

        def visible(gs):
            for g in gs:
                for r in g["rows"]:
                    yield (r["unit"], r["directions"], [f"{k:.6g}" for k in r["rms"]])

        report["matching_evidence"] = sum(
            x == y for x, y in zip(visible(ref), visible(observed), strict=True)
        )
        report["total_candidates"] = len(ref) * 8
        out[split] = report
    lock(root / "cross-device.json", out)
    return out
