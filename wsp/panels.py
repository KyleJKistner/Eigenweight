"""Offline answer cache. The policy never receives a hidden prompt or label."""

import time
from pathlib import Path
from .common import digest, write, read, lock
from .scoring import exact, score
from .tasks import requests, panels, NAMES

QWEN_SHA = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
PILOT_SEED = 43127


def evaluate(model, group, patch=None):
    start = time.monotonic()
    flat = [c for k in NAMES for c in group[k]]
    generated = model.generate(flat, patch=patch)
    if len(generated) != len(flat):
        raise RuntimeError("incomplete generation")
    cursor = iter(generated)
    hits = {k: [exact(c, next(cursor)) for c in group[k]] for k in NAMES}
    return dict(
        hits=hits, answers=generated, panel_hash=digest(group), seconds=time.monotonic() - start
    )


def cached(model, group, directory, key, patch=None):
    path = Path(directory) / (key + ".json")
    if not path.exists():
        record = evaluate(model, group, patch)
        write(path, dict(**record, patch_hash=digest(patch)), immutable=True)
        return record
    row = read(path)
    if row["patch_hash"] != digest(patch) or row["panel_hash"] != digest(group):
        raise ValueError(f"configuration mismatch in {path}")
    return row


def stock_run(path, out, device, batch_size, seed=PILOT_SEED):
    import hashlib
    from .subject import Subject

    with (Path(path) / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != QWEN_SHA:
            raise ValueError("expected pinned Qwen3-0.6B checkpoint")
    draws = requests("dev", seed)
    lock(
        Path(out) / "design.json",
        dict(
            subject=QWEN_SHA,
            seed=seed,
            requests=draws,
            batch_size=batch_size,
            device=device,
            max_new_tokens=8,
            decoder="greedy-first-line",
            sizes=[128, 256, 256],
            parser="trim-exact",
            practice=[8, 4, 4],
        ),
    )
    m = Subject(path, device=device, batch_size=batch_size, max_new_tokens=8)
    for r in draws:
        record = cached(m, panels(r), out, r.id)
        print(
            r.id,
            round(record["seconds"], 2),
            score(record["hits"], status="keep")["stock"],
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=PILOT_SEED)
    stock_run(**{("path" if k == "model" else k): v for k, v in vars(p.parse_args()).items()})
