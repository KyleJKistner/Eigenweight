"""Stable identities and crash-safe writes for experimental artifacts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from dataclasses import asdict, is_dataclass


def canonical(x):
    def encode(obj):
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "item"):
            return obj.item()
        raise TypeError(str(type(obj)))

    return json.dumps(
        x,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        default=encode,
        separators=(",", ":"),
    )


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def seedof(*parts):
    return int(digest(parts)[:15], 16)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj, *, immutable=False, lines=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            for row in obj if lines else [obj]:
                f.write(canonical(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if immutable:
                os.link(f.name, path)
            else:
                os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def lock(path, obj):
    try:
        write(path, obj, immutable=True)
    except FileExistsError:
        if digest(read(path)) != digest(obj):
            raise ValueError(f"Run configuration changed. Use a new directory: {path}")
