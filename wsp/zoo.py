"""Public checkpoints as banks of MLP units. No SDK, subject service or network on import.

A unit is one hidden neuron: the row it reads the residual stream with, its bias and the
column it writes back. Units of one layer can be reordered without changing the network,
so a unit is the smallest chunk whose internal order means anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

from .common import read, write

HUB = "https://huggingface.co/{repo}/resolve/main/pytorch_model.bin"
# Read and write projections of one feed-forward block, by parameter name.
PAIRS = (
    ("intermediate.dense", "output.dense"),
    ("ffn.lin1", "ffn.lin2"),
    ("mlp.c_fc", "mlp.c_proj"),
    ("DenseReluDense.wi", "DenseReluDense.wo"),
    ("fc1", "fc2"),
    ("ff.layer_1", "ff.layer_2"),
    ("ffn", "ffn_output"),
)
MINIATURES = tuple(
    f"google/bert_uncased_L-{depth}_H-{width}_A-{width // 64}"
    for width in (128, 256, 512, 768)
    for depth in (2, 4, 6, 8, 10, 12)
)
# Never trained on: one miniature per width, then four recipes no training set contains.
NEW = tuple(MINIATURES[i] for i in (2, 10, 13, 21))
FAMILIES = ("gpt2", "t5-small", "xlnet-base-cased", "google/electra-small-discriminator")
# Independently trained checkpoints from other recipes, added to training in this order.
EXTRA = (
    "openai-gpt",
    "roberta-base",
    "Helsinki-NLP/opus-mt-en-de",
    "facebook/bart-base",
    "bert-base-cased",
    "microsoft/MiniLM-L12-H384-uncased",
    "camembert-base",
    "albert-base-v2",
    "huggingface/CodeBERTa-small-v1",
    "bert-base-german-cased",
    "xlm-roberta-base",
    "Helsinki-NLP/opus-mt-fr-en",
    "bert-base-chinese",
    "dccuchile/bert-base-spanish-wwm-cased",
    "TurkuNLP/bert-base-finnish-cased-v1",
    "bert-base-uncased",
)
SEEN = tuple(m for m in MINIATURES if m not in NEW)
# Other recipes that share the miniatures' vocabulary, for views expressed in tokens.
KIN = (
    "bert-base-uncased",
    "microsoft/MiniLM-L12-H384-uncased",
    "google/electra-small-discriminator",
)
# The uncased WordPiece list: its size, and where its entries start running by frequency.
VOCAB, FREQUENT = 30522, 1996


def slug(repo):
    return repo.replace("/", "__")


def _order(name):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name)]


def units(state):
    """Pair each read projection with its write projection as [units, width] arrays."""
    layers = []
    for name in sorted(state, key=_order):
        for src, dst in PAIRS:
            if not name.endswith("." + src + ".weight"):
                continue
            stem = name[: -len(src + ".weight")]
            other = stem + dst + ".weight"
            if other not in state:
                continue
            r = np.asarray(state[name], dtype=np.float32)
            w = np.asarray(state[other], dtype=np.float32)
            if r.ndim != 2 or w.shape not in (r.shape, r.shape[::-1]) or r.shape[0] == r.shape[1]:
                raise ValueError(f"unexpected feed-forward shapes at {name}")
            # Hidden width exceeds residual width in every supported block.
            r = r if r.shape[0] > r.shape[1] else r.T
            w = w if w.shape[0] > w.shape[1] else w.T
            bias = state.get(stem + src + ".bias")
            if bias is not None:
                bias = np.asarray(bias, dtype=np.float32)
                if bias.shape != (len(r),):
                    raise ValueError(f"unexpected bias shape at {name}")
            if not (np.isfinite(r).all() and np.isfinite(w).all()):
                raise ValueError(f"nonfinite weights at {name}")
            layers.append(dict(name=stem.rstrip("."), read=r, write=w, bias=bias))
            break
    if not layers or len({x["read"].shape[1] for x in layers}) != 1:
        raise ValueError("expected feed-forward blocks sharing one residual width")
    return layers


def lexicon(state, width):
    """Token embeddings in residual coordinates, or None when the checkpoint has no table.

    A table narrower than the residual stream passes through the checkpoint's own projection.
    """
    names = [k for k in state if k.endswith("word_embeddings.weight")]
    if len(names) != 1 or np.ndim(state[names[0]]) != 2:
        return None
    table = np.asarray(state[names[0]], dtype=np.float32)
    if table.shape[1] != width:
        maps = [k for k in state if k.endswith("embeddings_project.weight")]
        if len(maps) != 1 or np.shape(state[maps[0]]) != (width, table.shape[1]):
            return None
        table = table @ np.asarray(state[maps[0]], dtype=np.float32).T
    return table if np.isfinite(table).all() else None


def load_state(path):
    """Tensors only. A pickle is opened with the restricted unpickler."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return load_file(path)
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.float().numpy() for k, v in state.items() if hasattr(v, "numpy")}


def extract(source, out, repo):
    """Write one float32 array per projection, memory-mappable, beside a manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = load_state(source)
    layers = units(state)
    rows = []
    for i, layer in enumerate(layers):
        np.save(out / f"r{i:02d}.npy", layer["read"])
        np.save(out / f"w{i:02d}.npy", layer["write"])
        if layer["bias"] is not None:
            np.save(out / f"b{i:02d}.npy", layer["bias"])
        rows.append(
            dict(name=layer["name"], units=len(layer["read"]), bias=layer["bias"] is not None)
        )
    sha = hashlib.sha256()
    with open(source, "rb") as f:
        while block := f.read(1 << 22):
            sha.update(block)
    width = int(layers[0]["read"].shape[1])
    table = lexicon(state, width)
    if table is not None:
        np.save(out / "e.npy", table)
    vocab = 0 if table is None else len(table)
    meta = dict(repo=repo, width=width, layers=rows, vocab=vocab, sha256=sha.hexdigest())
    write(out / "meta.json", meta)
    return meta


def fetch(repo, root, template=HUB):
    """Download into an otherwise empty directory, extract, then drop the pickle."""
    root = Path(root)
    out = root / "units" / slug(repo)
    if (out / "meta.json").exists():
        return read(out / "meta.json")
    raw = root / "raw" / slug(repo)
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / "pytorch_model.bin"
    url = template.format(repo=repo, flat=repo + "-" if "/" not in repo else repo + "/")
    urllib.request.urlretrieve(url, target)
    meta = extract(target, out, repo)
    target.unlink()
    return meta


class Bank:
    """Memory-mapped view of extracted checkpoints. Arrays load on first use."""

    def __init__(self, root, repos):
        self.root = Path(root) / "units"
        self.repos = tuple(repos)
        self.meta = {r: read(self.root / slug(r) / "meta.json") for r in self.repos}
        self._basis, self._lexicon = {}, {}

    def layers(self, repo):
        return range(len(self.meta[repo]["layers"]))

    def count(self, repo, layer=None):
        rows = self.meta[repo]["layers"]
        return sum(x["units"] for x in rows) if layer is None else rows[layer]["units"]

    def array(self, repo, layer, role):
        path = self.root / slug(repo) / f"{role}{layer:02d}.npy"
        return np.load(path, mmap_mode="r") if path.exists() else None

    def depth(self, repo, layer):
        n = len(self.meta[repo]["layers"])
        return layer / (n - 1) if n > 1 else 0.0

    def basis(self, repo):
        """Principal axes of everything the feed-forward blocks read or write.

        The residual coordinates of a checkpoint are close to an arbitrary choice. This
        frame is fixed by the weights alone, shared by every layer, and ordered by energy.
        """
        if repo not in self._basis:
            d = self.meta[repo]["width"]
            gram = np.zeros((d, d))
            for layer in self.layers(repo):
                for role in "rw":
                    x = np.asarray(self.array(repo, layer, role), dtype=np.float64)
                    gram += x.T @ x
            energy, axes = np.linalg.eigh(gram)
            self._basis[repo] = axes[:, ::-1].astype(np.float32), energy[::-1] / energy.sum()
        return self._basis[repo]

    def lexicon(self, repo, count):
        """Unit directions of the `count` most frequent vocabulary entries, mean removed.

        Unlike residual coordinates, these mean the same thing in every checkpoint that
        shares the vocabulary.
        """
        if (repo, count) not in self._lexicon:
            if self.meta[repo].get("vocab") != VOCAB:
                raise ValueError(f"{repo} does not carry the shared vocabulary")
            table = np.load(self.root / slug(repo) / "e.npy", mmap_mode="r")
            rows = np.asarray(table[FREQUENT : FREQUENT + count], dtype=np.float64)
            rows = rows - rows.mean(0)
            self._lexicon[repo, count] = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        return self._lexicon[repo, count]


def main(argv=None):
    p = argparse.ArgumentParser(description="Fetch public checkpoints and keep their MLP units")
    p.add_argument("--root", required=True)
    p.add_argument("--repos", nargs="+", default=MINIATURES + FAMILIES + EXTRA)
    p.add_argument(
        "--template",
        default=HUB,
        help="URL with {repo}, or {flat} for mirrors that name root models repo-pytorch_model.bin",
    )
    args = p.parse_args(argv)
    for repo in args.repos:
        meta = fetch(repo, args.root, args.template)
        print(json.dumps(dict(repo=repo, width=meta["width"], layers=len(meta["layers"]))))


if __name__ == "__main__":
    main()
