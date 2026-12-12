"""Batched, forward-only evaluation of one frozen signal checkpoint.

The SDK can split a logical forward into several transport requests. The caller
owns the experiment and checkpoint lock. Reuse a cache only for that endpoint.
"""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np

from .common import digest, lock, read
from .weight_signal import compare, inputs

TREATMENTS = ("correct", "swapped", "masked")


def _bind(root, backend, client, panel_hash, scale):
    """Keep the cache valid across changes in batch size or treatment subset."""
    from .forecast import _probes, probe_tokens

    design = root / "design.json"
    if design.exists():
        endpoint = read(design)
        if endpoint["panels"] != panel_hash or endpoint["scale"] != scale.tolist():
            raise ValueError("cache disagrees with the frozen endpoint")
    else:
        # Standalone use outside signal_run. A training client ID may change on
        # restart, so prefer the caller's stable checkpoint URI when available.
        endpoint = {"model_id": getattr(client, "model_id", None)}
    tokenizer = backend.fmt.tokenizer
    spec = {
        "version": 1,
        "endpoint": digest(endpoint),
        "panels": panel_hash,
        "scale": scale.tolist(),
        "model": getattr(backend.cfg, "model", None),
        "context": backend.cfg.context,
        "pair": probe_tokens(tokenizer),
        "suffix": _probes(tokenizer, 1),
    }
    lock(root / "batch-design.json", spec)
    return digest(spec)


@dataclass(frozen=True)
class _Slice:
    panel: int
    offset: int
    path: Path | None
    key: str
    binding: str

    def place(self, output, values):
        batch = np.asarray(values)
        if batch.shape != (4, 2) or batch.dtype.kind not in "iuf" or not np.isfinite(batch).all():
            raise ValueError("invalid frozen signal batch")
        output[self.panel, self.offset : self.offset + 4] = batch

    def restore(self, output):
        if self.path is None or not self.path.is_file():
            return False
        item = read(self.path)
        # Earlier four-candidate shards have the same key and hash, without
        # the optional endpoint binding added by this writer.
        if (
            item.get("inputs") != self.key
            or item.get("binding", self.binding) != self.binding
            or item.get("hash") != digest(item.get("predictions"))
        ):
            raise ValueError("changed signal readout batch")
        self.place(output, item["predictions"])
        return True


def _forward(backend, client, treatment, pending, data, positions, output, scale):
    from .signal_run import _values

    begin = monotonic()
    raw = client.forward(data, "cross_entropy").result()
    backend.charge(
        "check_" + treatment,
        forward=sum(d.model_input.length for d in data),
        candidate_rows=len(data),
        seconds=monotonic() - begin,
    )
    if len(raw.loss_fn_outputs) != len(data):
        raise ValueError("wrong number of frozen forward outputs")
    logps = [r["logprobs"].to_torch() for r in raw.loss_fn_outputs]
    values = _values(logps, positions).detach().cpu().numpy() * scale
    if values.shape != (len(data), 2) or not np.isfinite(values).all():
        raise ValueError("invalid frozen forward predictions")
    # The SDK concatenates chunk results in submission order. Restore each
    # four-row subrange to its original coordinates, including gaps on resume.
    for slot, batch in zip(pending, values.reshape(-1, 4, 2), strict=True):
        slot.place(output, batch)
        if slot.path is not None:
            preds = batch.tolist()
            lock(
                slot.path,
                {
                    "inputs": slot.key,
                    "binding": slot.binding,
                    "predictions": preds,
                    "hash": digest(preds),
                },
            )


def measure(backend, client, groups, scale, *, cache=None, rows_per_call=32, treatments=TREATMENTS):
    """Return signal_run.measure's schema without changing any optimizer steps.

    Group requests within treatment. Rows per call must be a positive multiple
    of the original four-row cache unit. The default uses at most 131,072 input
    positions at a 4,096-token context. Only newly executed forwards are charged.
    """
    from .signal_run import _batch

    if type(rows_per_call) is not int or rows_per_call < 4 or rows_per_call % 4:
        raise ValueError("rows_per_call must be a positive multiple of four")
    treatments = tuple(treatments)
    if (
        not treatments
        or len(set(treatments)) != len(treatments)
        or not set(treatments).issubset(TREATMENTS)
    ):
        raise ValueError("expected unique known treatments")
    groups = list(groups)
    if not groups or any(len(g["rows"]) != 8 for g in groups):
        raise ValueError("expected complete eight-candidate panels")
    scale = np.asarray(scale)
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("expected two positive finite scales")
    panel_hash = digest(groups)
    if cache is not None:
        cache = Path(cache)
        scope = _bind(cache, backend, client, panel_hash, scale)
    predictions = {}
    for treatment in treatments:
        output = np.full((len(groups), 8, 2), np.nan)
        pending, data, positions = [], [], []
        for j, group in enumerate(groups):
            rows = inputs(group, backend.fmt.tokenizer, treatment)
            datums, pos, _ = _batch(backend, rows)
            for i in (0, 4):
                path, key, binding = None, "", ""
                if cache is not None:
                    path = cache / treatment / f"{j:04d}-{i}.json"
                    key = digest([rows[i : i + 4], pos[i : i + 4], list(scale)])
                    binding = digest([scope, treatment, j, i, key])
                slot = _Slice(j, i, path, key, binding)
                if slot.restore(output):
                    continue
                pending.append(slot)
                data.extend(datums[i : i + 4])
                positions.extend(pos[i : i + 4])
                if len(data) == rows_per_call:
                    _forward(backend, client, treatment, pending, data, positions, output, scale)
                    pending, data, positions = [], [], []
        if pending:
            _forward(backend, client, treatment, pending, data, positions, output, scale)
        predictions[treatment] = output.tolist()
    return {
        "ids": [g["request"] for g in groups],
        "panel_hash": panel_hash,
        "loss": compare(groups, predictions),
        "predictions": predictions,
    }
