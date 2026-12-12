"""Exploratory Tinker readout. Public prompts precede per-input measurement slots."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import monotonic

import torch
import tinker

from .common import digest, lock, read, write
from .forecast import _encode, _readout, probe_tokens
from .effect_stats import compare, describe

FIELDS = ("gate", "up", "down", "gate_times_up", "cosine", "log_norm", "down_gram")


def observable(row):
    """No labels, answers, discovery scores, split, or identifiers in the model input."""
    x = {
        key: row[key] for key in ("instruction", "source", "layer", "columns", "factor", "evidence")
    }
    x["examples"] = [{k: e[k] for k in ("skill", "channel", "prompt")} for e in row["examples"]]
    if not x["examples"] or any(not e["prompt"] for e in x["examples"]):
        raise ValueError("per-example forecasts require the corresponding input")
    return x


def shuffled(rows, seed):
    """Change only linked payloads. Preserve task prompts, actions and slot counts."""
    by_shape = defaultdict(list)
    rng = Random(seed)
    for i, r in enumerate(rows):
        by_shape[(r["k"], r["source"], r["ood"])].append(i)
    donor = list(range(len(rows)))
    for ids in by_shape.values():
        rng.shuffle(ids)
        for offset in range(1, len(ids)):
            others = ids[offset:] + ids[:offset]
            if all(
                rows[i]["request_id"] != rows[j]["request_id"]
                and rows[i]["evidence"] != rows[j]["evidence"]
                for i, j in zip(ids, others)
            ):
                for i, j in zip(ids, others):
                    donor[i] = j
                break
        else:
            raise ValueError("need distinct evidence donors across requests within each stratum")
    return donor


def encode(tokenizer, x):
    # Fixed-width quantized fields. Tokenize each coordinate separately so BPE
    # cannot merge different digits between positions or change the paired budget.
    text = (
        x["instruction"] + "\nForecast signed changes in correct versus foil logit margins.\n"
        f"{x['source']} scale layer {x['layer']} units {x['columns']} by {x['factor']}.\n"
        "Linked weight projections, offset 100. Same order as units."
    )
    ids = _encode(tokenizer, text)
    for key in FIELDS:
        ids += _encode(tokenizer, "\n" + key + "=")
        for v in x["evidence"][key]:
            if type(v) != int or not -99 <= v <= 99:
                raise ValueError("expected bounded signed sketches")
            item = _encode(tokenizer, f"{100 + v:03d}")
            if len(item) != 1:
                raise ValueError(
                    "the selected tokenizer lacks single tokens for three-digit numbers"
                )
            ids.extend(item)
    positions = []
    for e in x["examples"]:
        ids += _encode(
            tokenizer, "\n" + e["channel"] + " " + e["skill"] + "\n" + e["prompt"] + "\nDelta ="
        )
        positions.append(len(ids) - 1)
    return ids, positions


def batch(backend, inputs):
    pair = probe_tokens(backend.fmt.tokenizer)
    data, where, tape = [], [], []
    for x in inputs:
        ids, positions = encode(backend.fmt.tokenizer, x)
        if len(ids) > backend.cfg.context:
            raise ValueError("input exceeds position limit")
        targets = torch.tensor(pair, dtype=torch.int64).expand(len(ids), -1).contiguous()
        data.append(
            tinker.Datum(
                model_input=tinker.ModelInput.from_ints(ids),
                loss_fn_inputs={
                    "target_tokens": targets,
                    "weights": torch.zeros_like(targets, dtype=torch.float32),
                },
            )
        )
        where.append(positions)
        tape.append(ids)
    return (
        data,
        where,
        dict(positions=sum(map(len, tape)), batch_sha256=digest([tape, where, pair])),
    )


def targets(rows):
    if any(
        r["split"] != "train" or not r["exploratory"] or r["family"] == "identity" for r in rows
    ):
        raise ValueError("only exploratory training interventions may supply gradients")
    return torch.tensor(
        [[e["after"] - e["before"] for e in r["examples"]] for r in rows], dtype=torch.float32
    )


def loss_callback(y, where):
    def loss(data, logprobs):
        z = _readout(logprobs, where)
        if z.shape != y.shape:
            raise ValueError("wrong probe alignment")
        loss = (z - y).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite intervention loss")
        return loss, {"margin_mse": float(loss.detach())}

    return loss


def update(backend, client, rows, scale):
    y = targets(rows) / scale
    data, where, item = batch(backend, [observable(r) for r in rows])
    start = monotonic()
    result = client.forward_backward_custom(data, loss_callback(y, where)).result()
    loss = float(result.metrics["margin_mse"])
    if not math.isfinite(loss):
        raise FloatingPointError("invalid Tinker loss")
    client.optim_step(backend.optimizer).result()
    elapsed = monotonic() - start
    backend.charge(
        "effect_train", train=item["positions"], forward=item["positions"], seconds=elapsed
    )
    return dict(**item, mse=loss, seconds=elapsed, ids=[r["id"] for r in rows])


def predict(backend, client, inputs, scale, size, folder):
    """No outcome fields are passed into this routine."""
    values = []
    for i in range(0, len(inputs), size):
        path = folder / f"{i:05d}.json"
        data, where, metadata = batch(backend, inputs[i : i + size])
        if not path.exists():
            start = monotonic()
            raw = client.forward(data, "cross_entropy").result()
            outputs = [o["logprobs"].to_torch() for o in raw.loss_fn_outputs]
            pred = _readout(outputs, where) * scale
            backend.charge(
                "effect_" + folder.name, forward=metadata["positions"], seconds=monotonic() - start
            )
            lock(path, dict(**metadata, values=pred.tolist()))
            print(folder.name, i + len(data), "/", len(inputs), flush=True)
        saved = read(path)
        if saved["batch_sha256"] != metadata["batch_sha256"]:
            raise ValueError("changed predictors")
        values += saved["values"]
    return values


def fit(backend, train, dev, root, *, seed=132, epochs=1, batch_size=8):
    root = Path(root)
    if epochs < 1 or batch_size < 1:
        raise ValueError("positive schedule required")
    if not all(r.get("exploratory") for r in train + dev):
        raise ValueError("wrong study")
    # Validate separation before launching. Neither dev labels nor interim metrics
    # influence training hyperparameters, data order, or the stopping point.
    from .effect_stats import _validate, _disjoint

    if _validate(train, "train") != _validate(dev, "dev"):
        raise ValueError("mismatched panels")
    _disjoint(train, dev)
    rows = [r for r in train if r["family"] != "identity"]
    held = [r for r in dev if r["family"] != "identity"]
    scale = float(targets(rows).square().mean().sqrt())
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("no continuous training signal")
    donor = shuffled(held, seed)
    live = [observable(r) for r in held]
    swapped = [dict(x, evidence=live[j]["evidence"]) for x, j in zip(live, donor, strict=True)]
    for a, b in zip(live, swapped, strict=True):
        if encode(backend.fmt.tokenizer, a)[1] != encode(backend.fmt.tokenizer, b)[1]:
            raise ValueError("evidence swap changed token budget")
    lock(
        root / "experiment.json",
        dict(
            study="exploratory",
            version=1,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            train=digest(train),
            dev=digest(dev),
            backend=asdict(backend.cfg),
            scale=scale,
            donor=donor,
        ),
    )
    lock(root / "train_distribution.json", describe(train))
    if (root / "evaluation.json").exists():
        return read(root / "evaluation.json")
    progress = root / "progress.json"
    state = read(progress) if progress.exists() else {"steps": []}
    finished = root / "frozen.json"
    client = backend.new(
        seed,
        read(finished)["state"] if finished.exists() else state.get("state"),
        resume=progress.exists() and not finished.exists(),
    )
    schedule = []
    for epoch in range(epochs):
        order = rows.copy()
        Random(seed + epoch).shuffle(order)
        schedule.extend(order[i : i + batch_size] for i in range(0, len(order), batch_size))
    if not finished.exists():
        for i, group in enumerate(schedule, 1):
            if i <= len(state["steps"]):
                continue
            record = update(backend, client, group, scale)
            state["steps"].append(record)
            print("fit", i, len(schedule), record["mse"], record["seconds"], flush=True)
            if i % 5 == 0 or i == len(schedule):
                state["state"] = (
                    client.save_state(f"explore-{seed}-{i}", ttl_seconds=backend.cfg.ttl)
                    .result()
                    .path
                )
                write(progress, state)
        sampler = (
            client.save_weights_for_sampler(f"explore-{seed}", ttl_seconds=backend.cfg.ttl)
            .result()
            .path
        )
        lock(
            finished,
            dict(
                study="exploratory",
                state=state["state"],
                sampler=sampler,
                steps=len(schedule),
                ttl=backend.cfg.ttl,
                pre_online=True,
                scale=scale,
            ),
        )
    predictions = {}
    for name, inputs in [("inkling", live), ("shuffled", swapped)]:
        predictions[name] = predict(backend, client, inputs, scale, batch_size, root / name)
    lock(root / "predictions.json", dict(ids=[r["id"] for r in held], predictions=predictions))
    metrics = compare(train, dev, predictions)
    lock(root / "dev_distribution.json", describe(dev))
    report = dict(study="exploratory", usage=backend.totals(), **metrics)
    lock(root / "evaluation.json", report)
    return report


def untrained(backend, train, dev, root, *, seed=132, batch_size=8):
    """Identical log-probability readout and scale, no adapter updates."""
    from .effect_stats import _validate, _disjoint

    if _validate(train, "train") != _validate(dev, "dev"):
        raise ValueError("wrong panel")
    _disjoint(train, dev)
    rows = [r for r in train if r["family"] != "identity"]
    held = [r for r in dev if r["family"] != "identity"]
    scale = float(targets(rows).square().mean().sqrt())
    if not math.isfinite(scale) or scale <= 0 or batch_size < 1:
        raise ValueError("invalid scale or size")
    lock(
        root / "experiment.json",
        dict(
            seed=seed,
            train=digest(train),
            dev=digest(dev),
            scale=scale,
            kind="untrained",
            config=asdict(backend.cfg),
            batch_size=batch_size,
        ),
    )
    client = backend.new(seed)
    predictions = predict(
        backend, client, [observable(r) for r in held], scale, batch_size, root / "untrained"
    )
    lock(
        root / "predictions.json",
        dict(ids=[r["id"] for r in held], predictions={"untrained": predictions}),
    )
    return backend.totals()
