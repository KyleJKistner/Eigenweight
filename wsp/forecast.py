"""Tinker regression from paired next-token log probabilities.

Only the pre-action prompt, proposed action and fixed neutral probe slots are
model inputs. The response labels live in the local custom-loss callback.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

import torch

from .training import PRIMARY, label_tensor, target_layout, training_stats

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def forecast_stats(rows):
    """Freeze z-score statistics and a common panel width on the training bank."""
    rows = list(rows)
    _train_only(rows)
    layout = target_layout(rows)
    width = 2 if layout == "skill_means_v1" else max(len(row.get("endpoints", ())) for row in rows)
    stats = training_stats(rows, width)
    return {
        "target_layout": layout,
        "slots": width,
        "score": list(stats["score"]),
        "count": len(rows),
        **{k: [x.tolist() for x in stats[k]] for k in ("effects", "endpoints")},
    }


def _train_only(rows):
    if not rows or any(r.get("split", "train") not in {"train", "training"} for r in rows):
        raise ValueError("expected nonempty training data")


def _encode(tokenizer, text):
    if hasattr(tokenizer, "encode_ordinary"):
        return list(tokenizer.encode_ordinary(text))
    return list(tokenizer.encode(text, add_special_tokens=False))


def probe_tokens(tokenizer):
    """Choose two distinct atomic tokens, independent of labels or objective."""
    for a, b in [("A", "B"), (" A", " B"), ("1", "0"), ("+", "-")]:
        x, y = _encode(tokenizer, a), _encode(tokenizer, b)
        if len(x) == len(y) == 1 and x != y:
            return int(x[0]), int(y[0])
    raise ValueError("could not find an atomic probe pair for this tokenizer")


def _prompt(tokenizer, row):
    # Keep this allow-list small. Ignore any keys carrying post-action results.
    if "prefix_ids" in row:
        ids = list(row["prefix_ids"])
    else:
        ids = _encode(tokenizer, row["text"] + "\nAction:\n")
    action = list(row["action_ids"]) if "action_ids" in row else _encode(tokenizer, row["action"])
    if not ids or not action or any(type(i) is not int or i < 0 for i in ids + action):
        raise ValueError("empty or invalid pre-action prefix or action")
    return ids + action


def _probes(tokenizer, slots):
    # Explicit token boundaries make the indexing independent of BPE merges.
    # One direct probe first. Each row reserves five slots, including ordinary
    # edits and missing outcomes. No marker encodes the measured label type.
    ids = _encode(tokenizer, "\nScore=")
    positions = [len(ids) - 1]
    for i in range(slots):
        ids.extend(_encode(tokenizer, f"\n{i}:"))
        for marker in (" m", " u", " v", " w", " x"):
            ids.extend(_encode(tokenizer, marker))
            positions.append(len(ids) - 1)
    if len(set(positions)) != len(positions) or min(positions) < 0:
        raise ValueError("tokenizer omitted a probe position")
    return ids, positions


def forecast_batch(tokenizer, rows, stats, context=4096):
    """Return the exact SDK data and position ledger without making a request."""
    from tinker import types

    pair = probe_tokens(tokenizer)
    suffix, relative = _probes(tokenizer, stats["slots"])
    data, positions = [], []
    fingerprint = hashlib.sha256()
    for row in rows:
        prefix = _prompt(tokenizer, row)
        ids = prefix + suffix
        if len(ids) > context:
            raise ValueError(f"forecast requires {len(ids)} positions, context is {context}")
        indices = [len(prefix) + j for j in relative]
        targets = torch.tensor(pair, dtype=torch.int64).expand(len(ids), -1).contiguous()
        data.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(ids),
                loss_fn_inputs={
                    "target_tokens": targets,
                    "weights": torch.zeros_like(targets, dtype=torch.float32),
                },
            )
        )
        positions.append(indices)
        fingerprint.update(json.dumps([ids, indices, pair], separators=(",", ":")).encode())
    if not data:
        raise ValueError("empty forecast batch")
    lengths = [d.model_input.length for d in data]
    ledger = {
        "positions": sum(lengths),
        "lengths": lengths,
        "probe_tokens": list(pair),
        "probe_count": len(relative),
        "batch_sha256": fingerprint.hexdigest(),
    }
    return data, positions, ledger


def _targets(rows, stats, arm):
    if arm not in PRIMARY:
        raise ValueError(f"expected one of {PRIMARY}")
    if any(r.get("endpoints") for r in rows) and target_layout(rows) != stats.get(
        "target_layout", "explicit_slots"
    ):
        raise ValueError("forecast statistics and target layout do not match")
    mean, std = stats["score"]
    direct = torch.tensor([(r["score"] - mean) / std for r in rows], dtype=torch.float32)
    slots = stats["slots"]
    scale = stats["endpoints" if arm == "endpoints" else "effects"]
    mu, sigma = [torch.tensor(x).reshape(slots, 5) for x in scale]
    auxiliary, valid = zip(*(label_tensor(row, arm != "endpoints", slots) for row in rows))
    scaled = (torch.stack(auxiliary).float() - mu) / sigma
    if not torch.isfinite(direct).all() or not torch.isfinite(scaled).all():
        raise ValueError("nonfinite standardized targets")
    return direct, scaled, torch.stack(valid)


def _readout(logprobs, positions):
    predictions = []
    for lp, where in zip(logprobs, positions, strict=True):
        if lp.ndim != 2 or lp.shape[-1] != 2 or lp.shape[0] != where[-1] + 1:
            raise ValueError(
                f"expected [positions,2] log probabilities, received {tuple(lp.shape)}"
            )
        selected = lp[where]
        # The shared log partition function cancels exactly.
        predictions.append(selected[:, 0] - selected[:, 1])
    pred = torch.stack(predictions)
    if not torch.isfinite(pred).all():
        raise FloatingPointError("nonfinite forecast")
    return pred


def forecast_loss(rows, stats, arm, positions):
    """Build a Tinker callback with shared direct/auxiliary normalization."""
    y, targets, mask = _targets(rows, stats, arm)

    def loss_fn(data, logprobs):
        z = _readout(logprobs, positions)
        direct_error = z[:, 0] - y
        residual = (z[:, 1:].reshape_as(targets) - targets) * mask
        # Average within each edit first. A failed edit has a direct target
        # and zero auxiliary contribution. It remains in the same minibatch.
        n = mask.sum((1, 2)).clamp_min(1)
        mse = direct_error.square().mean()
        aux = (residual.square().sum((1, 2)) / n).mean()
        coefficient = float(arm != "direct")
        loss = mse + coefficient * aux
        if not torch.isfinite(loss):
            raise FloatingPointError("forecast loss overflow")
        # Each difference sends opposite signed gradients to the two logps.
        with torch.no_grad():
            grad_sq = (
                direct_error.square().sum()
                + coefficient * (residual.square().sum((1, 2)) / n.square()).sum()
            )
            grad_norm = (8 * grad_sq).sqrt() / len(y)
            return loss, {
                "forecast_loss": float(loss),
                "direct_mse": float(mse),
                "auxiliary_mse": float(aux) * coefficient,
                "auxiliary_labels": int(mask.sum()) * coefficient,
                "probe_gradient_l2": float(grad_norm),
            }

    return loss_fn


def _ledger(ledger, training, start):
    n = ledger["positions"]
    return {
        **ledger,
        "forward_positions": n,
        "forward_backward_positions": n if training else 0,
        "elapsed_seconds": time.perf_counter() - start,
    }


def forecast_step(
    training_client, tokenizer, optimizer_params, rows, stats, arm="direct", context=4096
):
    """Run one client-side custom-loss pass and commit one optimizer update."""
    start = time.perf_counter()
    rows = list(rows)
    _train_only(rows)
    data, where, ledger = forecast_batch(tokenizer, rows, stats, context)
    callback = forecast_loss(rows, stats, arm, where)
    result = training_client.forward_backward_custom(data, callback).result()
    metrics = result.metrics
    keys = ("forecast_loss", "direct_mse", "auxiliary_mse", "auxiliary_labels", "probe_gradient_l2")
    if not all(math.isfinite(metrics[k]) for k in keys):
        raise FloatingPointError("invalid gradient or loss, discard pending training state")
    optimizer = training_client.optim_step(optimizer_params).result()
    return {
        **_ledger(ledger, True, start),
        "arm": arm,
        **{k: float(metrics[k]) for k in keys},
        "optimizer": {
            k: float(v)
            for k, v in (getattr(optimizer, "metrics", {}) or {}).items()
            if math.isfinite(v)
        },
    }


def _forward(training_client, tokenizer, rows, stats, arm, context, evaluate):
    start = time.perf_counter()
    if arm not in PRIMARY:
        raise ValueError(f"expected one of {PRIMARY}")
    rows = list(rows)
    data, where, ledger = forecast_batch(tokenizer, rows, stats, context)
    raw = training_client.forward(data, "cross_entropy").result()
    logprobs = [o["logprobs"].to_torch() for o in raw.loss_fn_outputs]
    z = _readout(logprobs, where)
    center, scale = stats["score"]
    scores = z[:, 0] * scale + center
    predictions = [{"score": float(s)} for s in scores]
    if arm != "direct":
        mean, std = [torch.tensor(x).reshape(-1, 5) for x in stats[arm]]
        auxiliary = z[:, 1:].reshape(len(rows), stats["slots"], 5) * std + mean
        for record, values in zip(predictions, auxiliary):
            record["auxiliary"] = values.tolist()
    result = {**_ledger(ledger, False, start), "arm": arm, "predictions": predictions}
    if evaluate:
        _, metrics = forecast_loss(rows, stats, arm, where)(data, logprobs)
        error = scores - torch.tensor([r["score"] for r in rows])
        metrics.update(
            score_rmse_pp=float(error.square().mean().sqrt()),
            score_bias_pp=float(error.mean()),
            score_mae_pp=float(error.abs().mean()),
        )
        if arm != "direct":
            _, _, mask = _targets(rows, stats, arm)
            raw_y = torch.stack(
                [label_tensor(r, arm == "effects", stats["slots"])[0] for r in rows]
            )
            errors = (auxiliary - raw_y).square()
            metrics["rmse_by_target"] = [
                float(errors[..., i][mask[..., i]].mean().sqrt()) if mask[..., i].any() else None
                for i in range(5)
            ]
        result.update(metrics)
    return result


def forecast_predict(training_client, tokenizer, rows, stats, arm="direct", context=4096):
    """Candidate scoring. Does not require access to labels or panel prompts."""
    return _forward(training_client, tokenizer, rows, stats, arm, context, False)


def forecast_evaluate(training_client, tokenizer, rows, stats, arm="direct", context=4096):
    """Held-out calibration in standardized space and original score units."""
    return _forward(training_client, tokenizer, rows, stats, arm, context, True)


def forecast_probe(
    training_client, tokenizer, optimizer_params, *, steps=4, context=4096, arm="effects"
):
    """Overfit a disposable two-example bank. This changes the supplied client."""
    if steps < 1:
        raise ValueError("at least one update is required")
    rows = [
        {
            "text": "Improve copying. Keep lookup intact. Selected unit shows positive response.",
            "action": "scale(1,[3],0.5)",
            "score": 5.0,
            "endpoints": [[1.0, 3.0, 2.0, 1.0, 2.0]],
        },
        {
            "text": "Protect copying. Improve lookup. Selected unit shows negative response.",
            "action": "scale(2,[8],0.0)",
            "score": -5.0,
            "endpoints": [[2.0, -1.0, 0.0, -2.0, 1.0]],
        },
    ]
    stats = forecast_stats(rows)
    history = [
        forecast_step(training_client, tokenizer, optimizer_params, rows, stats, arm, context)
        for _ in range(steps)
    ]
    final = forecast_evaluate(training_client, tokenizer, rows, stats, arm, context)
    losses = [h["forecast_loss"] for h in history] + [final["forecast_loss"]]
    return {
        "arm": arm,
        "steps": steps,
        "losses": losses,
        "updates": history,
        "final": final,
        "improved": losses[-1] < losses[0],
        "gradients_nonzero": all(h["probe_gradient_l2"] > 0 for h in history),
        "forward_positions": sum(h["forward_positions"] for h in history + [final]),
        "forward_backward_positions": sum(h["forward_backward_positions"] for h in history),
    }
