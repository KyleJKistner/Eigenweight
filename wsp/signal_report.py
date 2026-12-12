"""Offline, paired analysis of a single Qwen checkpoint. No API calls."""

import argparse
import json
from pathlib import Path

import numpy as np

from .common import digest, read
from .signal_run import MILESTONES, load
from .weight_signal import SIZES, compare, targets

TREATMENTS = ("correct", "swapped", "masked")


def repeatability(groups):
    halves = [np.array([targets(g, h) for g in groups]) for h in (0, 1)]
    a, b = [v - v.mean(1, keepdims=True) for v in halves]
    denom = np.sqrt((a * a).sum((0, 1)) * (b * b).sum((0, 1)))
    cross = (a * b).sum((0, 1))
    return [float(x / d) if d > 0 else None for x, d in zip(cross, denom)]


def norm_baseline(training, holdout):
    """Training-only ridge fit of mean response from scale differences within layer."""

    def features(gs):
        x = np.log(np.maximum([[row["rms"] for row in g["rows"]] for g in gs], 1e-12))
        return x - x.mean(1, keepdims=True)

    x = features(training).reshape(-1, 3)
    y = np.stack([targets(g) for g in training])
    y = (y - y.mean(1, keepdims=True)).reshape(-1, 2)
    coeff = np.linalg.solve(x.T @ x + np.eye(3), x.T @ y)
    return compare(holdout, {"ridge": features(holdout) @ coeff})["ridge"]


def _record(path):
    try:
        data = read(path)
    except FileNotFoundError as exc:
        raise ValueError(f"missing diagnostic artifact: {path.name}") from exc
    if isinstance(data, dict):
        return data
    raise ValueError(f"malformed diagnostic artifact: {path.name}")


def _endpoints(root, seed, seen, confirm):
    """Check both frozen endpoints before accessing any confirmation result or panel."""
    if type(seed) is not int or type(seen) is not int or seen not in (0, *MILESTONES):
        raise ValueError("unknown diagnostic milestone or seed")
    arms = ("fresh", "repeat") if seen > MILESTONES[0] else ("fresh",)
    if confirm:
        if seen != MILESTONES[-1]:
            raise ValueError("confirmation requires the final endpoint")
        lock = _record(root / "confirmation.json")
        paths = lock.get("paths")
        if (
            lock.get("seed") != seed
            or lock.get("n") != seen
            or not isinstance(paths, dict)
            or set(paths) != set(arms)
        ):
            raise ValueError("wrong confirmation lock")
    endpoints = {}
    for arm in arms:
        folder = root / f"{arm}-{seed}"
        checkpoint = None
        if seen:
            checkpoint = _record(folder / f"block-{seen}.json").get("checkpoint")
            if not isinstance(checkpoint, str) or not checkpoint:
                raise ValueError(f"missing {arm} checkpoint")
        if confirm:
            latest = _record(folder / "latest.json")
            if (
                latest.get("seen") != seen
                or latest.get("checkpoint") != checkpoint
                or paths[arm] != checkpoint
            ):
                raise ValueError(f"{arm} checkpoint differs from the frozen endpoint")
        endpoints[arm] = checkpoint
    if len(set(endpoints.values())) != len(arms):
        raise ValueError("fresh and repeat must use distinct post-fork checkpoints")
    return endpoints


def _measurement(root, arm, checkpoint, seed, split, seen):
    data = _record(root / f"{arm}-{seed}" / f"{split}-{seen}.json")
    expected = {"arm": arm, "seed": seed, "seen": seen, "split": split, "checkpoint": checkpoint}
    if any(
        k not in data or type(data[k]) is not type(value) or data[k] != value
        for k, value in expected.items()
    ):
        raise ValueError(f"wrong {arm} measurement or checkpoint")
    predictions = data.get("predictions")
    if not isinstance(predictions, dict) or set(predictions) != set(TREATMENTS):
        raise ValueError(f"incomplete {arm} predictions")
    if data.get("prediction_hash") != digest(predictions):
        raise ValueError(f"altered {arm} predictions")
    for values in predictions.values():
        array = np.asarray(values)
        if (
            array.shape != (SIZES[split], 8, 2)
            or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"invalid {arm} prediction panel")
    return data


def _training(root, seed, seen):
    """Bind the norm baseline to the training labels frozen by this model run."""
    count = max(seen, MILESTONES[0]) // 8
    rows = load(root, "train", count)
    width = MILESTONES[0] // 8
    for start in range(0, count, width):
        expected = digest(rows[start : start + width])
        arms = ("fresh", "repeat") if start == 0 and seen > MILESTONES[0] else ("fresh",)
        for arm in arms:
            path = root / f"{arm}-{seed}" / f"train-{start}.json"
            if not path.is_file() or read(path) != expected:
                raise ValueError(f"changed or missing {arm} training block {start}")
    return rows


def report(root, seed, seen, confirm=False):
    if type(confirm) is not bool:
        raise TypeError("confirm must be a boolean")
    root = Path(root)
    split = "confirm" if confirm else "dev"
    endpoints = _endpoints(root, seed, seen, confirm)
    # The first 1,024 presentations use a single common parent. Compare the
    # repeat arm only after the fork, never as a second observation at 1,024.
    records = {
        arm: _measurement(root, arm, checkpoint, seed, split, seen)
        for arm, checkpoint in endpoints.items()
    }
    groups = load(root, split, SIZES[split])
    ids = [g["request"] for g in groups]
    panel_hash = digest(groups)
    for arm, record in records.items():
        if record.get("ids") != ids or record.get("panel_hash") != panel_hash:
            raise ValueError(f"misaligned {arm} holdout panels")
    train = _training(root, seed, seen)
    # Stored loss summaries are only a convenience cache. Recompute against
    # exactly the same measured targets, including the chosen candidate.
    with np.errstate(over="raise", invalid="raise"):
        metrics = compare(groups, records["fresh"]["predictions"])
        metrics["ridge"] = norm_baseline(train, groups)
        if "repeat" in records:
            metrics["repeat"] = compare(groups, records["repeat"]["predictions"])["correct"]
    # Paired panels in balanced quartets. Resample complete panels within skill.
    rng = np.random.default_rng(731)
    idx = np.concatenate(
        [rng.choice(np.arange(i, len(groups), 4), (4000, len(groups) // 4)) for i in range(4)],
        axis=1,
    )

    def err(name):
        return np.array(metrics[name]["centered_mse"])

    summary = {}
    for key in metrics:
        gain = err(key) - err("correct")
        summary[key] = {
            "centered_rmse": np.sqrt(err(key).mean(0)).tolist(),
            "mse_gain_for_correct": gain.mean(0).tolist(),
            "paired95": np.quantile(gain[idx].mean(1), [0.025, 0.975], axis=0).tolist(),
            "selected_mean_delta": np.mean(metrics[key]["picked"], axis=0).tolist(),
        }
    return {
        "split": split,
        "seen": seen,
        "panels": len(groups),
        "outcomes": ["target", "protected"],
        "split_half_correlation": repeatability(groups),
        "by_condition": summary,
    }


def inspect_train(groups):
    """Count informative rows before committing to the learning curve."""
    if not groups or any(group["split"] != "train" for group in groups):
        raise ValueError("inspect training panels only")
    effects = np.stack([targets(g) for g in groups])
    raw = np.array([[r["changes"] for r in g["rows"]] for g in groups])
    centered = effects - effects.mean(axis=1, keepdims=True)
    return {
        "panels": len(groups),
        "unique_units": len({(g["layer"], r["unit"]) for g in groups for r in g["rows"]}),
        "rejected": sum(len(g["rejected"]) for g in groups),
        "outcomes": ["target", "protected"],
        "signed_mean": effects.mean((0, 1)).tolist(),
        "rms": np.sqrt((effects**2).mean((0, 1))).tolist(),
        "within_panel_rms": np.sqrt((centered**2).mean((0, 1))).tolist(),
        "split_half_correlation": repeatability(groups),
        "zero_panel_means": (effects == 0).sum((0, 1)).tolist(),
        "positive_panel_means": (effects > 0).sum((0, 1)).tolist(),
        "negative_panel_means": (effects < 0).sum((0, 1)).tolist(),
        "zero_prompt_changes": int((raw == 0).sum()),
        "prompt_changes": int(raw.size),
    }


def budget(root, seed=0):
    """Account for the shared parent, both arms and validation. Units are positions."""
    plans = {}
    usage = []
    for arm in ("fresh", "repeat"):
        path = root / f"{arm}-{seed}" / "usage.jsonl"
        if path.exists():
            usage.extend(json.loads(line) for line in path.read_text().splitlines())

    # Retain time spent waiting at the API. Exclude file writes and checkpoint I/O.
    def observed(stage):
        rows = [e for e in usage if e["stage"].startswith(stage)]
        return len(rows), sum(r["seconds"] for r in rows)

    nt, t = observed("signal")
    nv, v = observed("check_")
    # Legacy ledger entries each cover four candidate rows. One logical forward
    # can now cover several chunks, or fewer examples on recovery.
    rows_scored = sum(
        row.get("candidate_rows", 4) for row in usage if row["stage"].startswith("check_")
    )
    # A timing projection must never open the reserved confirmation measurements.
    times = [
        read(p)["seconds"] for split in ("train", "dev") for p in (root / split).glob("*.json")
    ]
    for j, seen in enumerate(MILESTONES):
        updates = (seen * 2 - 1024) // 4
        checks = (2 + 2 * j) * 64 * 8 * 3
        panels = seen // 8 + 64
        if seen == MILESTONES[-1]:
            checks += 2 * 256 * 8 * 3
            panels += 256
        plans[seen] = {
            "unique_training_rows": seen,
            "cumulative_optimizer_steps": updates,
            "validation_rows": checks,
            "calls_of_four_rows": updates + checks // 4,
            "subject_prompt_margins": panels * 108,
            "max_position_visits": 4096 * (updates * 8 + checks),
            "projected_api_hours": (updates * t / nt + checks * v / rows_scored) / 3600
            if nt and nv
            else None,
            "projected_collection_hours": float(np.mean(times)) * panels / 8 / 3600
            if times
            else None,
        }
    return {
        "measured_training_calls": nt,
        "measured_evaluation_calls": nv,
        "measured_evaluation_rows": rows_scored,
        "measured_collection_shards": len(times),
        "forecast": plans,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seen", type=int, choices=(0, *MILESTONES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--inspect-train", type=int, metavar="PANELS")
    args = p.parse_args()
    if args.inspect_train is not None:
        if args.seen is not None or args.confirm:
            p.error("train inspection takes no held-out options")
        print(
            json.dumps(
                inspect_train(load(args.root, "train", args.inspect_train)),
                allow_nan=False,
                indent=2,
            )
        )
        p.exit()
    if args.confirm and args.seen is None:
        p.error("confirmation requires --seen 8192")
    result = (
        budget(args.root, args.seed)
        if args.seen is None
        else report(args.root, args.seed, args.seen, args.confirm)
    )
    print(json.dumps(result, allow_nan=False, indent=2))
