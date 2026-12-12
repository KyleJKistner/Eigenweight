"""Offline sensitivity analysis and decision tables for the short comparison."""

from __future__ import annotations

import csv
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

from . import fork_balance, fork_run, fork_data, split_reliability
from .common import lock, read, digest
from .fork_data import cpu_panels
from .fork_controls import controls
from .weight_signal import targets, inputs, compare


def secondary(root):
    """Compare both layer blocks separately and together, without refitting Mini."""
    primary, scope, train, dev, extra = fork_balance.load(root)
    train_raw, dev_raw = cpu_panels(root / "cpu")
    later = [read(root / "supplement" / f"dev-{i}.json")["panel"] for i in range(8, 16)]
    for name, rows in [
        ("train", train_raw),
        ("dev", dev_raw),
        ("extra", later),
        ("combined", dev_raw + later),
    ]:
        lock(root / "sensitivity" / f"{name}.json", split_reliability.analyze(rows))
    for name, rows in [("primary", dev), ("additional", extra), ("combined", dev + extra)]:
        lock(root / "controls" / f"{name}.json", controls(train, rows))
    return dict(training=primary["train"], primary=primary["dev"], extra=scope["dev"])


def readouts(root):
    """Read only after fork_run.score and fork_balance.score have validated every record."""
    panels = {}
    for arm in fork_run.ARMS:
        for folder in [root, root / "supplement"]:
            row = read(folder / arm / "predictions.json")
            for treatment, vals in row["predictions"].items():
                name = arm if treatment == "correct" else treatment
                panels.setdefault(name, []).extend(vals)
    return {k: np.array(v) for k, v in panels.items()}


def diagnostics(groups, pred):
    """Each group's eight candidates are dependent. Give each request one vote."""
    y = np.stack([targets(g) for g in groups])
    ys = y - y.mean(1, keepdims=True)
    power = (ys**2).mean(1)
    frac = np.divide(power, power.sum(0), out=np.zeros_like(power), where=power.sum(0) > 0)
    result = {}
    for label, x in pred.items():
        if x.shape != y.shape or not np.isfinite(x).all():
            raise ValueError("malformed forecast")
        xp = x - x.mean(1, keepdims=True)
        mse = ((xp - ys) ** 2).mean(1)
        gain = power - mse
        picks = np.argmax(x[:, :, 0], axis=1)
        at_pick = ys[np.arange(len(y)), picks]
        ranks = np.argsort(-y[:, :, 0], axis=1, kind="stable")
        top = (picks == ranks[:, 0]).sum()
        loo = (gain.sum(0) - gain) / (len(y) - 1)
        result[label] = dict(
            better_than_constant_panels=(gain > 0).sum(0).tolist(),
            chosen_above_mean=(at_pick > 0).sum(0).tolist(),
            best_target_picks=int(top),
            tied_maxima=int(((x[:, :, 0] == x[:, :, 0].max(1, keepdims=True)).sum(1) > 1).sum()),
            gain_vs_constant_by_panel=gain.tolist(),
            leave_one_out_gain=loo.tolist(),
            chosen_mean_advantage=at_pick.mean(0).tolist(),
            leave_one_out_gain_min=loo.min(0).tolist(),
            leave_one_out_gain_max=loo.max(0).tolist(),
            selected_unit_indices=picks.tolist(),
        )
    return dict(
        panels=len(groups),
        directions=("target", "protected"),
        fraction_of_total_centered_variance=frac.tolist(),
        request_ids=[g["request"] for g in groups],
        tasks=dict(Counter(g["task"] for g in groups)),
        positive=(y > 0).sum((0, 1)).tolist(),
        negative=(y < 0).sum((0, 1)).tolist(),
        zeros=(y == 0).sum((0, 1)).tolist(),
        realized_best_possible_target_advantage=float(ys[:, :, 0].max(1).mean()),
        by_model=result,
    )


def comparison(root):
    primary = fork_run.score(root)
    followup = fork_balance.score(root)
    _, _, _, dev, extra = fork_balance.load(root)
    groups = dev + extra
    forecasts = readouts(root)
    output = {}
    for name, view, report in [
        ("primary", slice(0, 8), primary),
        ("additional", slice(8, 16), followup["additional"]),
        ("combined", slice(0, 16), followup["combined"]),
    ]:
        data = groups[view]
        pred = {k: v[view] for k, v in forecasts.items()}
        if report["panel_hash"] != digest(data):
            raise ValueError("wrong held-out panel")
        output[name] = diagnostics(data, pred)
        for k, item in output[name]["by_model"].items():
            ref = report["by_condition"]["correct" if k == "fresh" else k]
            if not np.allclose(
                item["chosen_mean_advantage"],
                np.array(ref["selected_mean_delta"]) - report["mean_delta"],
            ):
                raise ValueError("failed top-pick audit")
    lock(root / "selection.json", output)
    with (root / "candidates.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        keys = sorted(forecasts)
        w.writerow(
            ["cohort", "panel", "task", "layer", "unit", "measured_target", "measured_protected"]
            + [f"{k}_{t}" for k in keys for t in ("target", "protected")]
            + [f"{k}_selected" for k in keys]
        )
        for i, g in enumerate(groups):
            y = targets(g)
            for j, r in enumerate(g["rows"]):
                w.writerow(
                    [
                        "primary" if i < 8 else "additional",
                        i,
                        g["task"],
                        g["layer"],
                        r["unit"],
                        *y[j],
                    ]
                    + [v for k in keys for v in forecasts[k][i, j]]
                    + [int(np.argmax(forecasts[k][i, :, 0]) == j) for k in keys]
                )
    return {key: result["by_model"]["fresh"] for key, result in output.items()}


def rescore(cpu, gpu, records):
    """Keep forecasts fixed. Only the independent A100 outcomes may differ."""
    from .reader import ByteTokenizer
    from .signal_batch import TREATMENTS

    if not cpu or len(cpu) != len(gpu) or set(records) != set(fork_run.ARMS):
        raise ValueError("need matching cohorts and all four endpoints")
    # Compare the exact text and direction bytes including scale formatting
    # and the scale-dependent permutation used for the swap control.
    tokenizer = ByteTokenizer()
    for left, right in zip(cpu, gpu, strict=True):
        ids = lambda g: (g["request"], g["case_hash"], [r["unit"] for r in g["rows"]])
        if ids(left) != ids(right) or any(
            inputs(left, tokenizer, t) != inputs(right, tokenizer, t) for t in TREATMENTS
        ):
            raise ValueError("different prompts, candidates or weight evidence")
    predictions = {}
    for arm, report in records.items():
        if report["panel_hash"] != digest(cpu) or report["ids"] != [g["request"] for g in cpu]:
            raise ValueError("misaligned source predictions")
        for treatment, data in report["predictions"].items():
            name = arm if treatment == "correct" else treatment
            if name in predictions:
                raise ValueError("ambiguous predictor")
            predictions[name] = data
    scores = {}
    for name, row in compare(gpu, predictions).items():
        scores[name] = dict(
            centered_rmse=np.sqrt(np.mean(row["centered_mse"], axis=0)).tolist(),
            selected_mean_delta=np.mean(row["picked"], axis=0).tolist(),
        )
    return dict(
        exploratory=True,
        unchanged_inputs=True,
        source=digest(cpu),
        replay=digest(gpu),
        forecasts=digest(predictions),
        by_condition=scores,
    )


def transfer(root):
    if read(root / "design.json")["source"] != "cpu":
        raise ValueError("this replay requires CPU-trained forecasts")
    fork_run.score(root)
    _, cpu = fork_data.load_reference(root / "cpu")
    _, gpu = fork_data.load(root / "bank")
    records = {arm: read(root / arm / "predictions.json") for arm in fork_run.ARMS}
    result = rescore(cpu, gpu, records)
    lock(root / "gpu-replay.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument(
        "--gpu-replay",
        action="store_true",
        help="Rescore frozen primary forecasts on matching A100 measurements only",
    )
    a = p.parse_args()
    if a.gpu_replay:
        if a.controls_only:
            p.error("choose one analysis")
        print(json.dumps(transfer(a.root), indent=2))
        return
    data = secondary(a.root)
    if not a.controls_only:
        data.update(comparison(a.root))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
