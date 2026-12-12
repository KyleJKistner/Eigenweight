"""Exercise the offline paired report with synthetic panels and frozen run records."""

import numpy as np
import pytest

from wsp import signal_report as sr
from wsp.common import digest, read, write
from wsp.weight_signal import SIZES, targets


def _panels(split, count):
    rows = [{"unit": i, "changes": [i] * 8 + [-2 * i] * 4, "rms": [1 + i, 2, 3]} for i in range(8)]
    return [{"request": f"{split}-{i}", "split": split, "rows": rows} for i in range(count)]


def _freeze(root, split="dev", seen=2048, seed=3):
    groups = _panels(split, SIZES[split])
    training = _panels("train", max(seen, 1024) // 8)
    truth = np.stack([targets(g) for g in groups])
    paths = {}
    for arm in ("fresh", "repeat") if seen > 1024 else ("fresh",):
        folder = root / f"{arm}-{seed}"
        for start in range(0, len(training) if arm == "fresh" else 128, 128):
            write(folder / f"train-{start}.json", digest(training[start : start + 128]))
        checkpoint = f"tinker://{arm}/weights/signal-{seen}" if seen else None
        paths[arm] = checkpoint
        if seen:
            write(folder / f"block-{seen}.json", {"checkpoint": checkpoint})
            write(folder / "latest.json", {"seen": seen, "checkpoint": checkpoint})
        predictions = {
            "correct": (truth if arm == "fresh" else -truth).tolist(),
            "swapped": (-truth).tolist(),
            "masked": np.zeros_like(truth).tolist(),
        }
        result = {
            "ids": [g["request"] for g in groups],
            "arm": arm,
            "seed": seed,
            "split": split,
            "seen": seen,
            "checkpoint": checkpoint,
            "panel_hash": digest(groups),
            "predictions": predictions,
            "prediction_hash": digest(predictions),
            # An intentionally false cache must never affect any reported score.
            "loss": {"correct": {"centered_mse": [[-1, -1]], "picked": [[99, 99]]}},
        }
        write(folder / f"{split}-{seen}.json", result)
    if split == "confirm":
        write(root / "confirmation.json", {"n": seen, "seed": seed, "paths": paths})
    return groups


@pytest.mark.parametrize(
    "split,seen", [("dev", 0), ("dev", 1024), ("dev", 2048), ("confirm", 8192)]
)
def test_recompute_from_predictions_and_preserve_shared_parent(tmp_path, monkeypatch, split, seen):
    _freeze(tmp_path, split, seen)
    opened = []

    def load(root, name, count):
        opened.append((name, count))
        return _panels(name, count)

    monkeypatch.setattr(sr, "load", load)
    result = sr.report(tmp_path, 3, seen, confirm=split == "confirm")
    assert opened == [(split, SIZES[split]), ("train", max(seen, 1024) // 8)]
    metrics = result["by_condition"]
    assert metrics["correct"]["centered_rmse"] == [0, 0]
    assert metrics["correct"]["selected_mean_delta"] == [7, -14]
    assert metrics["masked"]["mse_gain_for_correct"] == [5.25, 21]
    assert metrics["swapped"]["paired95"] == [[21, 84], [21, 84]]
    assert metrics["zero"]["selected_mean_delta"] == [3.5, -7]
    assert "ridge" in metrics and result["split_half_correlation"] == [1, 1]
    if seen > 1024:
        assert metrics["repeat"]["paired95"] == [[21, 84], [21, 84]]
    else:
        assert "repeat" not in metrics


@pytest.mark.parametrize("arm", ["fresh", "repeat"])
def test_same_ids_do_not_authorize_changed_predictions_or_labels(tmp_path, monkeypatch, arm):
    groups = _freeze(tmp_path)
    path = tmp_path / f"{arm}-3/dev-2048.json"
    data = read(path)
    monkeypatch.setattr(sr, "load", lambda *_: groups)
    # A uniform shift leaves centered candidate errors unchanged.
    for candidate in data["predictions"]["correct"][0]:
        candidate[0] += 1
    write(path, data)
    with pytest.raises(ValueError, match="altered .* predictions"):
        sr.report(tmp_path, 3, 2048)
    _freeze(tmp_path)
    data = read(path)
    data["panel_hash"] = digest("different panel with the same request IDs")
    write(path, data)
    with pytest.raises(ValueError, match=f"misaligned {arm}"):
        sr.report(tmp_path, 3, 2048)
    _freeze(tmp_path)
    groups[0]["rows"][0]["changes"][0] += 1
    with pytest.raises(ValueError, match="holdout panels"):
        sr.report(tmp_path, 3, 2048)


@pytest.mark.parametrize(
    "field,value",
    [
        ("arm", "fresh"),
        ("seed", 4),
        ("seen", 4096),
        ("split", "confirm"),
        ("checkpoint", "tinker://fresh/weights/signal-2048"),
    ],
)
def test_measurement_from_wrong_run_rejected(tmp_path, monkeypatch, field, value):
    _freeze(tmp_path)
    path = tmp_path / "repeat-3/dev-2048.json"
    data = read(path)
    data[field] = value
    write(path, data)
    monkeypatch.setattr(sr, "load", lambda *_: pytest.fail("opened a panel"))
    with pytest.raises(ValueError, match="wrong repeat measurement"):
        sr.report(tmp_path, 3, 2048)


@pytest.mark.parametrize("bad", ["missing", "shape", "extra", "text"])
def test_reject_bad_treatment_layout_even_with_current_hash(tmp_path, bad):
    _freeze(tmp_path)
    path = tmp_path / "fresh-3/dev-2048.json"
    data = read(path)
    predictions = data["predictions"]
    if bad == "missing":
        del predictions["masked"]
    elif bad == "extra":
        predictions["zero"] = predictions["masked"]
    elif bad == "shape":
        predictions["swapped"] = predictions["swapped"][:-1]
    else:
        predictions["correct"][0][0][0] = "1"
    data["prediction_hash"] = digest(predictions)
    write(path, data)
    with pytest.raises(ValueError, match="prediction"):
        sr.report(tmp_path, 3, 2048)


@pytest.mark.parametrize("problem", ["early", "missing", "seed", "n", "endpoint", "latest", "same"])
def test_seal_checked_before_any_reserved_read(tmp_path, monkeypatch, problem):
    opened = []

    def guarded(path):
        opened.append(path.name)
        assert not path.name.startswith("confirm-")
        return read(path)

    monkeypatch.setattr(sr, "read", guarded)
    monkeypatch.setattr(sr, "load", lambda *_: pytest.fail("opened a panel"))
    if problem not in ("early", "missing"):
        _freeze(tmp_path, "confirm", 8192)
        path = tmp_path / "confirmation.json"
        lock = read(path)
        if problem in ("seed", "n"):
            lock[problem] += 1
        if problem == "endpoint":
            lock["paths"]["fresh"] = "different"
        if problem == "latest":
            write(
                tmp_path / "repeat-3/latest.json",
                {"seen": 4096, "checkpoint": lock["paths"]["repeat"]},
            )
        if problem == "same":
            lock["paths"]["repeat"] = lock["paths"]["fresh"]
            for name in ("latest", "block-8192"):
                write(
                    tmp_path / f"repeat-3/{name}.json",
                    {"seen": 8192, "checkpoint": lock["paths"]["fresh"]},
                )
        write(path, lock)
    with pytest.raises(ValueError):
        sr.report(tmp_path, 3, 1024 if problem == "early" else 8192, confirm=True)
    if problem == "early":
        assert not opened


def test_budget_does_not_read_reserved_shards(tmp_path):
    write(tmp_path / "train/0000.json", {"seconds": 1})
    write(tmp_path / "dev/0000.json", {"seconds": 3})
    write(tmp_path / "confirm/0000.json", {"reserved": True})
    b = sr.budget(tmp_path)
    assert b["measured_collection_shards"] == 2
    assert b["forecast"][8192]["projected_collection_hours"] == pytest.approx(2 * 1344 / 8 / 3600)


@pytest.mark.parametrize("name", ["fresh-3/train-128.json", "repeat-3/train-0.json"])
def test_changed_training_block_cannot_change_baseline(tmp_path, monkeypatch, name):
    _freeze(tmp_path)
    monkeypatch.setattr(sr, "load", lambda _, split, count: _panels(split, count))
    write(tmp_path / name, digest("wrong measurements"))
    with pytest.raises(ValueError, match="training block"):
        sr.report(tmp_path, 3, 2048)


def test_budget_mixed_batch_sizes(tmp_path):
    ledger = [
        dict(stage="signal", seconds=15),
        dict(stage="check_masked", seconds=10),
        dict(stage="check_correct", seconds=80, candidate_rows=32),
    ]
    write(tmp_path / "fresh-0" / "usage.jsonl", ledger, lines=True)
    result = sr.budget(tmp_path)
    assert result["measured_evaluation_rows"] == 36
    assert result["forecast"][1024]["projected_api_hours"] == pytest.approx(
        (256 * 15 + 3072 * 2.5) / 3600
    )
