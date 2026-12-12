"""Small deterministic panels. No model, file or service dependencies."""

import json

import numpy as np
import pytest

from wsp.common import digest
from wsp.signal_analysis import analyze
from wsp.signal_report import norm_baseline
from wsp.weight_signal import design, targets


def _groups(split, tasks):
    groups = []
    for i, task in enumerate(tasks):
        factor = 1 if task == "carry" else 2
        rows = [
            dict(
                unit=i * 8 + j, rms=[1 + j, 2, 3], changes=[j * factor] * 8 + [-2 * j * factor] * 4
            )
            for j in range(8)
        ]
        groups.append(
            dict(
                request=f"{split}-{i}", layer=int(split == "dev"), split=split, task=task, rows=rows
            )
        )
    return groups


def _measure(held, ratio=1, full=True):
    truth = np.stack([targets(g) for g in held])
    p = {"correct": (truth * ratio).tolist()}
    if full:
        p.update(swapped=(-truth).tolist(), masked=np.full_like(truth, 7).tolist())
    return dict(
        ids=[g["request"] for g in held],
        panel_hash=digest(held),
        predictions=p,
        loss={"correct": {"centered_mse": [[1000, 1000]]}},
    )


@pytest.fixture
def sample():
    train = _groups("train", ["copy", "carry"])
    held = _groups("dev", ["copy"] * 3 + ["carry"] * 2)
    return train, held, {"fresh": _measure(held)}


def test_unbalanced_strata_preserve_their_exact_counts_and_recompute(sample):
    train, held, results = sample
    report = analyze(train, held, results, draws=101)
    json.dumps(report, allow_nan=False)
    assert report["task_counts"] == {"copy": 3, "carry": 2}
    assert report["split_half_correlation"] == [1, 1]
    assert report["exploratory"] and report["split"] == "dev"
    metrics = report["by_condition"]
    assert set(metrics) == {"correct", "zero", "ridge", "masked", "swapped"}
    assert metrics["correct"]["centered_rmse"] == [0, 0]
    assert metrics["correct"]["selected_mean_delta"] == [11.2, -22.4]
    assert metrics["correct"]["calibration"]["centered_slope"] == pytest.approx([1, 1])
    # Zero uses random-choice expectation. A constant masked forecast ties it on
    # centered MSE but follows deterministic first-index tie breaking for picks.
    assert metrics["zero"]["selected_mean_delta"] == [5.6, -11.2]
    assert metrics["zero"]["selected_gain_for_correct"] == [5.6, -11.2]
    assert metrics["masked"]["selected_mean_delta"] == [0, 0]
    assert metrics["masked"]["calibration"]["centered_correlation"] == [None, None]
    assert metrics["masked"]["calibration"]["bias"] == pytest.approx([1.4, 18.2])
    base = np.array([5.25, 21]) * (3 * 4 + 2) / 5
    for name, factor in (("zero", 1), ("masked", 1), ("swapped", 4)):
        np.testing.assert_allclose(metrics[name]["paired95"], [base * factor] * 2)
        np.testing.assert_allclose(metrics[name]["mse_gain_for_correct"], base * factor)
    ridge = norm_baseline(train, held)
    np.testing.assert_allclose(
        metrics["ridge"]["mse_gain_for_correct"], np.mean(ridge["centered_mse"], 0)
    )


def test_optional_endpoints_and_both_gain_references(sample):
    train, held, results = sample
    results.update(
        untrained=_measure(held, -1, False),
        shared=_measure(held, 0, False),
        repeat=_measure(held, 2),
    )
    report = analyze(train, held, results, draws=100)
    summary, within = report["by_condition"], report["within_endpoint"]
    assert "repeat_swapped" in summary and "shared_masked" not in summary
    assert set(within["shared"]) == {"zero", "ridge"}
    assert summary["repeat"]["calibration"]["centered_slope"] == pytest.approx([0.5, 0.5])
    assert summary["repeat"]["mse_gain_for_correct"] == summary["zero"]["mse_gain_for_correct"]
    assert within["repeat"]["masked"]["paired95"] == [[0, 0], [0, 0]]
    assert within["untrained"]["zero"]["mse_gain_for_correct"][0] < 0
    assert within["shared"]["zero"]["paired95"] == [[0, 0], [0, 0]]
    assert within["fresh"]["swapped"]["paired95"] == summary["swapped"]["paired95"]
    results["repeat"] = _measure(held, -1, False)
    assert "repeat_masked" not in analyze(train, held, results, draws=100)["by_condition"]


def test_panel_paired_bootstrap_varies_within_task_and_is_reproducible(sample):
    train, held, results = sample
    # The correct and swapped errors vary wildly across requests, yet their
    # differences vanish exactly. An unpaired bootstrap would not preserve this.
    p = results["fresh"]["predictions"]
    for i in range(len(held)):
        p["correct"][i] = p["swapped"][i] = (targets(held[i]) * i).tolist()
    result = analyze(train, held, results, draws=333, seed=11)
    assert result == analyze(train, held, results, draws=333, seed=11)
    assert result["by_condition"]["swapped"]["paired95"] == [[0, 0], [0, 0]]
    lo, hi = result["by_condition"]["zero"]["paired95"]
    assert lo[0] < hi[0]


def test_singleton_task_has_no_interval(sample):
    train, held, _ = sample
    held = held[:-1]
    r = analyze(train, held, {"fresh": _measure(held)})
    assert r["bootstrap"]["draws"] == 0 and r["bootstrap"]["unavailable"]
    assert r["by_condition"]["zero"]["paired95"] is None


@pytest.mark.parametrize(
    "problem",
    ["ids", "labels", "hash", "shape", "nan", "string", "extra", "missing", "arm", "confirm"],
)
def test_measurement_integrity(sample, problem):
    train, held, results = sample
    m = results["fresh"]
    p = m["predictions"]
    if problem == "ids":
        m["ids"].reverse()
    if problem == "labels":
        held[0]["rows"][0]["changes"][1] += 1
    if problem == "hash":
        m["prediction_hash"] = digest(p)
        p["correct"][0][0][0] += 1
    if problem == "shape":
        p["masked"].pop()
    if problem == "nan":
        p["correct"][0][0][0] = np.nan
    if problem == "string":
        p["swapped"][0][0][0] = "1"
    if problem == "extra":
        p["zero"] = p["masked"]
    if problem == "missing":
        del p["swapped"]
    if problem == "arm":
        m["arm"] = "repeat"
    if problem == "confirm":
        m["split"] = "confirm"
    with pytest.raises(ValueError):
        analyze(train, held, results)


@pytest.mark.parametrize(
    "problem",
    ["request", "unit", "duplicate", "confirm", "reserved", "train", "bad_rms", "bad_width"],
)
def test_split_and_panel_integrity_even_with_matching_digest(sample, problem):
    train, held, _ = sample
    if problem == "request":
        held[0]["request"] = train[0]["request"]
    if problem == "unit":
        held[0]["layer"] = train[0]["layer"]
    if problem == "duplicate":
        held[2]["request"] = held[1]["request"]
    if problem == "confirm":
        held[0]["split"] = "confirm"
    if problem == "reserved":
        held[0]["request"] = design()["confirm"][0][0].id
    if problem == "train":
        train[0]["split"] = "dev"
    if problem == "bad_rms":
        train[0]["rows"][0]["rms"][1] = -1
    if problem == "bad_width":
        train[1]["rows"][0]["changes"].pop()
    with pytest.raises(ValueError):
        analyze(train, held, {"fresh": _measure(held)})


@pytest.mark.parametrize("problem", ["no_fresh", "unknown", "seed", "checkpoint", "seen"])
def test_wrong_endpoints(sample, problem):
    train, held, results = sample
    results["repeat"] = _measure(held)
    if problem == "unknown":
        results["other"] = _measure(held)
    elif problem == "no_fresh":
        del results["fresh"]
    elif problem == "checkpoint":
        for m in results.values():
            m["checkpoint"] = "same"
    else:
        results["fresh"][problem] = 1
        results["repeat"][problem] = 2
    with pytest.raises(ValueError):
        analyze(train, held, results)


def test_flat_forecasts_have_undefined_calibration_even_for_decimal_offsets(sample):
    train, held, results = sample
    p = results["fresh"]["predictions"]
    p["masked"] = np.full((len(held), 8, 2), 0.1).tolist()
    results["fresh"]["prediction_hash"] = digest(p)
    calibration = analyze(train, held, results, draws=30)["by_condition"]["masked"]["calibration"]
    assert calibration["centered_correlation"] == [None, None]
    assert calibration["centered_slope"] == [None, None]
