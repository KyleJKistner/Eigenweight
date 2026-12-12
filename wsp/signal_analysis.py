"""Offline comparison of exploratory weight-signal endpoints on development panels.

Inputs are panels already verified by the collector, optionally averaged over
disjoint prompt folds. No checkpoint loading, confirmation or service access.
"""

from collections import Counter

import numpy as np

from .common import digest
from .signal_report import TREATMENTS, norm_baseline, repeatability
from .weight_signal import compare, design, targets

_ENDPOINTS = ("fresh", "untrained", "shared", "repeat")


def _numeric(values, shape, label):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"invalid {label}")
    return x.astype(float)


def _panels(train, held):
    if not train or not held:
        raise ValueError("need both training and development panels")
    # Confirmation requests have dev IDs too. Check the public allocation,
    # without opening any reserved outcomes or assuming a particular sample size.
    reserved = {req.id for req, _, _ in design()["confirm"]}
    seen_ids, seen_units = set(), set()
    for split, groups in (("train", train), ("dev", held)):
        for g in groups:
            request = g.get("request")
            if g.get("split") != split or request in reserved:
                raise ValueError("expected train and dev only, confirmation is reserved")
            if not isinstance(request, str) or not request or request in seen_ids:
                raise ValueError("missing or overlapping request ID")
            seen_ids.add(request)
            layer = g.get("layer")
            if (
                type(layer) is not int
                or layer < 0
                or not isinstance(g.get("task"), str)
                or not g["task"]
            ):
                raise ValueError("invalid panel layer or task")
            rows = g.get("rows")
            if not isinstance(rows, list) or len(rows) != 8:
                raise ValueError("expected eight candidate rows")
            for row in rows:
                unit = row.get("unit")
                if type(unit) is not int or unit < 0 or (layer, unit) in seen_units:
                    raise ValueError("invalid or overlapping layer and unit")
                seen_units.add((layer, unit))
                _numeric(row.get("changes"), (12,), "margin changes")
                if (_numeric(row.get("rms"), (3,), "RMS scales") < 0).any():
                    raise ValueError("negative RMS scale")


def _readouts(results, held):
    if "fresh" not in results or set(results) - set(_ENDPOINTS):
        raise ValueError("require fresh and only known exploratory endpoints")
    ids = [g["request"] for g in held]
    panel_hash = digest(held)
    forecasts, controls = {}, {}
    for name in _ENDPOINTS:
        if name not in results:
            continue
        m = results[name]
        if m.get("split", "dev") != "dev":
            raise ValueError("development measurements only")
        if m.get("ids") != ids or m.get("panel_hash") != panel_hash:
            raise ValueError(f"misaligned {name} measurement")
        # measure() returns bare readouts. Check extra metadata if persisted by run().
        allowed = {name, "fresh"} if name in ("untrained", "shared") else {name}
        if m.get("arm", name) not in allowed:
            raise ValueError(f"wrong arm for {name}")
        p = m.get("predictions")
        if not isinstance(p, dict) or not (
            set(p) == set(TREATMENTS) or (name != "fresh" and set(p) == {"correct"})
        ):
            raise ValueError(f"invalid {name} prediction treatments")
        if "prediction_hash" in m and m["prediction_hash"] != digest(p):
            raise ValueError(f"altered {name} predictions")
        controls[name] = {}
        for treatment in p:
            label = (
                treatment
                if name == "fresh"
                else name
                if treatment == "correct"
                else f"{name}_{treatment}"
            )
            controls[name][treatment] = label
            forecasts[label] = _numeric(p[treatment], (len(held), 8, 2), f"{label} predictions")
    if len({m["seed"] for m in results.values() if "seed" in m}) > 1:
        raise ValueError("different run seeds")
    fresh, repeat = results["fresh"], results.get("repeat", {})
    if "seen" in repeat and "seen" in fresh and repeat["seen"] != fresh["seen"]:
        raise ValueError("different presentation counts")
    if "checkpoint" in repeat and repeat["checkpoint"] == fresh.get("checkpoint"):
        raise ValueError("repeat must use a distinct endpoint")
    return forecasts, controls, panel_hash


def _calibration(p, y):
    """Regress within-panel outcomes on forecasts, for description only."""

    def center(v):
        # A repeated decimal such as 0.1 can differ slightly from its mean.
        # Remove an anchor first to keep constant forecasts exactly constant.
        offset = v - v[:, :1]
        return offset - offset.mean(1, keepdims=True)

    pc, yc = center(p), center(y)
    var = (pc**2).mean((0, 1))
    cov = (pc * yc).mean((0, 1))

    def ratio(den):
        return [float(c / d) if d > 0 else None for c, d in zip(cov, den)]

    return {
        "mean_prediction": p.mean((0, 1)).tolist(),
        "bias": (p - y).mean((0, 1)).tolist(),
        "centered_prediction_rms": np.sqrt(var).tolist(),
        "centered_slope": ratio(var),
        "centered_correlation": ratio(np.sqrt(var * (yc**2).mean((0, 1)))),
    }


def analyze(train, held, results, *, draws=10000, seed=731):
    """Score one exploratory fit, equally weighting each held-out request.

    Every reported pair uses the same bootstrap indices. The task mix, training
    data, fitted models, and subject are fixed. The caller verifies fold sources
    and checkpoint provenance. Cached losses never enter the analysis.
    """
    if type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0:
        raise ValueError("require at least two draws and a nonnegative integer seed")
    _panels(train, held)
    forecasts, controls, panel_hash = _readouts(results, held)
    tasks = Counter(g["task"] for g in held)
    rng = np.random.default_rng(seed)
    idx = None
    if min(tasks.values()) >= 2:
        idx = np.concatenate(
            [
                rng.choice([i for i, g in enumerate(held) if g["task"] == t], (draws, n))
                for t, n in tasks.items()
            ],
            axis=1,
        )

    def interval(diffs):
        if idx is None:
            return None
        return np.quantile(diffs[idx].mean(1), [0.025, 0.975], axis=0).tolist()

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        y = np.stack([targets(g) for g in held])
        metrics = compare(held, forecasts)
        metrics["ridge"] = norm_baseline(train, held)
        losses = {k: np.asarray(v["centered_mse"]) for k, v in metrics.items()}
        picks = {k: np.asarray(v["picked"]) for k, v in metrics.items()}

        def paired(model, control):
            gain = losses[control] - losses[model]
            picked = picks[model] - picks[control]
            return {
                "mse_gain_for_correct": gain.mean(0).tolist(),
                "paired95": interval(gain),
                "selected_gain_for_correct": picked.mean(0).tolist(),
                "selected_paired95": interval(picked),
            }

        summary = {}
        for label, m in metrics.items():
            summary[label] = {
                "rmse": np.sqrt(np.mean(m["mse"], axis=0)).tolist(),
                "centered_rmse": np.sqrt(losses[label].mean(0)).tolist(),
                "selected_mean_delta": picks[label].mean(0).tolist(),
                **paired("correct", label),
            }
            if label in forecasts:
                summary[label]["calibration"] = _calibration(forecasts[label], y)
        within = {}
        for name, mapping in controls.items():
            within[name] = {
                condition: paired(mapping["correct"], label)
                for condition, label in dict(mapping, zero="zero", ridge="ridge").items()
                if condition != "correct"
            }

        return {
            "exploratory": True,
            "split": "dev",
            "training_panels": len(train),
            "panels": len(held),
            "panel_hash": panel_hash,
            "task_counts": dict(tasks),
            "outcomes": ["target", "protected"],
            "mean_delta": y.mean((0, 1)).tolist(),
            "split_half_correlation": repeatability(held),
            "bootstrap": {
                "unit": "request panel within task",
                "draws": draws if idx is not None else 0,
                "seed": seed,
                "scope": "Pointwise 95% intervals conditional on the task counts, subject and fitted endpoints.",
                "unavailable": "Fewer than two panels in a task." if idx is None else None,
            },
            "interpretation": {
                "by_condition": "Compare each condition with fresh correct evidence.",
                "within_endpoint": "Compare controls with correct evidence at the same endpoint.",
                "mse_gain_for_correct": "Control minus correct centered MSE.",
                "selected_gain_for_correct": "Correct minus control measured delta at each target-maximizing pick. Zero uses the panel mean.",
                "calibration": "Bias is forecast minus observed. Slope regresses centered observations on centered forecasts. No refitting.",
            },
            "by_condition": summary,
            "within_endpoint": within,
        }
