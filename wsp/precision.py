"""Precision and probe reliability audit for the single-unit forecast.

Use an independent ChatSubject(Verifier(..., dtype="float32")) for reference,
then replay the same panel indices with the deployed dtype. Keep the checkpoint,
device, rendering, fold count and batch size fixed. Store these settings beside
the panels. Casting saved FP16 logits to float32 cannot recover lost precision.

Each fold contributes eight target and four protected cases. The original
weight_signal panel is fold zero. Only train and dev are open for this audit.
The first fold is exactly the same stimulus set at any fold count, although a
different batch shape may change the computed logits. Use targets() here for
expanded panels because weight_signal.targets() expects exactly one fold.

Example with two lists of already collected groups, each in any order::

    reliability(fp32_groups)
    compare_precision(fp32_groups, fp16_groups)

All metric pairs are ordered [target, protected]. Correlations pool the eight
candidate contrasts after subtracting each panel's own candidate mean. They
are descriptive statistics for this checkpoint. Adjacent cumulative estimates
share prompts and candidates. No extra independent draws are implied.
"""

import numpy as np

from . import tasks, weight_signal as signal
from .common import digest
from .interface import Budget, Store, down, scale


def _selection(split, index):
    if (
        split not in ("train", "dev")
        or type(index) is not int
        or not 0 <= index < signal.SIZES[split]
    ):
        raise ValueError("expected a training or development panel index")
    return signal.design()[split][index]


def expanded_cases(request, folds=4):
    """Fold j uses target offset 8*j and protected offset 4*j in the margin stream."""
    if request.split not in ("train", "dev") or type(folds) is not int or folds < 1:
        raise ValueError("expected a training or development request and positive fold count")
    cases = []
    for j in range(folds):
        target = tasks.panels(request, "margin", (8, 0, 0), offset=8 * j)["target"]
        protected = tasks.panels(request, "margin", (0, 0, 4), offset=4 * j)["protected"]
        cases.extend(signal.contrast(request.task, c) for c in target)
        cases.extend(signal.contrast(request.protected, c) for c in protected)
    if len({c.source for c in cases}) != len(cases):
        raise ValueError("reused probe source")
    return cases


def expanded_panel(subject, split, index, folds=4):
    """Measure all folds together, with the original candidate order and validator."""
    from .patches import InvalidPatch

    request, layer, reserved = _selection(split, index)
    cases = expanded_cases(request, folds)
    store = Store(subject, Budget())
    if store.shapes[down(layer)] != (1024, 3072):
        raise ValueError("requires the pinned Qwen3-0.6B dimensions")

    def margins(patch=None):
        values = np.asarray(subject.margins(cases, patch), dtype=np.float64)
        if values.shape != (len(cases),) or not np.isfinite(values).all():
            raise ValueError("invalid subject margins")
        return values

    clean = margins()
    rows, rejected = [], []
    for unit in reserved:
        try:
            changed = margins(scale(layer, [unit], 0.5))
        except InvalidPatch as exc:
            rejected.append([unit, str(exc)])
            continue
        rms, directions = signal.encode(store.linked(layer, unit))
        rows.append(
            dict(unit=unit, rms=rms, directions=directions, changes=(changed - clean).tolist())
        )
        if len(rows) == 8:
            break
    if len(rows) != 8:
        raise ValueError("too few legal candidates, inspect rejected units")
    return dict(
        split=split,
        index=index,
        request=request.id,
        layer=layer,
        task=request.task,
        protected=request.protected,
        case_hash=digest(cases),
        rows=rows,
        rejected=rejected,
        clean=clean.tolist(),
    )


def _changes(group):
    values = np.asarray([row["changes"] for row in group["rows"]], dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[0] != 8
        or not values.shape[1]
        or values.shape[1] % 12
        or not np.isfinite(values).all()
    ):
        raise ValueError("expected eight candidates and complete finite probe blocks")
    return values.reshape(8, -1, 12)


def validate(group, split, index, folds=4):
    """Validate the full probe digest and all values, reusing original identity checks."""
    request, _, _ = _selection(split, index)
    cases = expanded_cases(request, folds)
    if group["case_hash"] != digest(cases):
        raise ValueError("expanded probe mismatch")
    baseline = np.asarray(group["clean"], dtype=np.float64)
    if baseline.shape != (len(cases),) or not np.isfinite(baseline).all():
        raise ValueError("invalid baseline measurements")
    if _changes(group).shape[1] != folds:
        raise ValueError("inconsistent fold count")
    original = dict(
        group,
        case_hash=digest(cases[:12]),
        clean=group["clean"][:12],
        rows=[dict(row, changes=row["changes"][:12]) for row in group["rows"]],
    )
    signal.validate(original, split, index)


def _channels(values):
    return values[..., :8], values[..., 8:]


def _means(values, half=None):
    sl = slice(None) if half is None else slice(half, None, 2)
    return np.stack([x[..., sl].mean(axis=(-2, -1)) for x in _channels(values)], axis=-1)


def targets(group, folds=None, half=None):
    """Return eight pairs of mean changes for a leading subset of complete blocks."""
    values = _changes(group)
    if folds is not None and (type(folds) is not int or not 1 <= folds <= values.shape[1]):
        raise ValueError("fold count exceeds available probes")
    if half not in (None, 0, 1):
        raise ValueError("invalid half")
    return _means(values[:, :folds], half)


def _cohort(groups):
    keyed = {}
    for group in groups:
        key = group["split"], group["index"]
        if key in keyed:
            raise ValueError("duplicate panel")
        folds = len(group["clean"]) // 12
        validate(group, *key, folds=folds)
        keyed[key] = group
    if not keyed or len({split for split, _ in keyed}) != 1:
        raise ValueError("expected one nonempty split")
    if len({len(g["clean"]) for g in keyed.values()}) != 1:
        raise ValueError("mixed probe counts")
    keys = sorted(keyed)
    ids = [(key, tuple(r["unit"] for r in keyed[key]["rows"])) for key in keys]
    return ids, np.stack([_changes(keyed[key]) for key in keys])


def _center(x):
    return x - x.mean(axis=1, keepdims=True)


def _ratio(a, b):
    return [float(x / y) if y > 0 else None for x, y in zip(a, b, strict=True)]


def _rms(x):
    return np.sqrt((x**2).mean(axis=(0, 1)))


def _correlation(x, y):
    return _ratio((x * y).mean(axis=(0, 1)), _rms(x) * _rms(y))


def _zeros(values):
    return [float((x == 0).mean()) for x in _channels(values)]


def _summary(ids):
    return dict(
        split=ids[0][0][0],
        panels=len(ids),
        outcomes=["target", "protected"],
        by_folds={},
    )


def reliability(groups):
    """Diagnose probe noise for each cumulative fold count.

    Split halves use alternate cases within each channel and fold, matching
    signal_report.repeatability at one fold. Replicate correlation compares
    the first k whole folds with the next k disjoint folds when available.
    A missing or zero-variance comparison returns null.
    """
    ids, values = _cohort(groups)
    result = _summary(ids)
    for k in range(1, values.shape[2] + 1):
        block = values[:, :, :k]
        y = _center(_means(block))
        other = _center(_means(values[:, :, k : 2 * k])) if 2 * k <= values.shape[2] else None
        result["by_folds"][str(k)] = dict(
            cases_per_panel=[8 * k, 4 * k],
            zero_change_fraction=_zeros(block),
            centered_rms=_rms(y).tolist(),
            split_half_correlation=_correlation(
                _center(_means(block, 0)), _center(_means(block, 1))
            ),
            replicate_correlation=_correlation(y, other) if other is not None else None,
        )
    return result


def compare_precision(reference, measured):
    """Pair matching panels and candidates over all shared leading folds.

    Use a high-precision reference. Unequal fold counts are allowed for a
    historical baseline, but numerical effects can then include batch shape.
    Relative RMSE divides by the reference within-panel RMS. Undefined ratios
    and correlations are reported as null.
    """
    ids, a = _cohort(reference)
    other, b = _cohort(measured)
    if ids != other:
        raise ValueError("mismatched panels or candidate units")
    result = _summary(ids)
    result.update(reference_folds=a.shape[2], measured_folds=b.shape[2])
    for k in range(1, min(a.shape[2], b.shape[2]) + 1):
        x, y = a[:, :, :k], b[:, :, :k]
        ref, obs = _center(_means(x)), _center(_means(y))
        err = _rms(obs - ref)
        result["by_folds"][str(k)] = dict(
            cases_per_panel=[8 * k, 4 * k],
            reference_zero_fraction=_zeros(x),
            measured_zero_fraction=_zeros(y),
            centered_correlation=_correlation(ref, obs),
            centered_rmse=err.tolist(),
            relative_centered_rmse=_ratio(err, _rms(ref)),
            mean_bias=(_means(y) - _means(x)).mean(axis=(0, 1)).tolist(),
        )
    return result
