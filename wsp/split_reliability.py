"""Sensitivity of split-half agreement to the stimulus partition.

For each available cumulative prefix of one to four folds, split each panel's
target and protected stimuli independently. A draw samples without replacement
within a channel. Both halves have equal size, cover all observed stimuli and
are shared across the eight candidate edits. A partition may recur in another
draw. The observations, checkpoint, candidate units and panels stay fixed.

Correlations describe stability conditional on these measurements. The
percentiles summarize stimulus partitions. They provide neither additional
trials nor confidence intervals. Neighboring fold counts reuse observations.

Pooled correlation concatenates the within-panel centered candidate means.
Equal-panel correlation averages individual panel correlations, omitting any
whose half has zero variance. The latter limits the influence of high-amplitude
panels. The alternating partition always uses even versus odd stimulus indices
within each channel, matching precision.reliability.
"""

import numpy as np

from . import precision
from .common import seedof


def _partitions(panel_id, channel, folds, width, draws, seed):
    """One independent stream per panel and channel, stable under cohort reordering."""
    key = seedof("split-reliability-v1", seed, *panel_id, channel, folds)
    rng = np.random.Generator(np.random.PCG64(key))
    # permuted shuffles each row independently, unlike permutation on a 2-D array.
    left = np.arange(width) < width // 2
    return rng.permuted(np.broadcast_to(left, (draws, width)), axis=1)


def _divide(x, y):
    result = np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)
    return np.clip(result, -1.0, 1.0)


def _moments(left, right):
    """Sufficient statistics for pooled and equal-panel correlations."""
    a = left - left.mean(axis=-1, keepdims=True)
    b = right - right.mean(axis=-1, keepdims=True)
    xy = (a * b).sum(axis=-1)
    xx = (a * a).sum(axis=-1)
    yy = (b * b).sum(axis=-1)
    corr = _divide(xy, np.sqrt(xx) * np.sqrt(yy))
    valid = np.isfinite(corr)
    return np.stack([xy, xx, yy, np.where(valid, corr, 0.0), valid], axis=-1)


def _scores(totals):
    xy, xx, yy, summed, count = np.moveaxis(totals, -1, 0)
    return dict(
        pooled=_divide(xy, np.sqrt(xx) * np.sqrt(yy)),
        equal_panel=_divide(summed, count),
    )


def _leave_one_out(stats):
    # Avoid subtracting a dominant panel's sum of squares from the total.
    zero = np.zeros_like(stats[:1])
    before = np.concatenate([zero, np.cumsum(stats[:-1], axis=0)])
    after = np.concatenate([np.cumsum(stats[:0:-1], axis=0)[::-1], zero])
    return _scores(before + after)


def _number(value):
    return float(value) if np.isfinite(value) else None


def _summarize(values, alternating, omitted, indices):
    valid = values[np.isfinite(values)]
    p10, median, p90 = np.quantile(valid, [0.1, 0.5, 0.9]) if valid.size else (np.nan,) * 3
    return dict(
        valid_draws=int(valid.size),
        p10=_number(p10),
        median=_number(median),
        p90=_number(p90),
        alternating=_number(alternating),
        alternating_leave_one_out={
            str(index): _number(r) for index, r in zip(indices, omitted, strict=True)
        },
    )


def _channel(ids, data, channel, folds, draws, seed):
    # Each matrix has one row per stimulus and one column per candidate.
    panels = data.reshape(len(ids), 8, -1).transpose(0, 2, 1)
    width = panels.shape[1]
    alternating = _moments(panels[:, ::2].mean(axis=1), panels[:, 1::2].mean(axis=1))
    full = _scores(alternating.sum(axis=0))
    omitted = _leave_one_out(alternating)
    # Accumulate by panel so peak memory is independent of cohort size for the draws.
    totals = np.zeros((draws, 5), dtype=np.float64)
    for (panel_id, _), panel in zip(ids, panels, strict=True):
        mask = _partitions(panel_id, channel, folds, width, draws, seed)
        left = (mask @ panel) / (width // 2)
        right = (~mask @ panel) / (width // 2)
        totals += _moments(left, right)
    indices = [key[1] for key, _ in ids]
    result = {
        name: _summarize(values, full[name], omitted[name], indices)
        for name, values in _scores(totals).items()
    }
    result["cases_per_half"] = width // 2
    result["equal_panel"].update(
        alternating_defined_panels=int(alternating[:, 4].sum()),
        min_defined_panels=int(totals[:, 4].min()),
        max_defined_panels=int(totals[:, 4].max()),
    )
    return result


def analyze(groups, draws=1000, seed=774):
    """Summarize balanced partitions and alternating leave-one-panel-out sensitivity.

    Pass one cohort of original or expanded raw panels from a single split.
    In by_folds[str(k)][channel], each omitted-panel key identifies that panel's
    original split index. Undefined estimates are null. Each channel uses all
    available stimuli from the leading k folds before random partitioning.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("expected a positive draw count and integer seed")
    ids, values = precision._cohort(groups)
    result = precision._summary(ids)
    result.update(
        draws=draws,
        seed=seed,
        scope=(
            "Conditional on these panels, candidates, checkpoint and measured stimuli. "
            "Repeated stimulus partitions create no new trials. Percentiles describe "
            "partition sensitivity and are not confidence intervals."
        ),
    )
    for k in range(1, min(values.shape[2], 4) + 1):
        channels = precision._channels(values[:, :, :k])
        result["by_folds"][str(k)] = {
            name: _channel(ids, data, name, k, draws, seed)
            for name, data in zip(result["outcomes"], channels, strict=True)
        }
    return result
