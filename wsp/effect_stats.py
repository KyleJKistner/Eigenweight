"""Offline signed margin effects. Only train labels fit the prediction baselines.

The primary observational unit is a prompt under an intervention. Keep repeated
measurements paired. Resample connected components of the request graph, never
individual edited prompts, to quantify uncertainty in error differences.
"""

from collections import Counter, defaultdict
from math import isfinite
from numbers import Real

import numpy as np

from .tasks import PAIRS

BASELINES = ("zero", "train_mean", "metadata_ridge", "summary_ridge")
CHANNELS = ("target", "protected")


def _skill(r, e):
    if e.get("skill"):
        return e["skill"]
    if e["channel"] == "target":
        return r["task"]
    return r.get("protected") or PAIRS.get(r["task"], r["task"] + "/protected")


def _validate(rows, split=None):
    if not rows:
        raise ValueError("empty effect panel")
    seen = set()
    layouts = set()
    for row in rows:
        if row["split"] not in ("train", "dev") or split and row["split"] != split:
            raise ValueError("wrong effect split")
        if row["id"] in seen:
            raise ValueError("duplicate row id")
        seen.add(row["id"])
        if not all(row[k] for k in ("id", "request_id", "task", "intervention_hash", "examples")):
            raise ValueError("missing identifier or examples")
        if row["source"] not in ("random", "guided", "control") or row["family"] not in (
            "single",
            "group",
            "pair",
            "identity",
        ):
            raise ValueError("unknown proposal family or source")
        if not all(isinstance(row[k], Real) and isfinite(row[k]) for k in ("layer", "k", "factor")):
            raise ValueError("non-finite metadata")
        if row["k"] < 0 or not isinstance(row.get("ood", False), bool):
            raise ValueError("invalid intervention size or transfer flag")
        for vector in row["evidence"].values():
            x = np.asarray(vector, dtype=float)
            # Off-diagonal Gram entries are empty on a singleton intervention.
            if x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError("invalid weight vector")
        for e in row["examples"]:
            if not e["prompt"] or not e["source"] or e["channel"] not in CHANNELS:
                raise ValueError("incomplete prompt")
            if any(type(e[key]) is not bool for key in ("stock_hit", "edited_hit")):
                raise ValueError("expected boolean hit labels")
            if not all(
                isinstance(e[key], Real) and isfinite(e[key])
                for key in ("before", "after", "repeat_before", "repeat_after")
            ):
                raise ValueError("non-finite measurement")
        layouts.add(tuple(e["channel"] for e in row["examples"]))
    if len(layouts) != 1:
        raise ValueError("channel layout mismatch")
    return next(iter(layouts))


def _active(rows):
    return [r for r in rows if r["family"] != "identity"]


def _disjoint(train, dev):
    for key in ("id", "request_id"):
        if {r[key] for r in train} & {r[key] for r in dev}:
            raise ValueError(f"train/dev overlap in {key}")
    for key in ("prompt", "source"):
        if {e[key] for r in train for e in r["examples"]} & {
            e[key] for r in dev for e in r["examples"]
        }:
            raise ValueError(f"train/dev overlap in prompt {key}")
    if {r["intervention_hash"] for r in _active(train)} & {
        r["intervention_hash"] for r in _active(dev)
    }:
        raise ValueError("train/dev overlap in intervention_hash")

    def units(rows):
        return {
            (r.get("subject"), r["layer"], u) for r in _active(rows) for u in r.get("columns", ())
        }

    if units(train) & units(dev):
        raise ValueError("train/dev overlap in unit coordinates")


def _components(rows):
    """Tie together all reused requests, prompt sources/texts, and physical edits."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, r in enumerate(rows):
        keys = [("r", r["request_id"]), ("i", r["intervention_hash"])]
        for e in r["examples"]:
            keys.extend([("s", e["source"]), ("p", e["prompt"])])
        for k in keys:
            j = owners.setdefault(k, i)
            parent[root(i)] = root(j)
    return np.array([root(i) for i in range(len(rows))], dtype=int)


def _corr(a, b):
    x, y = a - a.mean(), b - b.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / d, -1, 1)) if d > 0 else None


def _summary(x):
    q = np.quantile(x, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
    keys = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    return dict(
        zip(keys, q.tolist()),
        mean=float(x.mean()),
        sd=float(x.std()),
        rms=float(np.sqrt(np.mean(x * x))),
    )


def _describe_block(items):
    if not items:
        return None
    labels = [e for _, e in items]
    before, after, rb, ra = (
        np.array([e[key] for e in labels], dtype=float)
        for key in ("before", "after", "repeat_before", "repeat_after")
    )
    d, repeat = after - before, ra - rb
    stock = np.array([e["stock_hit"] for e in labels])
    edited = np.array([e["edited_hit"] for e in labels])
    gain, loss = (~stock) & edited, stock & (~edited)
    changed = gain | loss

    def magnitude(mask):
        return float(np.abs(d[mask]).mean()) if mask.any() else None

    return dict(
        n=len(d),
        requests=len({r["request_id"] for r, _ in items}),
        sources=len({e["source"] for e in labels}),
        signed=_summary(d),
        absolute=_summary(abs(d)),
        negative=int((d < 0).sum()),
        positive=int((d > 0).sum()),
        zero=int((d == 0).sum()),
        flips=dict(
            n=int(changed.sum()),
            rate=float(changed.mean()),
            gains=int(gain.sum()),
            regressions=int(loss.sum()),
            unchanged_correct=int((stock & edited).sum()),
            unchanged_incorrect=int((~stock & ~edited).sum()),
            changed_mean_abs=magnitude(changed),
            unchanged_mean_abs=magnitude(~changed),
            stock_accuracy=float(stock.mean()),
            edited_accuracy=float(edited.mean()),
        ),
        repeat=dict(
            correlation=_corr(d, repeat),
            exact_fraction=float(np.mean(d == repeat)),
            sign_agreement=float(np.mean(np.sign(d) == np.sign(repeat))),
            before_mae=float(np.abs(rb - before).mean()),
            after_mae=float(np.abs(ra - after).mean()),
            error=_summary(abs(repeat - d)),
        ),
    )


def _describe(rows):
    active = _active(rows)
    items = [(r, e) for r in active for e in r["examples"]]
    identity = [(r, e) for r in rows if r["family"] == "identity" for e in r["examples"]]

    def group(key):
        buckets = defaultdict(list)
        for r, e in items:
            buckets[key(r, e)].append((r, e))
        return {k: _describe_block(bucket) for k, bucket in sorted(buckets.items())}

    overall = _describe_block(items)
    noise = _describe_block(identity)
    # A conservative diagnostic scale, not an inferential threshold.
    floors = [b["absolute"]["p95"] for b in (noise,) if b] + (
        [overall["repeat"]["error"]["p95"]] if overall else []
    )
    threshold = max(floors)
    return dict(
        rows=len(active),
        identity_rows=len(rows) - len(active),
        requests=len({r["request_id"] for r in active}),
        clusters=len(set(_components(active))),
        unique_interventions=len({r["intervention_hash"] for r in active}),
        overall=overall,
        identity=noise,
        noise_floor=dict(
            p95_abs=threshold,
            above_fraction=float(
                np.mean([abs(e["after"] - e["before"]) > threshold for _, e in items])
            )
            if items
            else None,
        ),
        by_task=group(lambda r, e: r["task"]),
        by_channel=group(lambda r, e: e["channel"]),
        by_skill=group(_skill),
        by_correctness=group(
            lambda r, e: (
                ("unchanged_correct" if e["edited_hit"] else "regression")
                if e["stock_hit"]
                else ("gain" if e["edited_hit"] else "unchanged_incorrect")
            )
        ),
        by_source=group(lambda r, e: r["source"]),
        by_family=group(lambda r, e: r["family"]),
        by_size=group(lambda r, e: str(r["k"])),
        by_factor=group(lambda r, e: str(r["factor"])),
    )


def describe(rows):
    """Raw distributions and paired repeat diagnostics. Identity rows stay separate."""
    rows = list(rows)
    _validate(rows)
    return _describe(rows)


def _features(r, summaries):
    # Explicit allow-list. No logits, hits, examples, request IDs or unit labels.
    x = {("categorical", key, str(r[key])): 1.0 for key in ("task", "family", "source", "layer")}
    for key in ("k", "factor", "layer"):
        x[key] = float(r[key])
    x["magnitude"] = (1 - r["factor"]) * np.sqrt(r["k"])
    if summaries:
        for role, values in r["evidence"].items():
            v = np.array(values, dtype=float)
            if not v.size:
                continue
            features = [
                v.mean(),
                np.abs(v).mean(),
                np.sqrt(np.mean(v * v)),
                v.std(),
                np.min(v),
                np.max(v),
                np.mean(v > 0),
                np.mean(v == 0),
            ]
            for i, f in enumerate(features):
                x[("summary", role, i)] = float(f)
    return x


def _ridge(train, y, dev, summaries):
    """Multi-output ridge. Unseen categories never create new fitted parameters."""
    a = [_features(r, summaries) for r in train]
    b = [_features(r, summaries) for r in dev]
    keys = list(dict.fromkeys(k for row in a for k in row))

    def matrix(rows):
        return np.array([[row.get(k, 0.0) for k in keys] for row in rows], dtype=float)

    x = matrix(a)
    center, sd = x.mean(axis=0), x.std(axis=0)
    ok = sd > 1e-10
    z = (x[:, ok] - center[ok]) / sd[ok]
    u = (matrix(b)[:, ok] - center[ok]) / sd[ok]
    mu = y.mean(axis=0)
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - mu))
    return u @ weights + mu


def _delta(rows):
    return np.asarray(
        [[e["after"] - e["before"] for e in r["examples"]] for r in rows], dtype=float
    )


def _metrics(y, p):
    d = p - y
    nonzero = y != 0
    return dict(
        n=len(d),
        mae=float(np.abs(d).mean()),
        rmse=float(np.sqrt(np.mean(d * d))),
        bias=float(d.mean()),
        correlation=_corr(y, p),
        nonzero=int(nonzero.sum()),
        sign_accuracy=float(np.mean(np.sign(p[nonzero]) == np.sign(y[nonzero])))
        if nonzero.any()
        else None,
    )


def _aligned(rows, truth, predictions):
    """Keep one index per prompt and one per (intervention,skill) average."""
    n, m = truth.shape
    rid = np.repeat(np.arange(n), m)
    skill = np.array([_skill(r, e) for r in rows for e in r["examples"]])
    channel = np.array([e["channel"] for r in rows for e in r["examples"]])
    groups = defaultdict(list)
    for j, key in enumerate(zip(rid, skill)):
        groups[key].append(j)
    selected = np.array([i for i, _ in groups], dtype=int)
    names = np.array([k for _, k in groups])

    def grouped(a):
        flat = a.ravel()
        return np.array([flat[g].mean() for g in groups.values()])

    return {
        "per_example": (
            rid,
            skill,
            channel,
            truth.ravel(),
            {k: p.ravel() for k, p in predictions.items()},
        ),
        "skill_means": (
            selected,
            names,
            None,
            grouped(truth),
            {k: grouped(p) for k, p in predictions.items()},
        ),
    }


def _resample(rows, clusters, draws, seed):
    """Use identical paired cluster weights across candidates, endpoints and strata."""
    rng = np.random.default_rng(seed)
    ids, membership = np.unique(clusters, return_inverse=True)
    strata = defaultdict(list)
    for g in range(len(ids)):
        tasks = tuple(sorted({rows[i]["task"] for i in np.flatnonzero(membership == g)}))
        strata[tasks].append(g)
    # A single cluster in a stratum cannot support conditional uncertainty.
    # If ties connect tasks, fall back to whole-cluster unstratified resampling.
    samples = None
    stratified = min(map(len, strata.values())) >= 2
    if len(ids) > 1:
        samples = np.zeros((draws, len(ids)))
        for members in strata.values() if stratified else [list(range(len(ids)))]:
            n = len(members)
            samples[:, members] = rng.multinomial(n, np.ones(n) / n, size=draws)
    return membership, samples, {"/".join(k): len(v) for k, v in strata.items()}, stratified


def _compare_block(rows, clusters, truth, predictions, draws, seed):
    if not rows:
        return None
    membership, samples, strata, stratified = _resample(rows, clusters, draws, seed)

    def split_metrics(y, p, labels):
        return {str(key): _metrics(y[labels == key], p[labels == key]) for key in np.unique(labels)}

    metrics = {k: {} for k in predictions}
    paired = {k: {} for k in predictions if k not in BASELINES}
    for view, (indices, skills, channels, y, models) in _aligned(rows, truth, predictions).items():
        boot = {}
        cluster = membership[indices]
        if samples is not None:
            denom = samples @ np.bincount(cluster)
        for name, p in models.items():
            metrics[name][view] = _metrics(y, p)
            sub = split_metrics(y, p, skills)
            if view == "per_example":
                metrics[name]["by_skill"] = sub
                metrics[name]["by_channel"] = split_metrics(y, p, channels)
                metrics[name]["by_family"] = split_metrics(
                    y, p, np.array([r["family"] for r in rows])[indices]
                )
                metrics[name]["by_source"] = split_metrics(
                    y, p, np.array([r["source"] for r in rows])[indices]
                )
            else:
                metrics[name]["skill_means_by_skill"] = sub
            metrics[name][view]["macro_skill"] = {
                k: float(np.mean([v[k] for v in sub.values()])) for k in ("mae", "rmse")
            }
            if samples is not None:
                err = np.abs(p - y)
                boot[name] = {
                    "mae": (samples @ np.bincount(cluster, weights=err)) / denom,
                    "rmse": np.sqrt((samples @ np.bincount(cluster, weights=err * err)) / denom),
                }
        for name, comparisons in paired.items():
            for reference in models:
                if reference == name:
                    continue
                result = comparisons.setdefault(reference, {})[view] = {}
                for key in ("mae", "rmse"):
                    ci = None
                    # Evidence reassignment links otherwise independent requests.
                    # There is no independent donor resampling in this estimator.
                    if samples is not None and "shuffled" not in (reference, name):
                        d = boot[reference][key] - boot[name][key]
                        ci = np.quantile(d, [0.025, 0.975]).tolist()
                    result[key] = dict(
                        gain=metrics[reference][view][key] - metrics[name][view][key], ci95=ci
                    )
    return dict(
        rows=len(rows),
        requests=len({r["request_id"] for r in rows}),
        clusters=len(set(membership)),
        strata=strata,
        stratified=stratified,
        factor_counts=dict(Counter(str(r["factor"]) for r in rows)),
        direction_by_family={
            k: dict(
                Counter(
                    "increase" if r["factor"] > 1 else "decrease" if r["factor"] < 1 else "none"
                    for r in rows
                    if r["family"] == k
                )
            )
            for k in sorted({r["family"] for r in rows})
        },
        bootstrap_draws=draws if samples is not None else 0,
        metrics=metrics,
        paired=paired,
    )


def compare(train, dev, predictions, *, draws=4000, seed=0):
    """Evaluate forecasts in dev row and prompt order. Positive gains mean lower error.

    Forecast arrays can include all dev rows or just nonidentity rows, in the
    order received. Identity controls never enter training or predictive evaluation.
    """
    train, dev = list(train), list(dev)
    if type(draws) is not int or draws <= 0:
        raise ValueError("expected positive bootstrap draw count")
    if _validate(train, "train") != _validate(dev, "dev"):
        raise ValueError("train/dev layout mismatch")
    _disjoint(train, dev)
    fit, held = _active(train), _active(dev)
    if not fit or not held:
        raise ValueError("need nonidentity train and dev interventions")
    if any(r.get("ood", False) for r in fit):
        raise ValueError("heldout intervention in fitting set")
    y, truth = _delta(fit), _delta(held)
    # These baselines have no prompt input. Fit one effect per skill,
    # broadcasting it within the channel instead of fitting arbitrary slots.
    layout = [e["channel"] for e in fit[0]["examples"]]
    skill_history = defaultdict(list)
    for r, values in zip(fit, y, strict=True):
        for e, v in zip(r["examples"], values, strict=True):
            skill_history[_skill(r, e)].append(v)
    skill_means = {k: np.mean(values) for k, values in skill_history.items()}
    channel_means = y.copy()
    for channel in set(layout):
        mask = np.array(layout) == channel
        channel_means[:, mask] = y[:, mask].mean(axis=1, keepdims=True)
    pred = {
        "zero": np.zeros_like(truth),
        "train_mean": np.array(
            [[skill_means.get(_skill(r, e), y.mean()) for e in r["examples"]] for r in held]
        ),
        "metadata_ridge": _ridge(fit, channel_means, held, False),
        "summary_ridge": _ridge(fit, channel_means, held, True),
    }
    for name, values in predictions.items():
        if not isinstance(name, str) or not name or name in BASELINES:
            raise ValueError("missing or reserved predictor name")
        if len(values) == len(dev):
            values = [v for r, v in zip(dev, values) if r["family"] != "identity"]
        p = np.asarray(values, dtype=float)
        if p.shape != truth.shape or not np.isfinite(p).all():
            raise ValueError(f"expected finite forecasts with shape {truth.shape} for {name}")
        pred[name] = p
    clusters = _components(held)
    result = _compare_block(held, clusters, truth, pred, draws, seed)
    ood = np.array([r.get("ood", False) for r in held])

    def subset(mask):
        return _compare_block(
            [r for r, m in zip(held, mask) if m],
            clusters[mask],
            truth[mask],
            {k: p[mask] for k, p in pred.items()},
            draws,
            seed,
        )

    strengths = {(r["family"], r["k"], round(abs(1 - r["factor"]), 10)) for r in fit}
    overlap = sum(
        (r["family"], r["k"], round(abs(1 - r["factor"]), 10)) in strengths
        for r in held
        if r.get("ood", False)
    )
    transfer = {
        "in_distribution": subset(~ood),
        "heldout_strength": subset(ood),
        "flagged_strength_also_in_training": overlap,
        "unseen_tasks": sorted({r["task"] for r in held} - {r["task"] for r in fit}),
        "unseen_layers": sorted({r["layer"] for r in held} - {r["layer"] for r in fit}),
        "unseen_factors": sorted({r["factor"] for r in held} - {r["factor"] for r in fit}),
    }
    return dict(
        result,
        train=_describe(train),
        dev=_describe(dev),
        transfer=transfer,
        seed=seed,
        heldout="development requests, sources and nonidentity interventions",
        uncertainty="Paired percentile bootstrap of connected request groups. Within task sets "
        "when every stratum has replication, otherwise unstratified. Positive gains favor the "
        "candidate. Conditional on fitted models and subject.",
        gain_definition="reference_error - candidate_error",
    )
