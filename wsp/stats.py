"""Predeclared decisions, lineage-level inference and paired preservation audits."""

import argparse
import json
import math
from collections import defaultdict
from itertools import chain
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import nct, t

from .common import digest, lock, read
from .tasks import TASKS


def _finite(values):
    x = np.asarray(list(values), dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("empty or nonfinite measurements")
    return x


def _interval(values):
    x = _finite(values)
    n, m = len(x), float(x.mean())
    h = float(x.std(ddof=1) * t.ppf(0.975, n - 1) / math.sqrt(n)) if n > 1 else None
    return {"n": n, "estimate": m, "ci95": [m - h, m + h] if n > 1 else None}


def pilot_gate(rows, *, seed=0, draws=10000):
    """Equal-task mean of paired differences. Retain failed edits at the floor."""
    if draws <= 0:
        raise ValueError("positive draw count required")
    groups = defaultdict(list)
    seen = set()
    reduced = False
    for row in rows:
        reduced |= bool(row.get("small", False) or row.get("exploratory"))
        if row["task"] not in TASKS:
            raise ValueError("unknown pilot task")
        if "request" in row:
            if row["request"] in seen:
                raise ValueError("duplicate pilot request")
            seen.add(row["request"])
        raw = [row[k] for k in ("search", "no_change", "random")]
        values = _finite(x["score"] if isinstance(x, dict) else x for x in raw)
        if values[1] or abs(values).max() > 100:
            raise ValueError("invalid pilot scores")
        groups[row["task"]].append(values[0] - values[1:])
    if not groups:
        raise ValueError("empty pilot")
    full = not reduced and all(len(groups.get(k, ())) == 8 for k in TASKS)
    rng = np.random.default_rng(seed)
    boots, centers = [], []
    for task, samples in sorted(groups.items()):
        x = np.stack(samples)
        centers.append(x.mean(0))
        boots.append(x[rng.integers(len(x), size=(draws, len(x)))].mean(1))
    lo, hi = np.quantile(np.mean(boots, 0), [0.05, 0.95], axis=0)
    estimates = np.mean(centers, 0)
    report = {
        "passed": bool(full and np.all((estimates >= 3) & (lo > 0))),
        "complete": full,
        "counts": {k: len(v) for k, v in groups.items()},
        "draws": draws,
        "seed": seed,
    }
    for i, k in enumerate(("no_change", "random")):
        report[k] = {
            "estimate": float(estimates[i]),
            "lower90": float(lo[i]),
            "upper90": float(hi[i]),
        }
    return report


def paired_sources(sources, stock, edited):
    """Treat all paraphrases of one source as one independent unit."""
    clusters = defaultdict(list)
    for s, a, b in zip(sources, stock, edited, strict=True):
        if a not in (True, False) or b not in (True, False):
            raise ValueError("expected correctness indicators")
        clusters[s].append(100.0 * (int(b) - int(a)))
    means = [mean(v) for v in clusters.values()]
    return {
        **_interval(means),
        "cases": sum(map(len, clusters.values())),
        "regressions": sum(x < 0 for x in chain.from_iterable(clusters.values())),
    }


def time_limit(seconds):
    timings = _finite(seconds)
    if timings.min() <= 0:
        raise ValueError("nonpositive baseline time")
    return float(2 * np.percentile(timings, 95))


def match_budget(rows, keys=("tokens", "work"), tolerance=0.05):
    rows = list(rows)
    if len(rows) < 2:
        raise ValueError("at least two fits required")
    spread = {}
    for key in keys:
        x = _finite(r[key] for r in rows)
        if min(x) <= 0:
            raise ValueError("positive budgets required")
        spread[key] = float((max(x) - min(x)) / min(x))
    return {"spread": spread, "matched": max(spread.values()) <= tolerance}


def select_agent(rows, ceiling):
    """Select by development score over the same requests. Tie-break by cost and name."""
    agents = defaultdict(dict)
    for r in rows:
        if r["split"] != "dev" or r["request"] in agents[r["agent"]]:
            raise ValueError("expected unique development requests by agent")
        if _finite([r["cost"], r["score"]])[0] < 0:
            raise ValueError("negative cost")
        agents[r["agent"]][r["request"]] = r
    seen = set().union(*(set(a) for a in agents.values()))
    ranking = []
    for agent, entries in agents.items():
        if set(entries) != seen:
            raise ValueError("unpaired development requests")
        cost = sum(r["cost"] for r in entries.values())
        if cost <= ceiling:
            ranking.append(
                {"agent": agent, "cost": cost, "score": mean(r["score"] for r in entries.values())}
            )
    if not ranking:
        raise ValueError("no complete agent below cost ceiling")
    return min(ranking, key=lambda r: (-r["score"], r["cost"], r["agent"]))


def lineages(manifest):
    """Weak components of the full ancestry DAG. Include base models and all merge parents."""
    entries = {r["id"]: r for r in manifest}
    if len(entries) != len(manifest) or not entries:
        raise ValueError("duplicate or empty subject manifest")
    parent = {k: k for k in entries}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    active, done = set(), set()

    def visit(k):
        if k in active or k not in entries:
            raise ValueError(f"missing parent or cyclic ancestry: {k}")
        if k in done:
            return
        active.add(k)
        for p in entries[k].get("parents", []):
            visit(p)
            a, b = sorted([root(p), root(k)])
            parent[b] = a
        active.remove(k)
        done.add(k)

    for k in entries:
        visit(k)
    groups = {}
    splits = {}
    owners = {}
    for k, entry in entries.items():
        sha = entry.get("sha256")
        if sha and owners.setdefault(sha, root(k)) != root(k):
            raise ValueError("one checkpoint cannot represent independent lineages")
    for k, entry in entries.items():
        lineage = root(k)
        groups[k] = lineage
        if split := entry.get("split"):
            if split != splits.setdefault(lineage, split):
                raise ValueError("related subjects cross splits")
    return groups


def required_lineages(sd, effect=5.0, alpha=0.05, power=0.8):
    """Minimum n for a two-sided paired t test by the noncentral t distribution."""
    if not (math.isfinite(sd) and sd >= 0 and effect > 0 and 0 < alpha < 1 and 0 < power < 1):
        raise ValueError("invalid power inputs")
    if not sd:
        return 2

    def achieved(n):
        c = t.ppf(1 - alpha / 2, n - 1)
        shift = effect * math.sqrt(n) / sd
        return float(nct.cdf(-c, n - 1, shift) + nct.sf(c, n - 1, shift))

    low, high = 1, 2
    while achieved(high) < power:
        high *= 2
    while high - low > 1:
        mid = (high + low) // 2
        if achieved(mid) >= power:
            high = mid
        else:
            low = mid
    return high


def _paired(rows, manifest, split, arms, system):
    """Return per-lineage by seed means, after averaging requests, tasks and siblings."""
    if system not in ("hybrid", "tools"):
        raise ValueError("unknown paired experiment")
    group = lineages(manifest)
    planned = {r["id"] for r in manifest if r.get("split") == split}
    hashes = {r["id"]: r.get("sha256") for r in manifest}
    if not planned:
        raise ValueError(f"empty {split} split")
    cells, seeds, questions = defaultdict(dict), set(), defaultdict(set)
    checks = {}
    for r in rows:
        if r.get("exploratory"):
            raise ValueError("exploratory measurements cannot enter confirmatory statistics")
        if r["subject"] not in planned or r.get("split", split) != split:
            raise ValueError(f"unexpected subject or split for {split}")
        if r.get("subject_sha256") != hashes[r["subject"]]:
            raise ValueError("subject does not match the registered checkpoint")
        if r["arm"] not in arms or r["task"] not in TASKS:
            raise ValueError("unexpected arm or task")
        if (
            r.get("system", "hybrid") != system
            or r.get("online", False)
            or not r.get("pre_online", True)
        ):
            raise ValueError(f"expected only pre-RL {system} measurements")
        if (system == "hybrid" and r.get("token_width", 256) != 256) or (
            system == "tools" and r.get("token_width") not in (None, 0)
        ):
            raise ValueError(
                "primary requires 256-value tokens and tools must omit numerical tokens"
            )
        if type(r["seed"]) is not int:
            raise ValueError("expected an integer seed")
        seed = r["seed"]
        seeds.add(seed)
        # If supplied, curriculum/data order and budget locks must agree within each seed.
        for field in ("data_order", "budget_hash", "warmup_hash"):
            if field in r and checks.setdefault((seed, field), r[field]) != r[field]:
                raise ValueError(f"unmatched {field}")
        q = (r["task"], r["request"])
        key = (r["subject"], seed, *q)
        if r["arm"] in cells[key]:
            raise ValueError("duplicate paired measurement")
        score = float(r["score"])
        if not -100 <= score <= 100:
            raise ValueError("bad score")
        cells[key][r["arm"]] = score
        questions[(r["subject"], seed)].add(q)
    if not cells:
        raise ValueError("empty results")
    reference = next(iter(questions.values()))
    if len({q[1] for q in reference}) != len(reference):
        raise ValueError("request ID reused between tasks")
    if any(len(v) != len(arms) for v in cells.values()) or any(
        v != reference for v in questions.values()
    ):
        raise ValueError("unpaired requests or missing arm")
    subjects = {k[0] for k in questions}
    if len(questions) != len(subjects) * len(seeds):
        raise ValueError("incomplete subject × seed pairing")
    means = defaultdict(list)
    for (subject, seed, task, req), scores in cells.items():
        means[(subject, seed, task)].append([scores[a] for a in arms])
    counts = {task: sum(t == task for t, _ in reference) for task in TASKS}
    conditions = {
        "all_subjects": planned == subjects,
        "three_seeds": len(seeds) == 3,
        "balanced_requests": all(c == 8 for c in counts.values()),
    }
    by_lineage = defaultdict(list)
    for subject in sorted(subjects):
        by_lineage[group[subject]].append(
            [
                np.mean(
                    [
                        np.mean(means[subject, seed, task], axis=0)
                        for task, n in counts.items()
                        if n
                    ],
                    axis=0,
                )
                for seed in sorted(seeds)
            ]
        )
    array = np.stack([np.mean(v, axis=0) for v in by_lineage.values()])
    meta = {
        "conditions": conditions,
        "counts": counts,
        "seeds": sorted(seeds),
        "lineages": list(by_lineage),
        "requests": sorted(q[1] for q in reference),
    }
    return array, meta


def lock_power(rows, manifest, path, *, system="hybrid"):
    """Exclusively create a design from development scores and the prospective subject roster."""
    rows = list(rows)
    arms = (
        ("effects", "direct", "endpoints")
        if any(r["arm"] == "endpoints" for r in rows)
        else ("effects", "direct")
    )
    x, meta = _paired(rows, manifest, "dev", arms, system)
    if len(x) < 2 or not all(meta["conditions"].values()):
        raise ValueError("need at least two independent, complete development lineages")
    sd = float((x[:, :, 0] - x[:, :, 1]).mean(axis=1).std(ddof=1))
    data = {
        "system": system,
        "manifest": manifest,
        "development": meta,
        "dev_hash": digest(rows),
        "sd": sd,
        "effect": 5.0,
        "alpha": 0.05,
        "power": 0.8,
        "required": required_lineages(sd),
    }
    obj = {**data, "checksum": digest(data)}
    lock(path, obj)
    return obj


def _contrast(d, meta, eligible):
    per_lineage = d.mean(axis=1)
    report = {
        "cases": dict(zip(meta["lineages"], per_lineage.tolist())),
        "per_seed_cases": {str(s): d[:, i].tolist() for i, s in enumerate(meta["seeds"])},
        "advance": False,
        "at_least_five": False,
    }
    if eligible:
        stats = _interval(per_lineage)
        lower = stats["ci95"][0]
        report.update(
            stats,
            advance=stats["estimate"] >= 5 and lower > 0,
            at_least_five=lower > 5,
            seeds={str(s): _interval(d[:, i]) for i, s in enumerate(meta["seeds"])},
            omit_seed={
                str(s): _interval(np.delete(d, i, axis=1).mean(1))
                for i, s in enumerate(meta["seeds"])
            },
        )
    return report


def _analysis(rows, plan, split, system):
    if plan["checksum"] != digest({k: v for k, v in plan.items() if k != "checksum"}):
        raise ValueError("changed sample lock")
    if plan["system"] != system:
        raise ValueError(f"wrong design file for {system}")
    if split not in ("test", "replicate"):
        raise ValueError("primary analysis requires locked test or replication subjects")
    manifest = plan["manifest"]
    if split == "replicate":
        by_family = {
            k: {r.get("family") for r in manifest if r.get("split") == k}
            for k in ("test", "replicate")
        }
        if None in set().union(*by_family.values()) or by_family["test"] & by_family["replicate"]:
            raise ValueError("replication requires a different named family")
    x, meta = _paired(rows, manifest, split, ("effects", "direct", "endpoints"), system)
    if set(plan["development"]["requests"]) & set(meta["requests"]):
        raise ValueError("test requests overlap development")
    conditions = meta["conditions"]
    conditions.update(
        locked_seeds=meta["seeds"] == plan["development"]["seeds"],
        enough_lineages=len(x) >= plan["required"],
    )
    eligible = all(conditions.values())
    first = _contrast(x[:, :, 0] - x[:, :, 1], meta, eligible)
    return {
        **meta,
        "system": system,
        "primary": system == "hybrid",
        "split": split,
        "required": plan["required"],
        "case_studies_only": not eligible,
        "effects_minus_direct": first,
        "effects_minus_endpoints": (
            _contrast(x[:, :, 0] - x[:, :, 2], meta, eligible) if first["advance"] else None
        ),
    }


def primary(rows, plan, split="test"):
    return _analysis(rows, plan, split, "hybrid")


def tools_analysis(rows, plan, split="test"):
    """Secondary comparison with its own development lineages and power lock."""
    return _analysis(rows, plan, split, "tools")


def _rows(path):
    data = Path(path).read_text()
    return (
        json.loads(data)
        if data.lstrip().startswith("[")
        else [json.loads(line) for line in data.splitlines() if line.strip()]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="cmd")
    for name, fields in (
        ("lock", ("data", "manifest", "plan")),
        ("primary", ("data", "plan")),
        ("tools", ("data", "plan")),
        ("pilot", ("data",)),
    ):
        sub = subs.add_parser(name)
        for field in fields:
            sub.add_argument(field)
        if name == "lock":
            sub.add_argument("--system", choices=("hybrid", "tools"), default="hybrid")
        if name in ("primary", "tools"):
            sub.add_argument("--split", choices=("test", "replicate"), default="test")
    args = parser.parse_args()
    rows = _rows(args.data)
    if args.cmd == "lock":
        result = lock_power(rows, read(args.manifest), args.plan, system=args.system)
    elif args.cmd == "primary":
        result = primary(rows, read(args.plan), args.split)
    elif args.cmd == "tools":
        result = tools_analysis(rows, read(args.plan), args.split)
    else:
        result = pilot_gate(rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
