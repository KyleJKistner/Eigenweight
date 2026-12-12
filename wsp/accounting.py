"""Turn observed usage into cost and throughput reports without guessing a CU price."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .common import read


def ledger(paths):
    total = defaultdict(float)
    stages = defaultdict(lambda: defaultdict(float))
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            for key in ("prefill", "sample", "train", "forward", "seconds", "estimated_token_usd"):
                total[key] += r[key]
                stages[r["stage"]][key] += r[key]
            stages[r["stage"]]["calls"] += 1
    return dict(totals=dict(total), stages={k: dict(v) for k, v in stages.items()})


def colab_cost(*, seconds, units_hour, price=None):
    if min(seconds, units_hour) < 0 or price is not None and price < 0:
        raise ValueError("negative time or cost")
    units = seconds * units_hour / 3600
    return dict(
        wall_seconds=seconds,
        estimated_units=units,
        usd_per_unit=price,
        estimated_gpu_usd=units * price if price is not None else None,
    )


def label_cost(file):
    phases = defaultdict(lambda: defaultdict(float))
    requests = 0
    wall = 0.0
    for line in Path(file).read_text().splitlines():
        r = json.loads(line)
        requests += 1
        wall += r["wall_seconds"]
        for k, entry in r["phases"].items():
            for field in ("calls", "seconds", "cases"):
                phases[k][field] += entry[field]
        # Some bank versions include discovery calls in the proposal time.
        if (
            not any(k.startswith("discovery") for k in r["phases"])
            and r["phases"]["proposal"]["cases"] == 0
        ):
            phases["proposal"]["cases"] += 5 * r["discovery_cases"]
    return dict(
        requests=requests, wall_seconds=wall, phases={k: dict(v) for k, v in phases.items()}
    )


def projection(folders, warmup=20):
    """Require 100 measured updates of each phase after warm-up."""
    timings = defaultdict(list)
    for folder in folders:
        for file in Path(folder).glob("*/*/*.json"):
            stage = file.stem
            if stage not in ("direct", "effects", "endpoints", "sft"):
                continue
            target = "supervised" if stage == "sft" else "intermediate"
            timings[target].extend(u["elapsed_seconds"] for u in read(file)["updates"][warmup:])
    counts = {k: len(timings[k]) for k in ("intermediate", "supervised")}
    ready = min(counts.values()) >= 100
    return dict(
        measured_updates=counts,
        ready=ready,
        training_hours=(9000 * mean(timings["intermediate"]) + 2250 * mean(timings["supervised"]))
        / 3600
        if ready
        else None,
        maximum_positions=3 * 3 * (1000 + 250) * 4 * 4096,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ledgers", nargs="*")
    p.add_argument("--fit", action="append", default=[])
    p.add_argument("--bank-costs")
    p.add_argument("--colab-seconds", type=float)
    p.add_argument("--units-hour", type=float)
    p.add_argument("--usd-per-unit", type=float)
    a = p.parse_args()
    out = ledger(a.ledgers)
    if a.fit:
        out["projection"] = projection(a.fit)
    if a.bank_costs:
        out["labels"] = label_cost(a.bank_costs)
    if a.colab_seconds is not None:
        if a.units_hour is None:
            p.error("provide the measured rate in --units-hour")
        out["colab"] = colab_cost(
            seconds=a.colab_seconds, units_hour=a.units_hour, price=a.usd_per_unit
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
