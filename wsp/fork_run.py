"""A small FP32 data-diversity experiment, separate from the long learning curve."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import monotonic
import json

import numpy as np

from .common import digest, lock, read, seedof
from .fork_data import STUDY, load, load_reference
from .signal_analysis import analyze
from .signal_batch import measure, TREATMENTS
from .signal_run import FREE, step
from .weight_signal import inputs, targets

BLOCK = 64
BATCH = 8
ARMS = ("untrained", "shared", "fresh", "repeat")


def order(arm, seed):
    """The paired branches reuse the same order within their respective blocks."""
    if arm not in ARMS[1:]:
        raise ValueError("unsupported arm")
    rng = np.random.default_rng(seedof(STUDY, seed, int(arm != "shared")))
    ids = rng.permutation(BLOCK) + (BLOCK if arm == "fresh" else 0)
    return ids.reshape(-1, BATCH).tolist()


def plan(train, dev, cfg, seed):
    if (
        len(train) != 16
        or len(dev) != 8
        or any(r.get("split") != "train" for r in train)
        or any(r.get("split") != "dev" for r in dev)
    ):
        raise ValueError("unexpected cohorts")
    if cfg.model != FREE or cfg.allow_paid or cfg.ttl != 86400:
        raise ValueError("expected free Mini with 24-hour checkpoints")
    y = np.stack([targets(g) for g in train[:8]])
    scale = np.sqrt((y**2).mean(axis=(0, 1)))
    if not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("no usable variance in shared target")
    return dict(
        study=STUDY,
        seed=seed,
        config=asdict(cfg),
        train=digest(train),
        dev=digest(dev),
        scale=scale.tolist(),
        batch_size=BATCH,
        schedule={arm: order(arm, seed) for arm in ARMS[1:]},
        treatments={k: list(TREATMENTS if k == "fresh" else ("correct",)) for k in ARMS},
        primary="target within-panel MSE",
        measures=["target", "protected"],
    )


def _receipt(path, design, arm, parent):
    item = read(path)
    if item["run"] != digest(design) or item["arm"] != arm or item["parent"] != parent:
        raise ValueError("checkpoint comes from a different run")
    steps = item["updates"]
    if [r["rows"] for r in steps] != design["schedule"][arm][: len(steps)]:
        raise ValueError("invalid step order")
    if len(steps) not in (4, 8) or not item["state"]:
        raise ValueError("invalid checkpoint")
    return item


def _train(b, root, design, train, arm, parent=None):
    label = design["seed"]
    out = root / arm
    end = out / "frozen.json"
    mid = out / "mid.json"
    if end.exists():
        item = _receipt(end, design, arm, parent)
        if len(item["updates"]) != 8:
            raise ValueError("incomplete endpoint")
        return item["state"]
    saved = _receipt(mid, design, arm, parent) if mid.exists() else {}
    previous = saved.get("state", parent)
    client = b.new(label, previous, resume=bool(previous))
    steps = saved.get("updates", [])
    scale = np.asarray(design["scale"])
    tokenizer = b.fmt.tokenizer
    cache = {}
    for i, batch in enumerate(design["schedule"][arm], 1):
        if i <= len(steps):
            continue
        xx, yy = [], []
        for index in batch:
            g, k = divmod(index, 8)
            if g not in cache:
                cache[g] = inputs(train[g], tokenizer)
            xx.append(cache[g][k])
            yy.append(targets(train[g])[k] / scale)
        t = monotonic()
        mse = step(b, client, xx, np.asarray(yy))
        seconds = monotonic() - t
        steps.append(dict(rows=batch, token_hash=digest(xx), mse=mse, seconds=seconds))
        print(arm, "step", i, "loss", round(mse, 5), "seconds", round(seconds, 1), flush=True)
        if i in (4, 8):
            state = (
                client.save_state(f"signal-fork-{label}-{arm}-{i}", ttl_seconds=b.cfg.ttl)
                .result()
                .path
            )
            lock(
                mid if i == 4 else end,
                dict(
                    run=digest(design),
                    arm=arm,
                    parent=parent,
                    state=state,
                    updates=steps,
                    study=STUDY,
                    exploratory=True,
                ),
            )
    return state


def _check_prediction(row, design, arm, state):
    expected = (arm, design["seed"], design["dev"], digest(state), digest(design))
    if (row["arm"], row["seed"], row["panel_hash"], row["checkpoint"], row["run"]) != expected:
        raise ValueError("different frozen predictor")
    count = {"untrained": 0, "shared": 64, "fresh": 128, "repeat": 128}[arm]
    if row["seen"] != count or row.get("split", "dev") != "dev":
        raise ValueError("unexpected measurement cohort or training exposure")
    if row["prediction_hash"] != digest(row["predictions"]) or set(row["predictions"]) != set(
        design["treatments"][arm]
    ):
        raise ValueError("altered predictions")


def _predict(b, root, design, dev, arm, state, rows_per_call):
    out = root / arm
    dst = out / "predictions.json"
    if dst.exists():
        _check_prediction(read(dst), design, arm, state)
        return
    cache = out / "eval"
    lock(
        cache / "design.json",
        dict(
            run=digest(design),
            checkpoint=digest(state),
            panels=digest(dev),
            arm=arm,
            scale=design["scale"],
        ),
    )
    client = b.new(design["seed"], state, resume=False)
    t = monotonic()
    result = measure(
        b,
        client,
        dev,
        design["scale"],
        cache=cache,
        rows_per_call=rows_per_call,
        treatments=design["treatments"][arm],
    )
    row = dict(
        **result,
        seed=design["seed"],
        arm=arm,
        split="dev",
        run=digest(design),
        checkpoint=digest(state),
        prediction_hash=digest(result["predictions"]),
        seen={"untrained": 0, "shared": 64, "fresh": 128, "repeat": 128}[arm],
    )
    _check_prediction(row, design, arm, state)
    lock(dst, row)
    print(arm, "measurements complete", round(monotonic() - t, 1), "seconds", flush=True)


def _dataset(root, source):
    if source == "a100":
        return load(root / "bank")
    if source == "cpu":
        return load_reference(root / "cpu")
    raise ValueError("unknown source")


def score(root):
    design = read(root / "design.json")
    train, dev = _dataset(root, design["source"])
    if design["study"] != STUDY or (digest(train), digest(dev)) != (design["train"], design["dev"]):
        raise ValueError("study or panels changed")
    pred = {}
    states = {"untrained": None}
    for arm in ARMS:
        if arm != "untrained":
            item = _receipt(root / arm / "frozen.json", design, arm, states.get("shared"))
            if len(item["updates"]) != 8:
                raise ValueError("incomplete endpoint")
            states[arm] = item["state"]
        row = read(root / arm / "predictions.json")
        _check_prediction(row, design, arm, states[arm])
        pred[arm] = row
    if len(set(states.values())) != len(states):
        raise ValueError("duplicate endpoint")
    result = analyze(train, dev, pred)
    lock(root / "analysis.json", result)
    return result


def fit(root, probe, seed=774, rows_per_call=32, parallel=True, source="a100"):
    from .tinker_backend import Backend, Config

    cfg = Config()
    if not probe.get("passed") or digest(probe.get("config")) != digest(asdict(cfg)):
        raise ValueError("a matching continuous-loss probe is required")
    train, dev = _dataset(root, source)
    design = dict(plan(train, dev, cfg, seed), source=source)
    lock(root / "design.json", design)
    if (root / "analysis.json").exists():
        return score(root)

    def make(arm):
        return Backend(cfg, out=root / arm)

    def train_arm(arm, parent=None):
        b = make(arm)
        with b.service:
            return _train(b, root, design, train, arm, parent)

    def evaluate(arm, state):
        b = make(arm)
        with b.service:
            _predict(b, root, design, dev, arm, state, rows_per_call)

    def branch(arm, parent):
        state = train_arm(arm, parent)
        evaluate(arm, state)
        return state

    with ThreadPoolExecutor(max_workers=2 if parallel else 1) as workers:
        common = workers.submit(train_arm, "shared")
        base = workers.submit(evaluate, "untrained", None)
        parent = common.result()
        children = [workers.submit(branch, arm, parent) for arm in ("fresh", "repeat")]
        shared = workers.submit(evaluate, "shared", parent)
        for job in [base, *children, shared]:
            job.result()
    return score(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["collect", "reference", "half", "cross-device", "fit", "score"]
    )
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session")
    p.add_argument("--subject", type=Path)
    p.add_argument("--source", choices=["a100", "cpu"], default="a100")
    p.add_argument("--probe", type=Path)
    p.add_argument("--serial", action="store_true")
    p.add_argument("--seed", type=int, default=774)
    p.add_argument("--rows-per-call", type=int, default=32)
    a = p.parse_args()
    start = monotonic()
    if a.command in ("reference", "half"):
        from .fork_data import collect_cpu

        if not a.subject:
            p.error("a pinned local model is required")
        if a.command == "reference":
            collect_cpu(a.subject, a.root / "cpu")
        else:
            from .fork_data import collect_half

            collect_half(a.subject, a.root)
    elif a.command == "cross-device":
        from .fork_data import cross_device

        cross_device(a.root)
    elif a.command == "collect":
        if not a.session:
            p.error("use a deployed session")
        from .colab import Colab
        from .fork_data import collect

        collect(Colab(a.session), a.root / "bank")
    else:
        if a.command == "fit":
            if not a.probe or a.rows_per_call < 4 or a.rows_per_call % 4:
                p.error("supply a calibration report and a multiple of four for evaluation batches")
            result = fit(a.root, read(a.probe), a.seed, a.rows_per_call, not a.serial, a.source)
        else:
            result = score(a.root)
        print(json.dumps({k: v["centered_rmse"] for k, v in result["by_condition"].items()}))
    with (a.root / "commands.jsonl").open("a") as f:
        f.write(json.dumps(dict(command=a.command, seconds=monotonic() - start)) + "\n")


if __name__ == "__main__":
    main()
