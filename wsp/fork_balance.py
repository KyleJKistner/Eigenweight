"""Post hoc development check. Never update a checkpoint from these measurements."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .common import digest, read, lock
from .fork_data import FOLDS, collapse, load_reference
from .fork_run import ARMS, _check_prediction, _receipt, _predict
from .panels import QWEN_SHA
from .precision import validate, expanded_cases, expanded_panel, reliability
from .signal_analysis import analyze
from .weight_signal import design as allocation

START = 8
STOP = 16


def collect(root, subject_path):
    from .rendering import ChatSubject, fingerprint
    from .verifier import Verifier

    if fingerprint(subject_path) != QWEN_SHA:
        raise ValueError("expected the pinned model")
    original = read(root / "cpu" / "design.json")
    out = root / "supplement"
    with Verifier(
        subject_path, device="cpu", dtype="float32", max_new_tokens=8, batch_size=64
    ) as v:
        if v.spec != original["config"]:
            raise ValueError("match the original reference")
        lock(
            out / "design.json",
            dict(
                original=original,
                purpose="post-hoc development panels matched to the second training block",
                split="dev",
                start=START,
                count=STOP - START,
            ),
        )
        s = ChatSubject(v)
        for i in range(START, STOP):
            dest = out / f"dev-{i}.json"
            if not dest.exists():
                t = monotonic()
                g = expanded_panel(s, "dev", i, FOLDS)
                validate(g, "dev", i, FOLDS)
                lock(dest, dict(panel=g, seconds=monotonic() - t))
    load(root)


def load(root):
    primary = read(root / "design.json")
    if primary["source"] != "cpu":
        raise ValueError("this extension uses matched FP32 CPU measurements")
    train, dev = load_reference(root / "cpu")
    if primary["train"] != digest(train) or primary["dev"] != digest(dev):
        raise ValueError("changed primary measurements")
    out = root / "supplement"
    design = read(out / "design.json")
    if design["original"] != read(root / "cpu" / "design.json") or (
        design["split"],
        design["start"],
        design["count"],
    ) != ("dev", START, STOP - START):
        raise ValueError("changed follow-up cohort")
    raw = []
    for i in range(START, STOP):
        g = read(out / f"dev-{i}.json")["panel"]
        validate(g, "dev", i, FOLDS)
        raw.append(g)
    extra = list(map(collapse, raw))
    layers = lambda rows: [(g["task"], g["layer"]) for g in rows]
    if layers(train) != layers(dev + extra) or {g["layer"] for g in dev} & {
        g["layer"] for g in extra
    }:
        raise ValueError("unmatched layer or task")
    sources = set()
    units = set()
    for g in train + dev + extra:
        req = allocation()[g["split"]][g["index"]][0]
        for case in expanded_cases(req, FOLDS):
            if case.source in sources:
                raise ValueError("overlapping sources")
            sources.add(case.source)
        for r in g["rows"]:
            key = g["layer"], r["unit"]
            if key in units:
                raise ValueError("overlapping neurons")
            units.add(key)
    lock(out / "reliability.json", reliability(raw))
    scope = dict(
        primary, primary_run=digest(primary), purpose="post hoc layer balance", dev=digest(extra)
    )
    lock(out / "evaluation.json", scope)
    return primary, scope, train, dev, extra


def checkpoint(root, primary, arm):
    if arm not in ARMS:
        raise ValueError("unknown endpoint")
    if arm == "untrained":
        return None
    parent = checkpoint(root, primary, "shared") if arm != "shared" else None
    rec = _receipt(root / arm / "frozen.json", primary, arm, parent)
    if len(rec["updates"]) != 8:
        raise ValueError("need frozen endpoint")
    return rec["state"]


def evaluate(root, arms, rows_per_call=32):
    from .tinker_backend import Backend, Config

    primary, scope, _, _, extra = load(root)
    cfg = Config()
    if asdict(cfg) != primary["config"]:
        raise ValueError("use matching free Mini configuration")
    out = root / "supplement"
    for arm in arms:
        state = checkpoint(root, primary, arm)
        b = Backend(cfg, out=out / arm)
        with b.service:
            _predict(b, out, scope, extra, arm, state, rows_per_call)


def score(root):
    primary, scope, train, dev, extra = load(root)
    out = root / "supplement"
    original = {}
    second = {}
    complete = {}
    for arm in ARMS:
        state = checkpoint(root, primary, arm)
        a = read(root / arm / "predictions.json")
        b = read(out / arm / "predictions.json")
        _check_prediction(a, primary, arm, state)
        _check_prediction(b, scope, arm, state)
        original[arm], second[arm] = a, b
        p = {k: v + b["predictions"][k] for k, v in a["predictions"].items()}
        complete[arm] = dict(
            ids=a["ids"] + b["ids"],
            panel_hash=digest(dev + extra),
            predictions=p,
            prediction_hash=digest(p),
            arm=arm,
            checkpoint=digest(state),
            seen=a["seen"],
            seed=primary["seed"],
        )
    # Check alignment of each source before pooling. These views share data.
    analyze(train, dev, original)
    result = dict(
        study="exploratory",
        post_hoc=True,
        additional=analyze(train, extra, second),
        combined=analyze(train, dev + extra, complete),
    )
    lock(out / "analysis.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["collect", "evaluate", "score"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--subject", type=Path)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--rows-per-call", type=int, default=32)
    a = p.parse_args()
    start = monotonic()
    if a.command == "collect":
        if not a.subject:
            p.error("use the same subject as the reference run")
        collect(a.root, a.subject)
    elif a.command == "evaluate":
        evaluate(a.root, a.arms, a.rows_per_call)
    else:
        r = score(a.root)
        print(json.dumps({k: v["centered_rmse"] for k, v in r["combined"]["by_condition"].items()}))
    with (a.root / "supplement" / "commands.jsonl").open("a") as f:
        f.write(json.dumps(dict(command=a.command, seconds=monotonic() - start)) + "\n")


if __name__ == "__main__":
    main()
