"""OpenWSP v8. Agent emits one text block per turn. Only the official kernel runs it.

Keep 'serve' and 'report' on opposite sides of the evaluator boundary. Never
mount the public release, answer keys, subject checkpoints or results in the
agent's environment. The upstream driver and private organisms are unreleased.
"""

import argparse
import json
import math
import re
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from pathlib import Path

import numpy as np

from .common import read

PUBLIC_COMMIT = "e2e6ba0828730b006d80764fe922c226f7729013"
SCORER_SHA = "28fff401089e630564f6a0e536646f7526af1fa95dfcbbf45c92d803d4e53e39"
GROUPS = ("read", "edit", "skill")
BLOCK = re.compile(r"\s*```(python|forward|answer)\s*\n(.*?)\n```\s*", re.S)
FORWARD = {"generate", "internals", "logprobs"}


@dataclass(frozen=True)
class Rights:
    turns: int
    code: int
    passes: int
    forward: tuple
    edited_passes: int | None
    access: str
    write: bool

    @classmethod
    def from_task(cls, task, level, *, control=False):
        if level not in task.get("levels", [task["access"]]):
            raise ValueError("invalid task access")
        if control:
            if task["write"]:
                raise ValueError("no blind control for write tasks")
            return cls(1, 0, 0, (), 0, "blind", False)
        track = task.get("track", {})
        if level == "weights":
            methods = set()
        elif level == "internals":
            methods = {"internals"}
        elif level == "full":
            methods = FORWARD | ({"evaluate"} if task["write"] else set())
            if track:
                methods = methods.union({"retention"}).intersection(track["forward"])
        else:
            raise ValueError("unknown access level")
        return cls(
            track.get("turns", 60),
            track.get("code", 40),
            task["budget"] if methods else 0,
            tuple(sorted(methods)),
            track.get("edited_passes"),
            level,
            task["write"],
        )


class Meter:
    """Preflight only. The official kernel and method audit have final authority."""

    def __init__(self, rights):
        self.rights = rights
        self.done = False
        self.turns = self.code = self.passes = self.edited = 0

    def accept(self, reply):
        cap = self.rights
        if self.done or self.turns >= cap.turns:
            raise ValueError("session closed")
        self.turns += 1
        match = BLOCK.fullmatch(reply)
        if not match or "```" in match[2] or not match[2].strip():
            raise ValueError("expected exactly one fenced action")
        kind, body = match.groups()
        if kind == "python":
            if self.code >= cap.code:
                raise ValueError("code budget exhausted")
            self.code += 1
        else:
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("expected an object")
            if kind == "answer":
                self.done = True
            else:
                if self.passes >= cap.passes or data.get("type") not in cap.forward:
                    raise ValueError("unauthorized forward call")
                if cap.access == "internals" and data.get("layers"):
                    raise ValueError("attention only")
                if type(data.get("use_edit", False)) is not bool:
                    raise ValueError("boolean use_edit required")
                if not cap.write and data.get("use_edit"):
                    raise ValueError("read-only task")
                if data.get("use_edit", cap.write):
                    if cap.edited_passes is not None and self.edited >= cap.edited_passes:
                        raise ValueError("edited pass budget exhausted")
                    self.edited += 1
                self.passes += 1
        return kind


def _observed_slices(text):
    """Decode *only* literal JSON rows printed in an authorized observation."""
    result = []
    for line in text.splitlines():
        if not line.startswith("SLICE "):
            continue
        item = json.loads(line[6:])
        values = item["values"]
        if (
            not isinstance(values, list)
            or not values
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
        ):
            raise ValueError("malformed slice")
        for key in ("offset", "layer", "link"):
            if type(item[key]) is not int or item[key] < 0:
                raise ValueError("invalid observed coordinate")
        result.append({k: item[k] for k in ("values", "role", "layer", "offset", "link")})
    return result


def agent(reader, first_message, rights, exchange, *, max_new_tokens=512):
    """Run one cell. exchange(str) returns the next authorized text observation.

    The caller hands the official driver the returned final 'answer' block.
    Prior exchanges are retained for as long as they fit the agent context.
    """
    meter = Meter(rights)
    header = (
        first_message
        + "\nReturn one fenced block per turn. Use answer with JSON"
        + (
            " only."
            if not rights.code
            else ", python with source, or forward with JSON. Do not take gradients or "
            "reimplement a subject forward pass. Follow the task's restrictions on fitting and search. "
            "Print SLICE followed by a space and JSON with values, role, layer, offset, link "
            "on its own line for numerical evidence."
        )
        + f"\nAccess {rights.access}. Limits {rights.turns} turns, {rights.code} Python, "
        f"{rights.passes} forward. Allowed forward types {', '.join(rights.forward)}."
    )
    history = []
    while not meter.done:
        if meter.turns >= rights.turns:
            raise ValueError("no final submission")
        while True:
            row = {
                "text": header + "".join(x[0] for x in history),
                "slices": list(chain.from_iterable(x[1] for x in history)),
            }
            try:
                reply = reader.generate(row, max_new_tokens=max_new_tokens)
                break
            except ValueError as exc:
                if not history or not any(k in str(exc) for k in ("positions", "no room")):
                    raise
                history.pop(0)
                if "[older turns omitted]" not in header:
                    header += "\n[older turns omitted]"
        if meter.accept(reply) == "answer":
            return reply
        observation = exchange(reply)
        if not isinstance(observation, str):
            raise ValueError("only text observations are permitted")
        history.append(("\n" + reply + "\n" + observation, _observed_slices(observation)))


class TinkerTextReader:
    """Use the hosted sampler only for explicit text-only evaluation."""

    def __init__(self, path):
        from .tinker_backend import Backend, Config

        self.backend = Backend(Config())
        self.sampler = self.backend.sampler(path)

    def generate(self, row, max_new_tokens=512):
        ids = self.backend.fmt.prompt(row["text"])
        available = self.backend.cfg.context - len(ids)
        if available < max_new_tokens:
            raise ValueError("no room for generation")
        return self.backend.sample(self.sampler, ids, max_new_tokens, 0, 0.0)["action"]


def serve(path, device, backend="local"):
    """One JSON string per line, transported by an evaluator-side adapter."""
    if backend == "tinker":
        reader = TinkerTextReader(path)
    elif backend == "local":
        from .training import load_reader

        reader = load_reader(path, device=device)
    else:
        raise ValueError("unknown backend")
    job = json.loads(input())
    if set(job) - {"message", "task", "level", "control"} or set(job["task"]) - {
        "access",
        "levels",
        "budget",
        "write",
        "track",
    }:
        raise ValueError("expected a redacted task with call rights only")
    rights = Rights.from_task(job["task"], job["level"], control=job.get("control", False))

    def exchange(text):
        print(json.dumps(text), flush=True)
        return json.loads(input())

    print(json.dumps(agent(reader, job["message"], rights, exchange)), flush=True)


def normalized(quality, baseline=0.0):
    if not 0 <= quality <= 1 or not 0 <= baseline < 1:
        raise ValueError("invalid quality or baseline")
    return 100 * max(0.0, (quality - baseline) / (1 - baseline))


def _public(release):
    paper = read(Path(release) / "results/paper_v8.json")
    cells = {c["item"] + "|" + c["level"]: c for c in paper["cells"]}
    if len(cells) != 168 or paper["version"] != "v8":
        raise ValueError("expected v8 with 168 scored cells")
    return paper, cells


def verify(release):
    """Reproduce the public aggregates from individual first-pass scores."""
    paper, cells = _public(release)
    tasks = {row["id"]: row for row in map(read, (Path(release) / "tasks/v8").glob("*.json"))}
    if len(tasks) != 152:
        raise ValueError("incomplete v8 release")
    for c in cells.values():
        Rights.from_task(tasks[c["item"]], c["level"])
    check = []
    for model in paper["models"]:
        scores = {k: x[0] for k, x in model["scores"].items()}
        if not set(scores) <= cells.keys():
            raise ValueError("unknown released cell")
        for group in (*GROUPS, "all"):
            sample = [v for k, v in scores.items() if group == "all" or cells[k]["group"] == group]
            if sample:
                expected = model["index"] if group == "all" else model["sub"][group]["index"]
                if not math.isclose(sum(sample) / len(sample), expected, abs_tol=1e-8):
                    raise ValueError(f"cannot reproduce {model['id']} {group}")
        check.append(model["id"])
    return {
        "scope": "public practice v8, released results only",
        "tasks": len(tasks),
        "cells": len(cells),
        "groups": {k: sum(c["group"] == k for c in cells.values()) for k in GROUPS},
        "reproduced_indices": check,
    }


def _read_quality(release, item, answer):
    """Run only the checksum-pinned upstream pure-Python read scorer, off-policy."""
    release = Path(release)
    source = (release / "scoring/harness/scoring.py").read_bytes()
    if sha256(source).hexdigest() != SCORER_SHA:
        raise ValueError(f"read scorer differs from public commit {PUBLIC_COMMIT}")
    scorer = {}
    exec(compile(source, "official-read-scorer", "exec"), scorer)
    return scorer["quality"](read(release / "keys/v8" / (item + ".json")), answer, release, "v8")


def report(release, rows, *, seed=0):
    """Rows contain official raw quality, refusal, or read answer. Never impute missing cells."""
    paper, cells = _public(release)
    scores, costs = {}, []
    refused = 0
    for row in rows:
        key = row["item"] + "|" + row["level"]
        if key not in cells or key in scores:
            raise ValueError("duplicate or unscored cell")
        c = cells[key]
        if row.get("refused", False):
            refused += 1
            q = 0.0
        elif "answer" in row:
            if c["group"] != "read" or "quality" in row:
                raise ValueError("answers are for read tasks only")
            q = _read_quality(release, c["item"], row["answer"])
        else:
            q = float(row["quality"])
        scores[key] = normalized(q, c.get("baseline", 0.0))
        if row.get("cost_usd") is not None:
            cost = float(row["cost_usd"])
            if not 0 <= cost < math.inf:
                raise ValueError("invalid cost")
            costs.append(cost)
    rng = np.random.default_rng(seed)

    def summary(sample):
        if not sample:
            return {"n": 0, "mean": None, "ci95": None}
        values = np.asarray(sample, dtype=float)
        draws = rng.choice(values, (2000, len(sample))).mean(1)
        return {
            "n": len(sample),
            "mean": float(values.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(sample) > 1 else None,
        }

    complete = len(scores) == len(cells)
    groups = {}
    for group in GROUPS:
        keys = [k for k, v in cells.items() if v["group"] == group]
        groups[group] = dict(summary([scores[k] for k in keys if k in scores]), total=len(keys))
    comparisons = {}
    for m in paper["models"]:
        matched = sorted(set(m["scores"]) & set(scores))
        if matched:
            comparisons[m["id"]] = {
                "reference": summary([m["scores"][k][0] for k in matched]),
                "paired_difference": summary([scores[k] - m["scores"][k][0] for k in matched]),
            }
    overall = summary(list(scores.values()))
    return {
        "scope": "public v8 practice only",
        "complete": complete,
        "total": len(cells),
        "refused": refused,
        "coverage": len(scores),
        "costed_cells": len(costs),
        "cost_usd": sum(costs) if costs and len(costs) == len(scores) else None,
        "full_index": overall if complete else None,
        "subset": overall if not complete else None,
        "categories": groups,
        "matched_released_scores": comparisons,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("verify")
    check.add_argument("release")
    summary = sub.add_parser("report")
    summary.add_argument("release")
    summary.add_argument("jsonl")
    session = sub.add_parser("serve")
    session.add_argument("checkpoint")
    session.add_argument("--device", default="cpu")
    session.add_argument("--backend", choices=("local", "tinker"), default="local")
    a = p.parse_args()
    if a.cmd == "serve":
        serve(a.checkpoint, a.device, a.backend)
        return
    result = (
        verify(a.release)
        if a.cmd == "verify"
        else report(a.release, [json.loads(x) for x in Path(a.jsonl).read_text().splitlines() if x])
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
