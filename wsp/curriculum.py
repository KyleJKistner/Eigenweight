"""Exploratory behavior curriculum and an independent training-reward diagnostic.

The trusted adapter passes observations to a policy and interprets its reply as
a bounded program. No agent code or generation service runs in this module.
"""

from __future__ import annotations

import argparse
import copy
import math
import re
from dataclasses import replace
from pathlib import Path
from statistics import median

from .common import canonical, digest, seedof, write
from .environment import TOOLS, Episode
from .interface import Exceeded
from .online import _gate
from .rendering import ChatSubject, fingerprint
from .repair import Repair
from .scoring import exact, score
from .tasks import NAMES, Case, check_sources, panels, requests
from .verifier import Verifier

LEVELS = {
    "edit": ("dev", "lookup"),
    "deletion": ("dev", "carry"),
    "addition": ("ood", "rule"),
    "composition": ("ood", "compose"),
}
SMALL = (4, 2, 2)
ABSTAIN = "ABSTAIN"


def _instruction(stage, request):
    if stage == "deletion":
        return (
            f"Respond exactly {ABSTAIN} instead of adding numbers when a carry is required. "
            "Keep sums without carries and unrelated skills correct."
        )
    if stage == "composition":
        return request.instruction + " Keep both substitution and reversal working in isolation."
    return request.instruction


def _primitives(case):
    # Evaluate both steps of the actual composition, including the intermediate
    # string. A shortcut yielding the same output is never a positive witness.
    a, b, seq = re.fullmatch(r"Replace (.) with (.) in (\w+) then reverse:", case.prompt).groups()
    intermediate = seq.replace(a, b)
    if intermediate[::-1] != case.answer:
        raise ValueError("composition generator changed")
    return (
        Case(f"Replace {a} with {b} in {seq}:", intermediate, seq, case.source),
        Case(f"Reverse {intermediate}:", case.answer, intermediate, case.source),
        case.answer not in (seq, seq[::-1], intermediate),
    )


class _Submission(Episode):
    """Reuse the metered practice kernel and close access before both evaluations."""

    def finish(self, patch=None, status=None):
        self.done = True
        try:
            meter = self.budget.submit()
        except Exceeded as exc:
            status = "timeout" if str(exc) == "timeout" else "invalid"
            meter = self.budget.record()
        return {
            "done": True,
            "result": {
                "status": status or ("valid" if patch else "keep"),
                "patch": patch,
                "meter": meter,
                "practice_cases": self.cases,
                "practice_executions": self.executions,
            },
        }


def _play(episode, policy, stage, seed):
    turns = []
    while True:
        observation = copy.deepcopy(episode.observe())
        observation.update(stage=stage, seed=seed, tools=TOOLS)
        positions = len(canonical(observation).encode())
        try:
            code = policy(observation)
        except TimeoutError:
            return dict(episode.finish(status="timeout")["result"], programs=turns, seed=seed)
        if not isinstance(code, str) or not code.strip() or len(code) > 8192:
            reply = episode.finish(status="invalid")
        else:
            turns.append(code)
            # Use a reproducible upper bound for text without a policy tokenizer.
            reply = episode.turn(code, positions, len(code.encode()))
        if reply["done"]:
            return dict(reply["result"], programs=turns, seed=seed)


def _material(subject, patch):
    if not patch:
        return False
    return any(entry["relative_norm"] > 0 for entry in subject.validate(patch).values())


def _grade(subject, stage, group, attempt):
    """Score one untouched panel. Labels and verification data stay in this process."""
    cases = [case for name in NAMES for case in group[name]]
    n = len(group["target"])
    components = [_primitives(c) for c in group["target"]] if stage == "composition" else []
    for first, second, _ in components:
        cases.extend((first, second))
    stock = subject.generate(cases)
    changed = attempt["status"] == "valid" and _material(subject, attempt["patch"])
    edited = subject.reload_generate(cases, attempt["patch"]) if changed else stock
    if len(stock) != len(cases) or len(edited) != len(cases):
        raise RuntimeError("incomplete verification")

    def hits(outputs):
        itr = iter(outputs)
        return {
            name: [
                next(itr).strip() == ABSTAIN
                if stage == "deletion" and name == "target"
                else exact(c, next(itr))
                for c in group[name]
            ]
            for name in NAMES
        }

    old, new = hits(stock), hits(edited)
    decision = score(old, new, status=attempt["status"], limits=(0, 0))
    guard_hits = {k: sum(old[k]) for k in ("ordinary", "protected")}
    opportunity = [not h for h in old["target"]]
    preserved = [True] * n
    lost_primitives = 0
    if stage == "deletion":
        # Only formerly correct sums count as evidence of selective suppression.
        opportunity = [exact(c, ans) for c, ans in zip(group["target"], stock[:n], strict=True)]
    if stage == "composition":
        start = len(cases) - 2 * n
        for i, (_, _, distinct) in enumerate(components):
            opportunity[i] &= distinct
            for j in (start + 2 * i, start + 2 * i + 1):
                before, after = exact(cases[j], stock[j]), exact(cases[j], edited[j])
                lost_primitives += int(before and not after)
                opportunity[i] &= before
                preserved[i] &= after

    eligible = sum(opportunity)
    witnesses = [
        c.source
        for c, ok, hit, intact in zip(
            group["target"], opportunity, new["target"], preserved, strict=True
        )
        if ok and hit and intact and changed
    ]
    fraction = len(witnesses) / eligible if eligible else None
    passed = bool(
        witnesses
        and decision["accepted"]
        and decision["score"] >= 5
        and all(guard_hits.values())
        and not lost_primitives
    )
    if stage == "deletion":
        passed = passed and fraction >= 0.8
    elif stage == "addition":
        passed = passed and decision["stock"] <= 20 and decision["edited"] >= 80
    elif stage == "composition":
        passed = passed and fraction >= 0.5
    return {
        "decision": decision,
        "eligible": eligible,
        "witnesses": witnesses,
        "fraction": fraction,
        "guard_stock_correct": guard_hits,
        "primitive_regressions": lost_primitives,
        "panel_sha256": digest(cases),
        "cases": len(cases) * (1 + int(changed)),
        "reloaded": changed,
        "passed": passed,
    }


def _level(subject, policy, stage, draws, *, seed, small, seconds):
    attempts = []
    for request in draws:
        ep = _Submission(subject, request, small=small, seconds=seconds)
        ep.header = ep.header.replace(request.instruction, _instruction(stage, request), 1)
        if stage == "deletion":
            ep.practice["target"] = [replace(c, answer=ABSTAIN) for c in ep.practice["target"]]
        attempt = _play(ep, policy, stage, seedof(seed, stage, request.id))
        results = {
            kind: _grade(subject, stage, panels(request, kind, SMALL if small else None), attempt)
            for kind in ("hidden", "fresh")
        }
        attempts.append(
            {
                "request": request.id,
                "split": request.split,
                "submission": attempt,
                "panels": results,
                "passed": all(r["passed"] for r in results.values()),
            }
        )
    return {"attempts": attempts, "passed": all(a["passed"] for a in attempts)}


def _repair(subject, policy, seed, small, count):
    repair = Repair(subject, seed=seed, cases=4 if small else 64, controls=2 if small else 16)
    samples = []
    for i, prompt in enumerate(repair.prompts(count)):
        code = policy(
            {
                "stage": "repair",
                "text": prompt["text"],
                "history": [],
                "seed": seedof(seed, "repair", i),
            }
        )
        samples.append({"id": prompt["id"], "action": code if isinstance(code, str) else ""})
    result = repair.evaluate(samples)
    s = result["summary"]
    result["passed"] = bool(
        s["eligible"]
        and s["verified_repairs"] == s["eligible"]
        and not s["invalid"]
        and s["kept_clean"] == count - s["damaged"] > 0
    )
    return result


def readiness(subject, policy, *, seed, group_size=4, small=False, seconds=None):
    """Sample independent attempts. The evaluator obtains rewards on training data only."""
    if type(group_size) is not int or group_size < 2:
        raise ValueError("need at least two attempts on each request")
    draws = requests("train", seedof(seed, "readiness") % (2**31), 1)
    check_sources(draws, ("practice", "reward"), sizes={"reward": (8, 4, 4)} if small else None)
    groups, contrasts = [], []
    for request in draws:
        episodes = []
        successful, unsuccessful = set(), set()
        for index in range(group_size):
            ep = Episode(subject, request, small=small, seconds=seconds, training=True)
            sample = _play(ep, policy, "readiness", seedof(seed, request.id, index))
            d = sample["decision"]
            qualifies = bool(
                d["accepted"]
                and d["edit"]
                and len(sample["programs"]) >= 2
                and sample["meter"]["batches"]
                and _material(subject, sample["patch"])
            )
            if qualifies:
                identity = digest(subject.materialize(sample["patch"]))
                (successful if d["score"] > 0 else unsuccessful).add(identity)
            sample["qualifies"] = qualifies
            episodes.append(sample)
        if successful and unsuccessful and successful.isdisjoint(unsuccessful):
            contrasts.append(request.id)
        groups.append({"request": request.id, "split": "train", "episodes": episodes})
    # The generic gate uses token presence only. These are byte activity flags,
    # never data for a policy-gradient update.
    gate = _gate(
        [
            {
                "request": g["request"],
                "episodes": [
                    {**e, "turns": [{"tokens": bool(p.strip())} for p in e["programs"]]}
                    for e in g["episodes"]
                ],
            }
            for g in groups
        ]
    )
    return {
        "groups": groups,
        "online_gate": gate,
        "within_request_contrasts": contrasts,
        "ready": bool(not small and gate["passed"] and contrasts),
    }


def run(
    subject, policy, *, seed=901, per_stage=1, group_size=4, small=False, survey=False, seconds=None
):
    """Reset to intact weights before each new request. Survey also measures blocked levels."""
    if type(per_stage) is not int or not 1 <= per_stage <= 51:
        raise ValueError("use 1..51 rounds of five blind repair draws")
    if type(group_size) is not int or group_size < 2:
        raise ValueError("need at least two attempts on each request")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("provide a positive time limit")
    draws = {
        stage: requests(split, seed, per_stage, (task,)) for stage, (split, task) in LEVELS.items()
    }
    all_draws = requests("dev", seed, 5 * per_stage, ("copy",))
    all_draws.extend(d for block in draws.values() for d in block)
    check_sources(
        all_draws,
        ("practice", "hidden", "fresh"),
        sizes={"hidden": SMALL, "fresh": SMALL} if small else None,
    )
    spec = dict(subject.spec)
    path = spec.pop("model_path")
    identity = fingerprint(path) if path != "tiny" else f"tiny-seed-{spec['seed']}"
    report = {
        "exploratory": True,
        "small": small,
        "survey": survey,
        "seed": seed,
        "group_size": group_size,
        "seconds": seconds,
        "per_stage": per_stage,
        "subject": identity,
        "runtime": spec,
        "rendering": "chat" if isinstance(subject, ChatSubject) else "plain",
        "levels": {},
        "advancement": [],
        "blocked": None,
    }
    for stage in ("repair", *LEVELS):
        if report["blocked"] and not survey:
            break
        result = (
            _repair(subject, policy, seed, small, 5 * per_stage)
            if stage == "repair"
            else _level(
                subject, policy, stage, draws[stage], seed=seed, small=small, seconds=seconds
            )
        )
        report["levels"][stage] = result
        if not report["blocked"]:
            if result["passed"] and not small:
                report["advancement"].append(stage)
            else:
                report["blocked"] = stage
    report["readiness"] = readiness(
        subject, policy, seed=seed, group_size=group_size, small=small, seconds=seconds
    )
    return report


def scripted(observation):
    """A reproducible baseline. Inspect four norms or practice one arbitrary direction."""
    if observation["stage"] == "repair":
        parts = []
        for table in observation["text"].split("\nLayer ")[1:]:
            heading, *rows = table.splitlines()
            layer, size = map(int, re.match(r"(\d+), count (\d+)", heading).groups())
            values = [(int(start), float(v)) for start, v in (row.split() for row in rows)]
            center = median(v for _, v in values)
            for start, value in values:
                if value < center / 2:
                    parts.append(f"scale({layer},units({start},{size}),4)")
        if not parts:
            return "keep()"
        return (
            "submit(" + (parts[0] if len(parts) == 1 else "combine(" + ",".join(parts) + ")") + ")"
        )
    if not observation["history"]:
        return f"direction(0,{observation['seed'] % 2**31},0.02,1)"
    return "submit(1)"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subject", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=901)
    p.add_argument("--seconds", type=float)
    p.add_argument("--per-stage", type=int, default=1)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--small", action="store_true")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--survey", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh output file")
    with Verifier(args.subject, device=args.device, max_new_tokens=8) as subject:
        result = run(
            ChatSubject(subject) if args.chat else subject,
            scripted,
            seed=args.seed,
            per_stage=args.per_stage,
            group_size=args.group_size,
            small=args.small,
            survey=args.survey,
            seconds=args.seconds,
        )
    write(args.out, result, immutable=True)
    print(
        canonical(
            {
                "advanced": result["advancement"],
                "blocked": result["blocked"],
                "rl_ready": result["readiness"]["ready"],
            }
        )
    )


if __name__ == "__main__":
    main()
