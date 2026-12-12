"""Paired Tinker post-training on a shared stream of live, verified attempts."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from .common import digest, lock, read, seedof, write
from .tasks import TASKS, check_sources, requests

RL = "policy_gradient"
IMITATION = "success_imitation"


def _score(episode):
    score = float(episode["decision"]["score"])
    if not math.isfinite(score) or not -100 <= score <= 100:
        raise ValueError("invalid episode score")
    if score > 0 and not episode["decision"].get("accepted", True):
        raise ValueError("positive score on a rejected action")
    return score


def _draws(seed, count):
    # Alternate tasks so an interrupted run still has balanced coverage.
    start = 0
    while start < count:
        block = min(count - start, 256 * len(TASKS))
        n = math.ceil(block / len(TASKS))
        pool = requests("train", seedof("online", seed, start) % (2**31), n)
        yield from [r for j in range(n) for r in pool[j::n]][:block]
        start += block


def _run(backend, sampler, env, request, *, seed, training, small, seconds):
    from .tinker_backend import play

    if request.split != ("train" if training else "online"):
        raise ValueError("unexpected online panel split")
    episode = play(
        backend,
        sampler,
        env,
        request,
        seed=seed,
        training=training,
        temperature=1.0 if training else 0.0,
        small=small,
        reload=not training and not small,
        seconds=seconds,
    )
    if (
        episode.get("request", request.id) != request.id
        or episode.get("split", request.split) != request.split
    ):
        raise ValueError("mismatched reward or test request")
    _score(episode)
    return episode


def _collect(backend, client, env, request, size, seed, small, seconds):
    sampler = backend.snapshot(client)
    episodes = []
    for i in range(size):
        sample_seed = seedof("rollout", seed, request.id, i) % (2**31)
        episode = _run(
            backend,
            sampler,
            env,
            request,
            seed=sample_seed,
            training=True,
            small=small,
            seconds=seconds,
        )
        episodes.append({"seed": sample_seed, **episode})
    return {
        "request": request.id,
        "split": request.split,
        "task": request.task,
        "episodes": episodes,
    }


def _gate(groups):
    successes = failures = varied = cases = executions = 0
    details = []
    for group in groups:
        values = []
        for ep in group["episodes"]:
            cases += ep["cases"]
            executions += ep["executions"]
            if sum(bool(t["tokens"]) for t in ep["turns"]) >= 2:
                values.append(_score(ep))
        successes += sum(v > 0 for v in values)
        failures += sum(v <= 0 for v in values)
        varied += int(len(set(values)) > 1)
        details.append({"request": group["request"], "multi_step_scores": values})
    return {
        "passed": bool(successes and failures and varied),
        "successes": successes,
        "failures": failures,
        "variable_groups": varied,
        "cases": cases,
        "executions": executions,
        "details": details,
    }


def _batch(group, arm):
    """Shift exactly once. Only newly sampled tokens receive learning signal."""
    from tinker import types

    episodes = group["episodes"]
    if group["split"] != "train" or len(episodes) < 2 or arm not in (RL, IMITATION):
        raise ValueError("need a verified training group on one request")
    scores = [_score(e) for e in episodes]
    center = mean(scores)
    data, lengths, response_lengths = [], [], []
    weights = []
    for episode, score in zip(episodes, scores):
        if (
            episode.get("request", group["request"]) != group["request"]
            or episode.get("split", group["split"]) != "train"
        ):
            raise ValueError("cannot mix requests or panels in a training group")
        weight = ((score - center) / 100.0 if arm == RL else float(score > 0)) / len(scores)
        weights.append(weight)
        for turn in episode["turns"]:
            prompt, completion = turn["prompt"], turn["tokens"]
            if not completion:
                continue
            lp = turn.get("logprobs")
            if (
                not prompt
                or len(prompt) + len(completion) > 4096
                or lp is None
                or len(lp) != len(completion)
                or any(not math.isfinite(v) or v > 1e-5 for v in lp)
            ):
                raise ValueError("missing or malformed sampled token probabilities or context")
            full = list(prompt) + list(completion)
            masked = [0.0] * (len(prompt) - 1)
            coefficient = masked + [weight] * len(completion)
            inputs = {"target_tokens": full[1:]}
            if arm == RL:
                inputs.update(logprobs=masked + list(lp), advantages=coefficient)
            else:
                inputs.update(weights=coefficient)
            data.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=inputs
                )
            )
            lengths.append(len(full) - 1)
            response_lengths.append(len(completion))
    if not data:
        raise ValueError("empty training group")
    details = {
        "request": group["request"],
        "rollout_hash": digest(group),
        "cases": sum(e["cases"] for e in episodes),
        "executions": sum(e["executions"] for e in episodes),
        "scores": scores,
        "weights": weights,
        "positions": sum(lengths),
        "sampled_tokens": sum(response_lengths),
        "turns": len(lengths),
        "attention_pairs": sum(n * (n + 1) // 2 for n in lengths),
    }
    return data, details


def _update(client, backend, arm, group):
    data, info = _batch(group, arm)
    objective = "importance_sampling" if arm == RL else "cross_entropy"
    start = time.monotonic()
    result = client.forward_backward(data, objective).result()
    loss = float(result.metrics["loss:sum"])
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite online loss")
    client.optim_step(backend.optimizer).result()
    elapsed = time.monotonic() - start
    backend.charge(f"online_{arm}", train=info["positions"], seconds=elapsed)
    return {**info, "loss": loss, "elapsed": elapsed}


def _evaluate(checkpoint, backend, env, tests, *, seed, small, seconds):
    if hasattr(backend, "sampler"):
        sampler = backend.sampler(checkpoint["sampler"])
    else:
        sampler = backend.snapshot(backend.new(seed, checkpoint=checkpoint["state"]))
    evaluation = []
    for request in tests:
        episode = _run(
            backend,
            sampler,
            env,
            request,
            seed=seedof("fresh", seed, request.id) % (2**31),
            training=False,
            small=small,
            seconds=seconds,
        )
        evaluation.append(
            {
                "request": request.id,
                "task": request.task,
                "decision": episode["decision"],
                "cases": episode["cases"],
                "executions": episode["executions"],
                "patch": episode.get("patch"),
                "meter": episode.get("meter"),
            }
        )
    return {
        "split": "online",
        "rows": evaluation,
        "mean_score": mean(_score(x) for x in evaluation),
    }


def _branch(
    arm, checkpoint, backend, env, root, run_id, training, *, seed, group_size, small, seconds
):
    path = root / arm
    if (path / "result.json").exists():
        return read(path / "result.json")
    saved = path / "progress.json"
    progress = read(saved) if saved.exists() else None
    steps = progress["steps"] if progress else []
    state = progress["checkpoint"]["state"] if progress else checkpoint
    client = backend.new(seed, checkpoint=state, resume=bool(progress))
    for step, request in enumerate(training, 1):
        if step <= len(steps):
            continue
        source = root / "rollouts" / f"{step:06d}.json"
        if arm == RL and not source.exists():
            group = _collect(backend, client, env, request, group_size, seed, small, seconds)
            write(source, group, immutable=True)
        else:
            group = read(source)
        if group["request"] != request.id or len(group["episodes"]) != group_size:
            raise ValueError("inconsistent online rollout shard")
        info = _update(client, backend, arm, group)
        steps.append(info)
        if step % 50 == 0 or step == len(training):
            paths = backend.save(client, f"online-{run_id[:10]}-{arm}-{step}")
            progress = {"steps": steps, "checkpoint": paths}
            write(saved, progress)
    result = {
        "checkpoint": progress["checkpoint"],
        "updates": len(steps),
        "nonzero_groups": sum(any(s["weights"]) for s in steps),
        "trajectory_sha256": digest([s["rollout_hash"] for s in steps]),
        **{
            k: sum(s[k] for s in steps)
            for k in (
                "cases",
                "executions",
                "positions",
                "sampled_tokens",
                "turns",
                "attention_pairs",
                "elapsed",
            )
        },
    }
    write(path / "result.json", result, immutable=True)
    return result


def _comparison(arms, seed, small):
    a, b = arms[RL], arms[IMITATION]
    equal = all(
        a[k] == b[k]
        for k in (
            "trajectory_sha256",
            "updates",
            "cases",
            "executions",
            "positions",
            "sampled_tokens",
            "turns",
            "attention_pairs",
        )
    )
    if not equal or not min(a["nonzero_groups"], b["nonzero_groups"]):
        return {
            "matched": equal,
            "status": "inconclusive",
            "reason": "unmatched exposure or a branch received no learning signal",
        }
    by_task = {task: [] for task in TASKS}
    for x, y in zip(a["evaluation"]["rows"], b["evaluation"]["rows"], strict=True):
        if x["request"] != y["request"] or x["task"] != y["task"]:
            raise ValueError("unpaired post-training test")
        by_task[x["task"]].append(_score(x) - _score(y))
    gaps = np.array(list(by_task.values()))
    result = {
        "matched": True,
        "status": "smoke" if small else "case_study",
        "rl_minus_imitation_pp": float(gaps.mean()),
        "by_task": {k: mean(v) for k, v in by_task.items()},
    }
    if not small:
        rng = np.random.default_rng(seed)
        boot = np.array([rng.choice(x, size=(4096, len(x))).mean(1) for x in gaps]).mean(0)
        result["conditional_request_ci95"] = np.quantile(boot, [0.025, 0.975]).tolist()
    return result


def online_compare(
    checkpoint: str, env, backend, out, *, updates, seed, group_size=4, small=False, seconds=None
):
    """Branch from one development-selected state and use fresh online test requests.

    The RL policy supplies live trajectories for *both* losses. Imitation
    replays them once, with zero signal on unsuccessful attempts. The physical
    training subject cost is shared, counted only once in the total below.
    """
    if not checkpoint or updates < 1 or group_size < 2:
        raise ValueError("need a checkpoint, at least one update and two attempts")
    pilot_n = 1 if small else len(TASKS)
    draws = list(_draws(seedof(seed, bool(small)), updates + pilot_n))
    tests = requests(
        "online", seedof("online-tests", seed, bool(small)) % (2**31), 1 if small else 8
    )
    root = Path(out)
    from .environment import Environment
    from .rendering import ChatSubject, fingerprint

    if isinstance(env, Environment):
        subject = dict(env.subject.spec)
        subject["subject"] = fingerprint(subject.pop("model_path"))
        subject["rendering"] = "chat" if isinstance(env.subject, ChatSubject) else "plain"
    elif hasattr(env, "call"):
        subject = env.call("info")
    elif small:
        subject = {"subject": "test-double"}
    else:
        raise ValueError("online runs require a verifiable subject identity")
    design = {
        "schema": 2,
        "subject": subject,
        "checkpoint": checkpoint,
        "group_size": group_size,
        "seed": seed,
        "small": small,
        "seconds": seconds,
        "updates": updates,
        "collector": RL,
        "pilot": [r.id for r in draws[:pilot_n]],
        "training": [r.id for r in draws[pilot_n:]],
        "fresh_test": [r.id for r in tests],
    }
    if is_dataclass(getattr(backend, "cfg", None)):
        design["backend"] = asdict(backend.cfg)
    lock(root / "design.json", design)
    if (root / "online.json").exists():
        return read(root / "online.json")
    sizes = {"reward": (8, 4, 4), "hidden": (8, 4, 4)} if small else None
    check_sources(draws, kinds=("practice", "reward"), sizes=sizes)
    check_sources(tests, kinds=("practice", "hidden"), sizes=sizes)
    pilot_path = root / "pilot.json"
    if not pilot_path.exists():
        client = backend.new(seed, checkpoint=checkpoint, resume=False)
        pilot = [
            _collect(backend, client, env, req, group_size, seed, small, seconds)
            for req in draws[:pilot_n]
        ]
        write(pilot_path, pilot, immutable=True)
        del client
    gate = _gate(read(pilot_path))
    report = {
        "design_sha256": digest(design),
        "gate": gate,
        "branches": {},
        "eligible": gate["passed"],
        "matched": None,
        "status": "inconclusive",
    }
    if gate["passed"]:
        for arm in (RL, IMITATION):
            report["branches"][arm] = _branch(
                arm,
                checkpoint,
                backend,
                env,
                root,
                digest(design),
                draws[pilot_n:],
                seed=seed,
                group_size=group_size,
                small=small,
                seconds=seconds,
            )
        # Only open the fresh panel once both training branches are frozen.
        branches = report["branches"]
        if (
            all(b["nonzero_groups"] for b in branches.values())
            and branches[RL]["trajectory_sha256"] == branches[IMITATION]["trajectory_sha256"]
        ):
            for arm, branch in branches.items():
                file = root / arm / "evaluation.json"
                if not file.exists():
                    evaluation = _evaluate(
                        branch["checkpoint"],
                        backend,
                        env,
                        tests,
                        seed=seed,
                        small=small,
                        seconds=seconds,
                    )
                    write(file, evaluation, immutable=True)
                branch["evaluation"] = read(file)
        report.update(_comparison(report["branches"], seed, small))
        report["training_subject_executions"] = report["branches"][RL]["executions"]
        report["training_subject_cases"] = report["branches"][RL]["cases"]
    else:
        report["reason"] = "pilot needs multi-step gains, non-gains and within-request variation"
    write(root / "online.json", report, immutable=True)
    return report
