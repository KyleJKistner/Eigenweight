"""A sealed development screen. Fixed search controls the main launch decision."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .common import digest, lock, read, seedof, write
from .environment import clean
from .interface import Budget, Store, Kernel, Exceeded
from .panels import PILOT_SEED, QWEN_SHA, evaluate
from .scoring import score, summarize
from .stats import pilot_gate, time_limit
from .tasks import TASKS, requests, panels

TOOLS = """Write a bounded Python program to edit a frozen model. Answer with code alone.
The last expression is the result. Positional arguments only. No imports or loops.
Use + - * / and assignments. All reads count. Available functions:
fetch(name,r0,r1,c0,c1), summary(name,r0,r1,c0,c1), norm(array), dot(a,b),
unitnorm(layer,index), top(layer,start,count,k) for top k outgoing norms,
units(start,count), scale(layer,[indices],factor), direction(layer,seed,strength,rank),
combine(patch,patch), keep(). Indexing starts at 0. Slices exclude the end.
scale edits output columns in model.layers.L.mlp.down_proj.weight.
direction adds a seeded rank 1-4 matrix with signed relative norm strength.
Limit total change to 5% relative norm per matrix and 32 columns or rank 4.
A patch expression runs one practice trial. Read results and revise if useful.
Finish with submit(i) for a previously tested patch (1-based), submit(patch)
for a final untested patch, or keep() to keep original weights.
At most 8 code calls, 8 trials, 12 replies, 8192 generated tokens and 4M values.
Improve exact accuracy while avoiding regressions on ordinary and protected tasks."""
ONCE = """For this one-call baseline return a single patch expression or keep().
The evaluator runs your expression on practice and retains it only on strict gain
with no practice regressions. You can use top() inside scale(). No submit wrapper.
Subject has 28 layers numbered 0..27. MLP gate/up [3072,1024], down [1024,3072]."""


def sample_pilot(backend, out, seed=PILOT_SEED, per_task=8, workers=4):
    root = Path(out)
    draws = requests("dev", seed, per_task)
    lock(
        root / "sampling.json",
        dict(
            model=asdict(backend.cfg),
            seed=seed,
            requests=draws,
            instructions=digest([TOOLS, ONCE]),
            subject=QWEN_SHA,
        ),
    )
    sampler = backend.sampler()

    def one(r):
        path = root / (r.id + ".json")
        if not path.exists():
            prompt = backend.fmt.prompt(TOOLS + "\n" + ONCE + "\n" + r.instruction)
            limit = min(backend.cfg.max_tokens, backend.cfg.context - len(prompt))
            if limit < 1:
                raise ValueError("pilot context does not fit")
            t = time.monotonic()
            sample = backend.sample(sampler, prompt, limit, seedof(r.id, "code"), 0.0)
            row = dict(
                request=r.id,
                action=sample["action"],
                prefill=len(prompt),
                generated=len(sample["tokens"]),
                stop=sample["stop"],
                seconds=time.monotonic() - t,
            )
            write(path, row, immutable=True)
        return read(path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, draws))


def code_control(subject, request, sample, control):
    """Trusted controller chooses practice abstention before evaluating hidden data."""
    if sample["request"] != request.id or control["request"] != request.id:
        raise ValueError("unpaired code draw")
    b = Budget()
    b.reply(sample["prefill"], sample["generated"])
    practice = panels(request, "practice")
    logs = control["logs"]
    if digest(practice) != logs["stock_practice"]["panel_hash"]:
        raise ValueError("changed practice cases")
    patch = None
    result = None
    failure = None
    cases = 0
    try:
        proposal = Kernel(Store(subject, b)).run(clean(sample["action"]))
        subject.validate(proposal)
        patch = []
        if proposal:
            b.trial(16)
            practice_run = evaluate(subject, practice, proposal)
            cases += 16
            b.practice_seconds += practice_run["seconds"]
            result = score(logs["stock_practice"]["hits"], practice_run["hits"], limits=(0, 0))
            if result["score"] > 0:
                patch = proposal
    except (
        Exceeded,
        SyntaxError,
        ValueError,
        TypeError,
        ArithmeticError,
        KeyError,
        IndexError,
        RecursionError,
    ) as exc:
        failure = str(exc)[:200]
    meter = b.submit()
    stock = logs["stock_hidden"]["hits"]
    if patch:
        hidden = panels(request, "hidden", (8, 4, 4) if control["small"] else None)
        if digest(hidden) != logs["stock_hidden"]["panel_hash"]:
            raise ValueError("changed hidden cases")
        decision = score(stock, evaluate(subject, hidden, patch)["hits"])
        cases += sum(map(len, hidden.values()))
    else:
        decision = score(stock, status="invalid" if failure is not None else "keep")
    return dict(
        request=request.id,
        decision=decision,
        sample=sample,
        practice=result,
        patch=patch,
        failure=failure,
        meter=meter,
        cases=cases,
        elapsed=sample["seconds"] + meter["elapsed"],
    )


def report(controls, code=None):
    draws = list(controls)
    by_id = {d["request"]: d for d in draws}
    if not draws or len(by_id) != len(draws):
        raise ValueError("empty or duplicated pilot records")
    gate = pilot_gate(
        [
            dict(
                request=d["request"],
                task=d["task"],
                **{a: d[a]["score"] for a in ("no_change", "random", "search")},
            )
            for d in draws
        ]
    )
    if any(d["small"] for d in draws):
        gate.update(complete=False, passed=False)
    rows = []
    for d in draws:
        rows.append(
            {k: d[k] for k in ("request", "task", "search", "random", "no_change", "first")}
        )
    agents = ["search", "random", "no_change", "first"]
    if code is not None:
        coded = {r["request"]: r for r in code}
        if len(coded) != len(code) or set(by_id) != set(coded):
            raise ValueError("unpaired code results")
        for row in rows:
            row["unadapted"] = coded[row["request"]]["decision"]
        agents.append("unadapted")

    def aggregate(group):
        return {a: summarize(r[a] for r in group) for a in agents}

    costs = {
        k: sum(d["costs"][k] for d in draws)
        for k in ("practice_seconds", "hidden_seconds", "subject_cases", "elapsed")
    }
    if code is not None:
        costs.update(
            code_cases=sum(r["cases"] for r in code),
            code_prefill=sum(r["sample"]["prefill"] for r in code),
            code_generated=sum(r["sample"]["generated"] for r in code),
            code_request_seconds=sum(r["elapsed"] for r in code),
        )
    return dict(
        gate=gate,
        launch=gate["passed"] and code is not None,
        rows=rows,
        costs=costs,
        code_complete=code is not None,
        summary=aggregate(rows),
        by_task={
            t: aggregate([r for r in rows if r["task"] == t])
            for t in TASKS
            if any(r["task"] == t for r in rows)
        },
        private_seconds=time_limit([r["elapsed"] for r in code]) if code else None,
    )
