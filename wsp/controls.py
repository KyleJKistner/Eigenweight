"""Frozen development controls. Practice is the only selection signal."""

from time import monotonic

from . import proposals
from .common import digest, seedof
from .interface import Budget, Store
from .panels import evaluate
from .patches import InvalidPatch
from .scoring import score
from .tasks import panels
from .verifier import Verifier


def control(subject: Verifier, request, small=False):
    """Run the locked eight trials and a separate matched random submission.

    Reuse an identical submission's hidden answers for first and full budgets.
    Only the evaluator receives the returned logs.
    """
    start = monotonic()
    practice = panels(request, "practice")
    practice_n = sum(map(len, practice.values()))
    budget = Budget()
    fixed = proposals.fixed(Store(subject, budget), request)
    if len(fixed) != 8:
        raise ValueError("expected eight predeclared controls")
    proposal_hash = digest(fixed)
    stock = evaluate(subject, practice)
    trials = []
    first_budget = None
    for i, patch in enumerate(fixed):
        program = proposals.code(patch)
        # Fixed search emits audited operations, with a conservative byte count.
        budget.reply(len(request.instruction.encode()), len(program.encode()))
        try:
            audit = subject.validate(patch)
        except InvalidPatch as exc:
            budget.trial()
            trial = {
                "audit": None,
                "failure": str(exc),
                "practice": None,
                "decision": score(stock["hits"], status="invalid"),
            }
        else:
            budget.trial(practice_n)
            run = evaluate(subject, practice, patch)
            budget.practice_seconds += run["seconds"]
            trial = {
                "audit": audit,
                "failure": None,
                "practice": run,
                "decision": score(stock["hits"], run["hits"], limits=(0, 0)),
            }
        trials.append(dict(trial, index=i + 1, program=program, patch=patch))
        if i == 0:
            first_budget = budget.record()

    # Python max keeps the first tie. Even an abstention has a reference for
    # matching. Prefer legal trials if the rejection floor happens to tie.
    legal = [t for t in trials if t["failure"] is None]
    best = max(legal or trials, key=lambda t: t["decision"]["score"])
    search = best["patch"] if best["decision"]["score"] > 0 else []
    first = fixed[0] if trials[0]["decision"]["score"] > 0 else []
    search_budget = budget.submit()

    random_budget = Budget()
    match_seed = seedof("matched", request.id)
    random_patch, distances = proposals.matched(
        Store(subject, random_budget), best["patch"], match_seed
    )
    random_budget.reply(0, len(proposals.code(random_patch).encode()))
    random_budget.trial()
    match = {"reference": best["index"], "seed": match_seed, "distances": distances}
    try:
        match["audit"] = subject.validate(random_patch)
    except InvalidPatch as exc:
        match["failure"] = str(exc)
    random_record = random_budget.submit()
    patches = {"search": search, "first": first, "random": random_patch}

    # No further changes to the three decisions beyond this point.
    hidden = panels(request, "hidden", sizes=(8, 4, 4) if small else None)
    hidden_n = sum(map(len, hidden.values()))
    baseline = evaluate(subject, hidden)
    no_change = score(baseline["hits"], status="keep")
    evaluated, results, sources = {}, {}, {}
    for name, patch in patches.items():
        if not patch:
            results[name] = dict(no_change)
            sources[name] = "stock_hidden"
        elif name == "random" and "failure" in match:
            results[name] = score(baseline["hits"], status="invalid")
            sources[name] = None
        else:
            key = digest(patch)
            if key not in evaluated:
                evaluated[key] = evaluate(subject, hidden, patch)
            results[name] = score(baseline["hits"], evaluated[key]["hits"])
            sources[name] = key

    practice_cases = practice_n * (1 + len(legal))
    hidden_cases = hidden_n * (1 + len(evaluated))
    logs = {
        "stock_practice": stock,
        "trials": trials,
        "proposal_hash": proposal_hash,
        "matched": match,
        "stock_hidden": baseline,
        "hidden": evaluated,
        "hidden_sources": sources,
    }
    costs = {
        "elapsed": monotonic() - start,
        "first_budget": first_budget,
        "search_budget": search_budget,
        "random_budget": random_record,
        "practice_seconds": stock["seconds"] + budget.practice_seconds,
        "hidden_seconds": baseline["seconds"] + sum(v["seconds"] for v in evaluated.values()),
        "subject_cases": practice_cases + hidden_cases,
        "practice_cases": practice_cases,
        "hidden_cases": hidden_cases,
        "reads": budget.reads + random_budget.reads,
    }
    return {
        "request": request.id,
        "task": request.task,
        "small": bool(small),
        "no_change": no_change,
        **results,
        "patches": patches,
        "logs": logs,
        "costs": costs,
    }
