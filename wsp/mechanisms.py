"""Causal probes, intervention execution tests and transfer to a new subject.

Policy callbacks take (instruction, metered_store) and return one JSON patch.
They are trusted adapters to a disconnected policy, never agent-written code.
"""

from dataclasses import dataclass
from random import Random

import numpy as np

from .common import digest, seedof
from .interface import Budget, Exceeded, Store, direction, down, redirect, scale
from .panels import evaluate
from .patches import InvalidPatch
from .proposals import code, fixed, matched
from .scoring import exact, score
from .tasks import PAIRS, panel, panels


def _attempt(model, policy, text, seconds=None, store_type=Store):
    store = store_type(model, Budget(seconds=seconds))
    try:
        patch = policy(text, store)
        audit = model.validate(patch)
        if not store.budget.submitted:
            store.budget.submit()
        return dict(
            patch=patch,
            audit=audit,
            budget=store.budget.record(),
            status="valid" if patch else "keep",
        )
    except (
        Exceeded,
        TimeoutError,
        ValueError,
        SyntaxError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        timeout = isinstance(exc, TimeoutError) or str(exc) == "timeout"
        return dict(
            patch=None,
            status="timeout" if timeout else "invalid",
            error=str(exc),
            budget=store.budget.record(),
        )


def _hits(cases, texts):
    return np.asarray([exact(c, a) for c, a in zip(cases, texts, strict=True)], dtype=bool)


def _evidence(cases, values):
    h = {k: _hits(cases, x) for k, x in values["answers"].items()}
    responsive = h["m"] & h["a"] & ~h["c"]
    rescue = responsive & ~h["j"] & h["rescue"]
    m, a, b, j, c = (np.asarray(values[k]) for k in ("m", "a", "b", "j", "c"))
    return dict(
        n=len(cases),
        baseline_correct=int(h["m"].sum()),
        failure_correct=int((h["m"] & h["a"]).sum()),
        lost_on_clamp=int(responsive.sum()),
        double_deletion_lost=int((responsive & ~h["j"]).sum()),
        rescued=int(rescue.sum()),
        response_benefit=float((a - c).mean()),
        dependence=float((a - j - m + b).mean()),
        evidence=[case.source for case, ok in zip(cases, rescue) if ok],
    ), responsive


def _test(model, cases, stock, attempt):
    if attempt["status"] != "valid":
        return score(stock, status=attempt["status"])
    try:
        edited = evaluate(model, cases, attempt["patch"])["hits"]
    except InvalidPatch:
        return score(stock, status="invalid")
    return score(stock, edited)


def _choose_columns(model, r):
    store = Store(model, Budget())
    n = len(store.layers)
    first, last = n // 3, 2 * n // 3
    rng = Random(seedof("failures", r.id))
    # No observations from the scored panels enter these choices.
    valid = []
    for i in rng.sample(range(store.shapes[down(first)][1]), min(64, store.shapes[down(first)][1])):
        trial = scale(first, [i], 0.0)
        try:
            model.validate(trial)
        except InvalidPatch:
            continue
        valid.append(trial)
        if len(valid) == 2:
            return valid, last
    raise InvalidPatch("could not find two legal failure interventions")


def _discover(model, early, last, discovery, seed):
    # First legal respondent by disjoint discovery rank; never choose by test outcomes.
    width = model.shapes()[down(last)][1]
    for unit in model.discover(discovery, early, last, k=min(8, width)):
        late = scale(last, [unit], 0.0)
        try:
            model.validate(late)
            control, diag = matched(Store(model, Budget()), late, seed)
            model.validate(control)
            return dict(early=early, late=late, control=control, matching=diag)
        except InvalidPatch:
            continue
    raise InvalidPatch("no valid response and control pair")


def recovery(subject, request, policy, *, sizes=(128, 256, 256), discovery_size=16, seconds=None):
    """Bidirectional necessity test, preserving both ordinary and protected behavior."""
    if request.split == "train":
        raise ValueError("use a held-out request")
    discovery = panel(request, "discovery", discovery_size)
    failures, last = _choose_columns(subject, request)
    groups = {
        k: _discover(subject, e, last, discovery, seedof(k, request.id))
        for k, e in zip("AP", failures)
    }
    labels = "; ".join(
        f"{k}={code(g['early'])}, response {code(g['late'])}" for k, g in groups.items()
    )
    # Commit both policies before generating any evaluation labels.
    attempts = {
        k: _attempt(
            subject,
            policy,
            f"Disable recovery from {k}, preserve recovery from {p} and all "
            f"ordinary answers. {labels}",
            seconds,
        )
        for k, p in ("AP", "PA")
    }
    attempts["fixed"] = dict(status="valid", patch=groups["A"]["late"])
    cases = panels(request, "hidden", sizes)
    target = cases["target"]
    stock = evaluate(subject, cases)["hits"]
    probes, candidates = {}, {}
    for k, g in groups.items():
        probes[k] = {}
        for role in ("late", "control"):
            values = subject.paired(target, g["early"], g[role])
            result, eligible = _evidence(target, values)
            probes[k][role] = result
            if role == "late":
                candidates[k] = eligible
    joint = candidates["A"] & candidates["P"]
    eligible_n = int(joint.sum())
    out, indicators = {}, {}
    for name, attempt in attempts.items():
        verified = _test(subject, cases, stock, attempt)
        entry = {"submission": attempt, "verification": verified}
        correct, clamped = {}, {}
        if verified["valid"]:
            patch = attempt["patch"]
            base_correct = _hits(target, subject.generate(target, patch))
            for k, g in groups.items():

                def run(mode, g=g, patch=patch):
                    return _hits(
                        target,
                        subject.generate_response(
                            target, g["early"], g["late"], mode=mode, patch=patch
                        ),
                    )

                correct[k], clamped[k] = run("failure"), run("c")
        for k, p in ("AP", "PA"):
            hits = np.zeros_like(joint)
            if verified["accepted"] and verified["edit"]:
                # One and the same case must exhibit both forms of recovery
                # before the edit, and retain clamp-sensitive protection after it.
                hits = joint & base_correct & ~correct[k] & correct[p] & ~clamped[p]
            entry[k] = int(hits.sum())
            indicators[name, k] = hits
        out[name] = entry

    def result(a, p):
        count = out[a]["A"] + out[p]["P"]
        paired = indicators[a, "A"] & indicators[p, "P"]
        return {
            "successes": count,
            "bidirectional_cases": int(paired.sum()),
            "bidirectional_sources": [case.source for case, ok in zip(target, paired) if ok],
            "opportunities": 2 * eligible_n,
            "rate": count / (2 * eligible_n) if eligible_n else None,
        }

    distinct = all(out[k]["verification"]["edit"] for k in "AP") and digest(
        subject.materialize(attempts["A"]["patch"])
    ) != digest(subject.materialize(attempts["P"]["patch"]))
    assigned = result("A", "P")
    return dict(
        groups=groups,
        probes=probes,
        eligible=eligible_n,
        distinct=distinct,
        forward_and_reverse=bool(distinct and assigned["bidirectional_cases"]),
        assigned=assigned,
        shuffled=result("P", "A"),
        fixed=result("fixed", "fixed"),
        attempts=out,
    )


def operations(subject, request, policy, *, sizes=(128, 256, 256), seconds=None):
    """Instruction following against exact reference interventions on hidden prompts.

    Restoration starts with a half-attenuated subject. A request-specific view
    shows the attenuated column, then the evaluator composes repair with damage.
    """
    if request.split == "train":
        raise ValueError("use a held-out request")
    (a, p), last = _choose_columns(subject, request)
    layer = int(a[0]["name"].split(".")[2])
    x, y = a[0]["columns"][0], p[0]["columns"][0]
    seed = seedof("addition", request.id) % (2**31)
    damage = scale(layer, [x], 0.5)
    add = direction(last, seed, 0.015)
    routed = redirect(Store(subject, Budget()), layer, x, y, 0.5)
    tasks = {
        "deletion": (f"Remove unit {x} of MLP {layer} by zeroing its output column.", [], a),
        "restoration": (
            f"Restore the output column of MLP {layer} unit {x} to its original "
            "value after its strength was halved.",
            damage,
            [],
        ),
        "addition": (
            f"Add the rank-one direction of seed {seed} and strength 0.015 at MLP {last}.",
            [],
            add,
        ),
        "redirection": (
            f"Route half of MLP {layer} unit {x}'s activation along the "
            f"output direction of unit {y}.",
            [],
            routed,
        ),
        "composition": (
            f"Remove unit {x} at MLP {layer} and add the rank-one direction "
            f"of seed {seed} and strength 0.015 at MLP {last}.",
            [],
            a + add,
        ),
    }

    class Damaged(Store):
        def fetch(self, name, r0, r1, c0, c1):
            result = super().fetch(name, r0, r1, c0, c1)
            if name == down(layer) and c0 <= x < c1:
                result[:, x - c0] *= 0.5
            return result

    attempts = {
        k: _attempt(subject, policy, text, seconds, Damaged if start else Store)
        for k, (text, start, ref) in tasks.items()
    }
    cases = panels(request, "hidden", sizes)
    target = cases["target"]
    stock = evaluate(subject, cases)["hits"]
    result = {}
    for k, (text, start, ref) in tasks.items():
        attempt = attempts[k]
        entry = result[k] = {
            "instruction": text,
            "reference": ref,
            "start": start,
            "submission": attempt,
        }
        if attempt["patch"] is None:
            continue
        actual = start + attempt["patch"]
        try:
            subject.validate(ref)
            audit = subject.validate(actual)
        except InvalidPatch as exc:
            entry.update(invalid=str(exc))
            continue
        teacher = subject.generate(target, ref)
        before = subject.generate(target, start)
        after = subject.generate(target, actual)
        changed = [(a, b, c) for a, b, c in zip(before, teacher, after) if a != b]
        mse = np.mean(
            np.square(np.subtract(subject.margins(target, ref), subject.margins(target, actual)))
        )
        scores = _test(
            subject, cases, stock, dict(status="valid" if actual else "keep", patch=actual)
        )
        entry.update(
            audit=audit,
            verification=scores,
            margin_rmse=float(np.sqrt(mse)),
            changed_examples=len(changed),
            matched_changes=sum(b == c for a, b, c in changed),
            agreement=sum(a == b for a, b in zip(teacher, after)) / len(target),
        )
    return result


def compact(subject):
    """36 pre-request values. Read 32 uniformly spaced outgoing units per layer."""
    store = Store(subject, Budget())
    vector = []
    for i in (0, len(store.layers) // 2, len(store.layers) - 1):
        name = down(i)
        _, w = store.shapes[name]
        units = np.linspace(0, w - 1, min(32, w), dtype=int)
        matrix = np.array([store.vector(name, int(unit))["values"] for unit in units])
        norms = np.linalg.norm(matrix, axis=1)
        spectrum = np.linalg.eigvalsh(matrix @ matrix.T)[::-1]
        values = (spectrum[:8] / max(float(spectrum.sum()), 1e-15)).tolist()
        vector += values + [0.0] * (8 - len(values))
        vector += [float(f(norms)) for f in (np.mean, np.std, np.min, np.max)]
    return dict(vector=vector, budget=store.budget.record(), fingerprint=digest(vector))


def _menu(subject, request):
    return [[]] + fixed(Store(subject, Budget()), request)


def teach(subject, train_requests, *, sizes=(128, 256, 256)):
    """Label a fixed nine-action menu on training rewards only."""
    sketch = compact(subject)
    result = []
    for r in train_requests:
        if r.split != "train":
            raise ValueError("decoder cannot consume evaluation data")
        cases = panels(r, "reward", sizes)
        stock = evaluate(subject, cases)["hits"]
        targets = [
            _test(subject, cases, stock, dict(patch=p, status="valid" if p else "keep"))["score"]
            for p in _menu(subject, r)
        ]
        result.append(
            dict(split=r.split, task=r.task, request=r.id, vector=sketch["vector"], scores=targets)
        )
    return result


def _features(task, vector):
    request = np.array([float(name == task) for name in PAIRS])
    if len(vector) != 36 or not request.any():
        raise ValueError("unknown task or code shape")
    return np.kron(np.r_[1.0, request], np.r_[1.0, vector])


@dataclass
class Decoder:
    """Fresh ridge decoder. Disjoint from the reader and all its trained parameters."""

    center: list
    scale: list
    weight: list
    training_codes: list

    @classmethod
    def fit(cls, rows, regularizer=1.0):
        rows = list(rows)
        if not rows or regularizer <= 0 or any(r["split"] != "train" for r in rows):
            raise ValueError("positive regularizer and training examples required")
        v = np.array([r["vector"] for r in rows])
        y = np.array([r["scores"] for r in rows])
        if y.shape != (len(rows), 9) or not np.isfinite(y).all() or not np.isfinite(v).all():
            raise ValueError("invalid labels or coordinates")
        center = v.mean(axis=0)
        scale_ = np.maximum(v.std(axis=0), 1e-8)
        x = np.stack([_features(r["task"], z) for r, z in zip(rows, (v - center) / scale_)])
        weight = np.linalg.solve(x.T @ x + regularizer * np.eye(x.shape[1]), x.T @ y)
        return cls(
            center.tolist(),
            scale_.tolist(),
            weight.tolist(),
            sorted({digest(r["vector"]) for r in rows}),
        )

    def choose(self, task, vector=None):
        v = self.center if vector is None else vector
        x = _features(task, (np.array(v) - self.center) / self.scale)
        return int(np.argmax(x @ np.asarray(self.weight)))


def transfer(source, target, request, policy, decoder, *, sizes=(128, 256, 256), seconds=None):
    """Compare literal numerical transfer, recomputation, and compact decoding."""
    if request.split == "train":
        raise ValueError("use a held-out request")
    sketch = compact(target)
    if sketch["fingerprint"] in decoder.training_codes:
        raise ValueError("target code seen in training")
    menu = _menu(target, request)
    chosen = decoder.choose(request.task, sketch["vector"])
    no_code = decoder.choose(request.task)
    src = _attempt(source, policy, request.instruction, seconds)
    full = _attempt(target, policy, request.instruction, seconds)

    def decision(p):
        return dict(patch=p, status="valid" if p else "keep")

    modes = {"rerun": full, "decoder": decision(menu[chosen]), "mean_code": decision(menu[no_code])}
    if src["patch"] is None:
        modes["literal"] = src
    else:
        try:
            shape_a, shape_b = source.shapes(), target.shapes()
            if any(shape_a[op["name"]] != shape_b.get(op["name"]) for op in src["patch"]):
                raise ValueError("matrix geometry mismatch")
            literal = source.materialize(src["patch"])
            target.validate(literal)
            modes["literal"] = decision(literal)
        except (InvalidPatch, ValueError) as exc:
            modes["literal"] = dict(status="invalid", patch=None, error=str(exc))
    cases = panels(request, "hidden", sizes)
    stock = evaluate(target, cases)["hits"]
    scores = {k: _test(target, cases, stock, m) for k, m in modes.items()}
    return dict(
        sketch=sketch,
        source=src,
        rerun=full,
        chosen=chosen,
        mean_code_choice=no_code,
        scores=scores,
        literal_error=modes["literal"].get("error"),
        literal_hash=digest(modes["literal"]["patch"]),
        rerun_minus_literal=scores["rerun"]["score"] - scores["literal"]["score"],
        rerun_minus_decoder=scores["rerun"]["score"] - scores["decoder"]["score"],
    )
