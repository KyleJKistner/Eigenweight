"""Offline intervention histories. Only training requests may enter this bank.

All policy evidence and practice decisions are fixed before reward labels are
computed. Evaluation traces and costs live outside of the training rows.
"""

import json
import math
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from . import proposals, tasks
from .common import digest, lock, read, seedof, write
from .interface import Budget, Store, down, layer_of
from .panels import evaluate
from .patches import InvalidPatch
from .scoring import score


class _Ledger:
    def __init__(self):
        self.totals = defaultdict(lambda: {"seconds": 0.0, "calls": 0, "cases": 0})

    def call(self, name, size, operation, *args, **kwargs):
        bucket = self.totals[name]
        start = monotonic()
        try:
            return operation(*args, **kwargs)
        finally:
            bucket["calls"] += 1
            bucket["cases"] += size
            bucket["seconds"] += monotonic() - start


class _Discovery:
    """Expose only tensor reads, legality, and the predeclared discovery prompts."""

    def __init__(self, subject, allowed, costs, trace):
        self.shapes = subject.shapes
        self.read = subject.read
        self.validate = subject.validate
        self._subject = subject
        self._allowed = tuple(allowed)
        self._costs = costs
        self._trace = trace

    def margins(self, cases, patch=None):
        if tuple(cases) != self._allowed:
            raise ValueError("non-discovery prompt during proposal")
        values = self._costs.call("discovery_sign", len(cases), self._subject.margins, cases, patch)
        self._trace.append({"patch": patch, "margins": values})
        return values

    def discover(self, cases, early, layer, k=8):
        if tuple(cases) != self._allowed:
            raise ValueError("non-discovery prompt during proposal")
        self.validate(early)
        result = self._costs.call(
            "discovery_response",
            2 * len(cases),
            self._subject.discover,
            cases,
            early,
            layer,
            k,
        )
        self._trace.append({"early": early, "layer": layer, "units": result})
        return result


def _counts(run):
    if run is None:
        return "invalid"
    return "/".join(str(sum(run["hits"][k])) for k in tasks.NAMES)


def _gains(stock, run):
    if run is None:
        return score(stock["hits"], status="invalid")
    return score(stock["hits"], run["hits"])


def _brief(store, request, practice, history, slices):
    # The previous action text and practice counts are known to the policy.
    # No result from discovery/evaluation on the proposed action is included.
    h, n = store.shapes[down(store.layers[0])]
    summary = []
    for s in slices:
        if s["role"] == "down":
            norm = math.sqrt(sum(v * v for v in s["values"]))
            summary.append(f"L{s['layer']} u{s['unit']} down norm {norm:.5g}")
    return "\n".join(
        [
            request.instruction,
            f"{len(store.layers)} layers (zero-based), MLP gate/up [{n},{h}], down [{h},{n}].",
            f"Practice target/ordinary/protected out of 8/4/4. Stock {_counts(practice) if practice is not None else 'unobserved'}.",
            *history,
            " ".join(summary),
        ]
    )


def _slices(store, patch):
    # Query one linked triplet per intervention. For a seeded low-rank
    # direction use a reproducible reference unit in the same layer.
    slices = []
    for op in patch:
        name = op["name"]
        col = op["columns"][0] if op["op"] == "scale" else op["seed"] % store.shapes[name][1]
        slices.extend(store.linked(layer_of(name), col))
    return slices


def _row(store, request, subject_id, stock, history, slices, patch, source, prob):
    coefficient = None
    if len(patch) == 1:
        coefficient = float(patch[0].get("factor", patch[0].get("strength")))
    return {
        "request_id": request.id,
        "split": "train",
        "subject_id": subject_id,
        "trial": len(history) + 1,
        "source": source,
        "proposal_probability": prob,
        "text": _brief(store, request, stock, history, slices),
        "slices": slices,
        "action": proposals.code(patch),
        "coefficient": coefficient,
    }


def _explore(subject, request, subject_id, practice, discovery, logs, costs, metadata):
    """Freeze a trajectory using *only* the public practice/discovery side."""
    budget = Budget()
    logs["discovery"] = []
    store = Store(_Discovery(subject, discovery, costs, logs["discovery"]), budget)
    count = sum(map(len, practice.values()))
    stock = costs.call("stock_practice", count, evaluate, subject, practice)
    logs["stock_practice"] = stock
    stream = proposals.candidates(store, request, discovery)
    history, attempts = [], []
    best, choice = 0.0, None
    for index in range(8):
        patch, source, prob = next(stream)
        slices = _slices(store, patch)
        row = _row(store, request, subject_id, stock, history, slices, patch, source, prob)
        row.update(metadata)
        program = row["action"]
        budget.charge("calls", 1, 8)
        # The offline sampler emits Python directly. Conservatively charge one
        # position per UTF-8 byte and one slot per 256-value numerical piece.
        slots = sum((len(t["values"]) + 255) // 256 for t in slices)
        budget.reply(len(row["text"].encode()) + slots, len(program.encode()))
        try:
            audit = costs.call("validate", 0, subject.validate, patch)
            error = None
        except InvalidPatch as exc:
            audit, error = None, str(exc)
        budget.trial(count if audit is not None else 0)
        observed = None
        if audit is not None:
            observed = costs.call("practice", count, evaluate, subject, practice, patch)
            budget.practice_seconds += observed["seconds"]
            # On four-case guard panels require zero lost correct answers.
            value = score(stock["hits"], observed["hits"], limits=(0, 0))["score"]
            if value > best:
                best, choice = value, index
        history.append(program + " " + _counts(observed))
        attempts.append((row, patch))
        logs["trials"].append(
            {
                "index": index + 1,
                "patch": patch,
                "audit": audit,
                "failure": error,
                "practice": observed,
                "evidence_digest": digest(row),
            }
        )
    # Include KEEP as its own counterfactual submission. It sees exactly the
    # same history that was available when the final choice was made.
    keep = _row(store, request, subject_id, stock, history, slices, [], "keep", None)
    keep.update(metadata)
    selected = keep if choice is None else attempts[choice][0]
    budget.reply(len(keep["text"].encode()) + slots, len(selected["action"].encode()))
    logs["practice_choice"] = choice + 1 if choice is not None else "keep"
    return attempts, keep, budget.submit()


def _endpoints(subject, patch, cases, baseline, costs):
    if len(patch) == 2 and all(p["op"] == "scale" and p["factor"] == 0 for p in patch):
        values = costs.call(
            "paired_margins",
            6 * len(cases),
            subject.paired,
            cases,
            patch[:1],
            patch[1:],
            answers=False,
        )
        return [list(x) for x in zip(*(values[k] for k in ("m", "a", "b", "j", "c")), strict=True)]
    edited = costs.call("edited_margins", len(cases), subject.margins, cases, patch)
    return [[m, a] for m, a in zip(baseline, edited, strict=True)]


def _controls(subject, request, reward, stock, attempts, costs):
    """Norm-matched random comparisons use a separate audit budget and no policy access."""
    store = Store(subject, Budget())
    out = []
    for row, patch in attempts:
        matched, diagnostics = costs.call(
            "match",
            0,
            proposals.matched,
            store,
            patch,
            seedof("control", request.id, row["trial"]),
        )
        try:
            audit = subject.validate(matched)
        except InvalidPatch as exc:
            out.append(
                {
                    "trial": row["trial"],
                    "patch": matched,
                    "match": diagnostics,
                    "failure": str(exc),
                    "decision": _gains(stock, None),
                }
            )
            continue
        result = costs.call(
            "control_reward",
            sum(map(len, reward.values())),
            evaluate,
            subject,
            reward,
            matched,
        )
        out.append(
            {
                "trial": row["trial"],
                "patch": matched,
                "match": diagnostics,
                "audit": audit,
                "reward": result,
                "decision": _gains(stock, result),
            }
        )
    return out, store.budget.record()


def _one(subject, request, subject_id, sizes, controls, exploratory=False):
    start = monotonic()
    costs = _Ledger()
    logs = {"request_id": request.id, "trials": []}
    practice = tasks.panels(request, "practice")
    discovery = tasks.panel(request, "discovery", sizes["discovery"][0])
    # Counts are fixed before execution. No individual margin prompts are policy inputs.
    metadata = {"margin_counts": [sizes["margin"][0], sizes["margin"][2]]}
    if exploratory:
        metadata["exploratory"] = True
    attempts, keep, budget = _explore(
        subject, request, subject_id, practice, discovery, logs, costs, metadata
    )
    # The locked history above cannot see any of these labels.
    reward = tasks.panels(request, "reward", sizes["reward"])
    group = tasks.panels(request, "margin", sizes["margin"])
    cases = group["target"] + group["protected"]
    logs["margin_sources"] = {k: [c.source for c in group[k]] for k in ("target", "protected")}
    logs["discovery_sources"] = [c.source for c in discovery]
    size = sum(map(len, reward.values()))
    stock = logs["stock_reward"] = costs.call("stock_reward", size, evaluate, subject, reward)
    base = costs.call("stock_margins", len(cases), subject.margins, cases)
    rows = []
    for (row, patch), trace in zip(attempts, logs["trials"], strict=True):
        edit = None
        endpoints = []
        if trace["failure"] is None:
            edit = costs.call("reward", size, evaluate, subject, reward, patch)
            endpoints = _endpoints(subject, patch, cases, base, costs)
        decision = _gains(stock, edit)
        trace.update(reward=edit, decision=decision)
        # Require strictly positive, independently verified training gains.
        # Failed actions receive their finite direct label, no invented effects.
        rows.append(
            dict(
                row,
                score=decision["score"],
                endpoints=endpoints,
                accepted=decision["accepted"] and decision["score"] > 0,
            )
        )
    rows.append(
        dict(
            keep,
            score=0.0,
            endpoints=[[m, m] for m in base],
            accepted=logs["practice_choice"] == "keep",
        )
    )
    control_budget = None
    if controls:
        logs["controls"], control_budget = _controls(
            subject, request, reward, stock, attempts, costs
        )
    cost = {
        "request_id": request.id,
        "wall_seconds": monotonic() - start,
        "phases": costs.totals,
        "budget": budget,
        "controls": control_budget,
        "discovery_cases": len(discovery),
        "label_cases": len(cases),
        "reward_cases": size,
    }
    return rows, logs, cost


def _checksum(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _freeze_lines(path, records):
    if not path.exists():
        write(path, records, lines=True, immutable=True)
    else:
        # A crash may have occurred between the aggregate and manifest.
        from .common import canonical

        h = sha256()
        for row in records:
            h.update((canonical(row) + "\n").encode("utf-8"))
        if _checksum(path) != h.hexdigest():
            raise ValueError(f"changed aggregate {path}")


def _sizes(requests, small):
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError("expected unique training requests")
    for r in requests:
        if (
            r.split != "train"
            or r.index < 0
            or tasks.requests("train", r.seed, r.index + 1, (r.task,))[-1] != r
        ):
            raise ValueError("only canonical training requests may enter the bank")
    return {
        "practice": (8, 4, 4),
        "reward": (8, 4, 4) if small else (128, 256, 256),
        "discovery": (2 if small else 16, 0, 0),
        "margin": (2, 0, 2) if small else (8, 0, 4),
    }


def collect(
    subject, requests, out, small=False, subject_id="subject", *, controls=None, exploratory=False
):
    """Collect or resume a locked training bank. Prefer an independent Verifier.

    Pass the pinned checkpoint identity as subject_id. Small mode is for
    integration tests and uses reduced reward and auxiliary panels. Exploratory
    collections retain the chosen panel sizes and are barred from confirmation.
    """
    requests = list(requests)
    sizes = _sizes(requests, small)
    if controls is None:
        controls = not small
    root = Path(out)
    design = {
        "schema": 1,
        "requests": requests,
        "subject_id": subject_id,
        "shapes": subject.shapes(),
        "runtime": getattr(subject, "spec", None),
        "sizes": sizes,
        "controls": controls,
        "small": small,
    }
    if exploratory:
        design["exploratory"] = True
    lock(root / "design.json", design)
    if (root / "manifest.json").exists():
        manifest = read(root / "manifest.json")
        if manifest["design"] != digest(design) or any(
            _checksum(root / name) != sig for name, sig in manifest["files"].items()
        ):
            raise ValueError("bank or provenance changed after freezing")
        with (root / "bank.jsonl").open() as f:
            return [json.loads(line) for line in f]
    tasks.check_sources(requests, kinds=tuple(sizes), sizes=sizes)
    shards = root / "requests"
    shards.mkdir(exist_ok=True)
    rows, costs, traces = [], [], []
    for i, r in enumerate(requests):
        block = shards / f"{i:05d}"
        if not block.exists():
            one, log, cost = _one(subject, r, subject_id, sizes, controls, exploratory)
            with TemporaryDirectory(dir=shards) as scratch:
                temp = Path(scratch)
                for name, data in (("rows", one), ("evaluation", log), ("costs", cost)):
                    write(temp / f"{name}.json", data, immutable=True)
                write(temp / "checksum.json", digest([one, log, cost]), immutable=True)
                temp.rename(block)
        else:
            one, log, cost = (
                read(block / f"{key}.json") for key in ("rows", "evaluation", "costs")
            )
            if read(block / "checksum.json") != digest([one, log, cost]):
                raise ValueError(f"changed request shard {i}")
        rows.extend(one)
        costs.append(cost)
        traces.append(block / "evaluation.json")
    names = ("bank.jsonl", "costs.jsonl", "evaluation.jsonl")
    _freeze_lines(root / names[0], rows)
    _freeze_lines(root / names[1], costs)
    _freeze_lines(root / names[2], (read(path) for path in traces))
    lock(
        root / "manifest.json",
        {
            "design": digest(design),
            "requests": len(requests),
            "proposals": 8 * len(requests),
            "rows": len(rows),
            "accepted": sum(r["accepted"] for r in rows),
            "files": {name: _checksum(root / name) for name in names},
        },
    )
    return rows


_FILES = ("bank.jsonl", "costs.jsonl", "evaluation.jsonl")


def _check_files(path, design):
    manifest = read(path / "manifest.json")
    if manifest["design"] != digest(design) or set(manifest["files"]) != set(_FILES):
        raise ValueError("changed bank design or file list")
    if any(_checksum(path / name) != manifest["files"][name] for name in _FILES):
        raise ValueError("changed bank archive")
    n = len(design["requests"])
    if (manifest["requests"], manifest["proposals"], manifest["rows"]) != (n, 8 * n, 9 * n):
        raise ValueError("incomplete bank")
    return manifest


def _records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _validate_remote(path, draws, expected, reply):
    design = read(path / "design.json")
    if digest({key: design[key] for key in expected}) != digest(expected):
        raise ValueError("remote request or subject mismatch")
    if set(design) != set(expected) | {"runtime", "shapes"} or not design["shapes"]:
        raise ValueError("invalid remote runtime or matrix schema")
    manifest = _check_files(path, design)
    rows = list(_records(path / "bank.jsonl"))
    if (
        reply["rows"] != manifest["rows"]
        or len(rows) != reply["rows"]
        or digest(rows) != reply["hash"]
    ):
        raise ValueError("remote response hash mismatch")
    if manifest["accepted"] != sum(r["accepted"] for r in rows):
        raise ValueError("accepted-label count mismatch")
    sizes = design["sizes"]
    count = sum(sizes["margin"])
    for j, (r, cost, log) in enumerate(
        zip(draws, _records(path / "costs.jsonl"), _records(path / "evaluation.jsonl"), strict=True)
    ):
        if (
            cost["request_id"] != r.id
            or log["request_id"] != r.id
            or cost["reward_cases"] != sum(sizes["reward"])
            or cost["label_cases"] != count
            or cost["discovery_cases"] != sizes["discovery"][0]
            or cost["budget"]["trials"] != 8
            or not cost["budget"]["submitted"]
            or len(log.get("controls", [])) != 8 * design["controls"]
        ):
            raise ValueError("remote audit record mismatch")
        stock = log["stock_reward"]
        if stock["panel_hash"] != digest(tasks.panels(r, "reward", sizes["reward"])):
            raise ValueError("wrong reward panel")
        margin = tasks.panels(r, "margin", sizes["margin"])
        if log["margin_sources"] != {
            k: [c.source for c in margin[k]] for k in ("target", "protected")
        } or log["discovery_sources"] != [
            c.source for c in tasks.panel(r, "discovery", sizes["discovery"][0])
        ]:
            raise ValueError("changed source IDs")
        block = rows[9 * j : 9 * j + 9]
        for i, (row, source) in enumerate(
            zip(block, ["random"] * 4 + ["guided"] * 4 + ["keep"], strict=True)
        ):
            if (
                row["request_id"] != r.id
                or row["trial"] != i + 1
                or row["split"] != "train"
                or row["source"] != source
                or row["subject_id"] != design["subject_id"]
                or row.get("exploratory", False) != design.get("exploratory", False)
                or row.get("margin_counts", sizes["margin"][::2]) != sizes["margin"][::2]
            ):
                raise ValueError("remote row out of order")
        keep = block[-1]
        if (
            keep["score"] != 0
            or keep["action"] != "keep()"
            or keep["accepted"] != (log["practice_choice"] == "keep")
            or len(keep["endpoints"]) != count
            or any(len(pair) != 2 or pair[0] != pair[1] for pair in keep["endpoints"])
        ):
            raise ValueError("invalid KEEP label")
        for row, trace in zip(block[:-1], log["trials"], strict=True):
            original = {k: v for k, v in row.items() if k not in ("score", "accepted", "endpoints")}
            reward = trace["reward"]
            failed = trace["failure"] is not None
            decision = _gains(stock, reward)
            if (
                failed != (reward is None)
                or (reward and reward["panel_hash"] != stock["panel_hash"])
                or trace["decision"] != decision
                or decision["score"] != row["score"]
                or row["accepted"] != (decision["accepted"] and decision["score"] > 0)
                or trace["evidence_digest"] != digest(original)
                or row["action"] != proposals.code(trace["patch"])
            ):
                raise ValueError("unverified remote training label")
            width = 5 if row["trial"] == 7 else 2
            if len(row["endpoints"]) != (0 if failed else count) or any(
                len(vals) != width or vals[0] != base[0]
                for vals, base in zip(row["endpoints"], keep["endpoints"])
            ):
                raise ValueError("bad remote margin labels")
    return design, manifest


def collect_remote(env, requests, out, *, rendering, small=False, chunk_size=4, exploratory=False):
    """Checkpoint bounded Colab calls locally. Never resubmit a verified chunk on retry.

    The remote collect endpoint remains identical to local collection. Pin the
    full design first, authenticate chunks before publishing, stream aggregates
    in draw order and publish the usual training manifest last.
    """
    draws = list(requests)
    sizes = _sizes(draws, small)
    if type(chunk_size) is not int or not 1 <= chunk_size <= 8:
        raise ValueError("use 1..8 requests per remote call")
    if rendering not in ("chat", "plain"):
        raise ValueError("invalid rendering")
    root = Path(out)
    machine = env.call("info")
    if machine.get("rendering", rendering) != rendering:
        raise ValueError("remote rendering mismatch")
    base = dict(
        schema=1,
        subject_id=machine["subject"] + ":" + rendering,
        sizes=sizes,
        controls=not small,
        small=small,
    )
    if exploratory:
        base["exploratory"] = True
    spec = dict(**base, requests=draws, machine=machine, chunk_size=chunk_size)
    lock(root / "collection.json", spec)
    if (root / "manifest.json").exists():
        design = read(root / "design.json")
        if digest({k: design[k] for k in (*base, "requests")}) != digest(
            dict(base, requests=draws)
        ):
            raise ValueError("changed collection design")
        frozen = _check_files(root, design)
        return dict(rows=frozen["rows"], hash=frozen["rows_hash"], out=str(root))
    tasks.check_sources(draws, kinds=tuple(sizes), sizes=sizes)
    parts = root / "shards"
    parts.mkdir(exist_ok=True)
    prefix = f"/content/bank-{digest(spec)[:24]}"
    accepted = 0
    chunks = []
    for i in range(0, len(draws), chunk_size):
        subset = draws[i : i + chunk_size]
        expected = dict(base, requests=subset)
        remote = f"{prefix}-{i:05d}"
        block = parts / f"{i:05d}"
        if block.exists():
            receipt = read(block / "receipt.json")
            design = read(block / "design.json")
            if digest({k: design[k] for k in expected}) != digest(expected):
                raise ValueError("changed request chunk")
            manifest = _check_files(block, design)
            if receipt["manifest"] != digest(manifest):
                raise ValueError("changed chunk manifest")
            lock(root / "design.json", dict(design, requests=draws))
        else:
            start = monotonic()
            reply = env.call(
                "collect",
                requests=[asdict(r) for r in subset],
                out=remote,
                subject_id=base["subject_id"],
                small=small,
                **({"exploratory": True} if exploratory else {}),
            )
            collected = monotonic()
            with TemporaryDirectory(dir=parts) as scratch:
                download = Path(scratch) / "remote"
                env.download(remote, download)
                downloaded = monotonic()
                design, manifest = _validate_remote(download, subset, expected, reply)
                # Do not publish a chunk with different shapes, decoding or runtime.
                lock(root / "design.json", dict(design, requests=draws))
                receipt = dict(
                    manifest=digest(manifest),
                    remote=remote,
                    rows_hash=reply["hash"],
                    call_seconds=collected - start,
                    download_seconds=downloaded - collected,
                )
                publish = Path(scratch) / "verified"
                publish.mkdir()
                for name in (*_FILES, "manifest.json", "design.json"):
                    (download / name).rename(publish / name)
                write(publish / "receipt.json", receipt, immutable=True)
                publish.rename(block)
        accepted += manifest["accepted"]
        chunks.append(block)
    # Hash the canonical JSON list without holding the entire numerical bank in RAM.
    h = sha256(b"[")
    for name in _FILES:

        def records(name=name):
            from .common import canonical

            first = True
            for path in chunks:
                for row in _records(path / name):
                    if name == "bank.jsonl":
                        if not first:
                            h.update(b",")
                        h.update(canonical(row).encode())
                        first = False
                    yield row

        _freeze_lines(root / name, records())
    h.update(b"]")
    n = len(draws)
    lock(
        root / "manifest.json",
        dict(
            design=digest(read(root / "design.json")),
            requests=n,
            proposals=8 * n,
            rows=9 * n,
            accepted=accepted,
            rows_hash=h.hexdigest(),
            files={name: _checksum(root / name) for name in _FILES},
        ),
    )
    return dict(rows=9 * n, hash=h.hexdigest(), out=str(root))
