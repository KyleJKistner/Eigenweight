"""Constrained local reader evaluation, separate from hosted text policies."""

import argparse
import copy
import math
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch

from . import proposals, tasks
from .bank import _brief, _checksum, _counts, _slices
from .common import digest, read, write
from .interface import Budget, Exceeded, Kernel, Store
from .panels import evaluate
from .patches import InvalidPatch
from .rendering import fingerprint
from .scoring import score
from .stats import lineages
from .training import PRIMARY, load_reader
from .verifier import Verifier

_TREATMENTS = ("correct", "masked", "reassigned")
_SHIFTS = (0, 4, 6)


def _check(request, seconds):
    if request.split == "train" or request.split not in tasks.SPLITS:
        raise ValueError("expected an evaluation request")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("fix a positive wall-clock limit from development timings")


def _menu(store, request, step, stock, history, system):
    """Three candidates per turn, with independent draws for each family."""
    rows = []
    for shift in _SHIFTS:
        draw = replace(request, id=f"{request.id}/reader/{shift}")
        patch = proposals.fixed(store, draw)[(step + shift) % 8]
        slices = _slices(store, patch)
        # All routes pay for the identical reads. Tools receive text from
        # Reader.encode. The numerical branch gets coordinates without norms.
        summaries = slices if system == "hybrid" else []
        text = _brief(store, request, stock, history[-2:], summaries)
        rows.append({"text": text, "slices": slices, "action": proposals.code(patch)})
    return rows


@torch.inference_mode()
def _rank(model, rows, budget, treatment):
    """Count the whole candidate menu against the turn, including action positions."""
    model.eval()
    items = [model.encode(row, replay=treatment) for row in rows]
    positions = sum(map(len, items))
    if positions > 4096:
        raise Exceeded("context")
    layout = digest(
        [
            {
                "text": item.ids,
                "action": item.action,
                "role": item.tokens.role.tolist(),
                "link": item.tokens.link.tolist(),
                "position": item.tokens.metadata[:, 2:].tolist(),
            }
            for item in items
        ]
    )
    center, scale = model.score_scale
    scores = [float(model(item).direct) * scale + center for item in items]
    if not all(math.isfinite(x) for x in scores):
        raise FloatingPointError("nonfinite reader prediction")
    choice = max(range(len(items)), key=scores.__getitem__)
    generated = len(items[choice].action)
    budget.reply(positions - generated, generated)
    return rows[choice]["action"], {
        "choice": choice,
        "scores": scores,
        "positions": positions,
        "layout": layout,
        "slots": sum(len(x.tokens) for x in items),
        "evidence": digest(rows),
        "actions": [row["action"] for row in rows],
    }


def _decide(patch, status, budget):
    return {"patch": patch, "status": status, "meter": budget.record()}


def _submit(reader, index, budget):
    final = f"submit({index})" if index is not None else "keep()"
    generated = len(reader.tokenizer.encode(final, add_special_tokens=False)) + 1
    budget.reply(0, generated)
    budget.submit()


def _error(exc):
    return "timeout" if str(exc) == "timeout" or isinstance(exc, TimeoutError) else "invalid"


def _grade(subject, request, choices, small, reload):
    """Open the private panel only after all choices being compared are fixed."""
    cases = tasks.panels(request, "hidden", (8, 4, 4) if small else None)
    start = monotonic()
    stock = evaluate(subject, cases)
    cache = {}

    class Cold:
        @staticmethod
        def generate(group, patch):
            return subject.reload_generate(group, patch)

    for record in choices.values():
        patch, status = record["patch"], record["status"]
        edited = None
        if status == "valid":
            key = digest(patch)
            if key not in cache:
                cache[key] = evaluate(Cold if reload else subject, cases, patch)
            edited = cache[key]["hits"]
        record["decision"] = score(stock["hits"], edited, status=status)
    return {
        "request": request.id,
        "task": request.task,
        "split": request.split,
        "small": small,
        "reload": reload,
        "panel_hash": stock["panel_hash"],
        "evaluation_seconds": monotonic() - start,
        "hidden_runs": 1 + len(cache),
        "choices": choices,
    }


def replay(subject, request, reader, *, seconds, small=False, reload=True):
    """A single frozen retrieval, three alternative next actions, no practice trials."""
    _check(request, seconds)
    if reader.cfg.system == "tools":
        raise ValueError("the numerical content contrast requires numerical token slots")
    shared = Budget(seconds=seconds)
    store = Store(subject, shared)
    choices = {}
    try:
        rows = _menu(store, request, 0, None, [], reader.cfg.system)
        shared.check()
    except Exceeded as exc:
        for name in _TREATMENTS:
            choices[name] = _decide(None, _error(exc), shared)
        return _grade(subject, request, choices, small, reload)
    preparation = monotonic() - shared.start
    layouts = set()
    for name in _TREATMENTS:
        # Each treatment pays the same observed retrieval and transfer time.
        budget = copy.deepcopy(shared)
        budget.start = monotonic() - preparation
        ranking = None
        try:
            action, ranking = _rank(reader, rows, budget, name)
            layouts.add(ranking["layout"])
            patch = Kernel(Store(subject, budget), static=True).run(action)
            budget.trial()
            subject.validate(patch)
            budget.submit()
            record = _decide(patch, "valid", budget)
        except (InvalidPatch, Exceeded, TimeoutError) as exc:
            record = _decide(None, _error(exc), budget)
        choices[name] = {**record, "ranking": ranking}
    if len(layouts) > 1:
        raise RuntimeError("replay changed text, metadata or slot layout")
    return _grade(subject, request, choices, small, reload)


def live(subject, request, reader, *, seconds, small=False, reload=True):
    """Rank fresh candidates on each turn and submit the best safe practice result."""
    _check(request, seconds)
    budget = Budget(seconds=seconds)
    store = Store(subject, budget)
    kernel = Kernel(store)
    practice = tasks.panels(request, "practice")
    first, best, best_score, best_index = None, [], 0.0, None
    history, trace = [], []
    try:
        stock = evaluate(subject, practice)
        budget.practice_seconds += stock["seconds"]
        for i in range(8):
            rows = _menu(store, request, i, stock, history, reader.cfg.system)
            action, ranking = _rank(reader, rows, budget, "correct")
            patch = kernel.run(action)
            observed = None
            try:
                subject.validate(patch)
            except InvalidPatch as exc:
                budget.trial()
                ranking["failure"] = str(exc)
            else:
                budget.trial(16)
                observed = evaluate(subject, practice, patch)
                budget.practice_seconds += observed["seconds"]
                result = score(stock["hits"], observed["hits"], limits=(0, 0))
                ranking["practice"] = result
                if result["score"] > best_score:
                    best_score, best, best_index = result["score"], patch, i + 1
            trace.append(ranking)
            history.append(action + " " + _counts(observed))
            budget.check()
            if i == 0:
                one = copy.deepcopy(budget)
                _submit(reader, best_index, one)
                first = _decide(best, "valid" if best else "keep", one)
        # The deterministic selection call requires no additional Python execution.
        _submit(reader, best_index, budget)
        full = _decide(best, "valid" if best else "keep", budget)
    except (Exceeded, TimeoutError) as exc:
        full = _decide(None, _error(exc), budget)
    result = _grade(subject, request, {"one": first or dict(full), "full": full}, small, reload)
    result.update(
        turns=trace,
        system=reader.cfg.system,
        whole=reader.cfg.whole,
        token_width=reader.cfg.token_width,
    )
    return result


def compare_widths(subject, request, patch_reader, whole_reader, **options):
    """Compare two complete searches at fixed read volume on one equal-width subject."""
    a, b = patch_reader.cfg, whole_reader.cfg
    if (
        a.whole
        or a.token_width != 256
        or not b.whole
        or a.system != b.system
        or a.system == "tools"
        or a.backbone != b.backbone
    ):
        raise ValueError("expected a matched numerical or hybrid patch/whole pair")
    widths = {shape[0] for name, shape in subject.shapes().items() if ".down_proj." in name}
    if widths != {b.token_width}:
        raise ValueError("whole tokens must span each complete outgoing vector")
    left, right = [live(subject, request, m, **options) for m in (patch_reader, whole_reader)]

    def coordinates(run):
        return [
            (r["tensor"], r["rows"], r["columns"]) for r in run["choices"]["full"]["meter"]["log"]
        ]

    if left["panel_hash"] != right["panel_hash"]:
        raise RuntimeError("unpaired evaluation panels")
    return {
        "patch": left,
        "whole": right,
        "matched_reads": coordinates(left) == coordinates(right)
        and all(len(x["turns"]) == 8 for x in (left, right)),
    }


def _identity(subject):
    spec = subject.spec
    if spec["model_path"] == "tiny":
        return f"tiny-seed-{spec['seed']}"
    return fingerprint(spec["model_path"])


def _registered(plan, subject_id, weight_hash, split, draws):
    if plan is None or plan.get("checksum") != digest(
        {k: v for k, v in plan.items() if k != "checksum"}
    ):
        raise ValueError("lock the development-derived sample before private testing")
    if plan.get("system") != "hybrid":
        raise ValueError("a hybrid power plan is required for numerical confirmation")
    lineages(plan["manifest"])
    if not any(
        s["id"] == subject_id and s.get("split") == split and s.get("sha256") == weight_hash
        for s in plan["manifest"]
    ):
        raise ValueError("unregistered subject or checkpoint fingerprint mismatch")
    if split != "dev" and set(plan["development"]["requests"]) & {r.id for r in draws}:
        raise ValueError("evaluation requests overlap development")


def _check_reader(reader):
    # Probe the actual tokenizer, independently of metadata in training.json.
    cfg = reader.cfg
    if cfg.system != "hybrid" or cfg.token_width != 256 or cfg.whole:
        raise ValueError("expected a 256-value hybrid reader")
    probe = {"text": "w", "slices": [{"role": "up", "layer": 0, "values": [1.0] * 257}]}
    slots = reader.encode(probe, include_action=False).tokens
    if slots.valid.sum(1).tolist() != [256, 1] or slots.direction.shape != (2, 256):
        raise ValueError("tokenizer does not produce 256-value patches")


def paired(
    subject,
    requests,
    subject_id,
    training_report_path,
    *,
    seconds,
    device="cpu",
    small=False,
    reload=True,
    plan=None,
):
    """Evaluate every paired pre-online fit for one subject and return stats rows."""
    draws = list(requests)
    if (
        not draws
        or len({r.id for r in draws}) != len(draws)
        or len({r.split for r in draws}) != 1
        or draws[0].split not in ("dev", "test", "replicate")
        or any(r.task not in tasks.TASKS for r in draws)
    ):
        raise ValueError("expected unique, paired primary requests in a single evaluation split")
    split = draws[0].split
    if split != "dev" and small:
        raise ValueError("use development draws for smoke evaluations")
    weight_hash = _identity(subject)
    if split != "dev" or plan is not None:
        _registered(plan, subject_id, weight_hash, split, draws)
    report = read(training_report_path)
    cfg = report["config"]
    if cfg["system"] != "hybrid" or cfg["token_width"] != 256 or cfg["whole"]:
        raise ValueError("primary requires the 256-value hybrid")
    if not small and (
        not reload
        or len(cfg["seeds"]) != 3
        or len(set(cfg["seeds"])) != 3
        or len(draws) != 32
        or any(sum(r.task == t for r in draws) != 8 for t in tasks.TASKS)
    ):
        raise ValueError("primary requires reload, three seeds and eight requests per task")
    if plan and sorted(cfg["seeds"]) != sorted(plan["development"]["seeds"]):
        raise ValueError("seed mismatch against the locked design")
    budget_hash = digest(
        {
            "seconds": seconds,
            "small": small,
            "reload": reload,
            "turns": 8,
            "shifts": _SHIFTS,
            "max_tokens": 8192,
            "max_reads": 4000000,
        }
    )
    root = Path(training_report_path).parent
    results = []
    # Check every adapter header before opening any private panel.
    jobs = []
    for seed in cfg["seeds"]:
        d = root / f"seed-{seed}"
        warmup = _checksum(d / "warm.resume.pt")
        order = digest([report["run_id"], report["bank_sha256"], seed])
        for arm in PRIMARY:
            # Locate moved reports relative to their run directory.
            filename = Path(report["checkpoints"][arm][str(seed)]).name
            path = d / filename
            meta = torch.load(path, map_location="cpu", weights_only=True)
            if (
                meta.get("phase") != "pre_online"
                or meta.get("seed") != seed
                or meta.get("arm") != arm
                or meta.get("run_id") != report["run_id"]
            ):
                raise ValueError("incompatible pre-online checkpoint")
            actual = meta["config"]
            if (
                actual["system"] != "hybrid"
                or actual["token_width"] != 256
                or actual["whole"]
                or meta["state"]["numeric.payload.weight"].shape[-1] != 256 + 2
            ):
                raise ValueError("checkpoint must use the 256-value hybrid projection")
            del meta
            jobs.append((seed, arm, path, warmup, order))
    for seed, arm, path, warmup, order in jobs:
        reader = load_reader(path, device)
        _check_reader(reader)
        for r in draws:
            run = live(subject, r, reader, seconds=seconds, small=small, reload=reload)
            full = run["choices"]["full"]
            results.append(
                {
                    "subject": subject_id,
                    "subject_sha256": weight_hash,
                    "request": r.id,
                    "task": r.task,
                    "split": split if not small else "smoke",
                    "seed": seed,
                    "arm": arm,
                    "system": reader.cfg.system,
                    "token_width": reader.cfg.token_width,
                    "online": False,
                    "data_order": order,
                    "budget_hash": budget_hash,
                    "warmup_hash": warmup,
                    "score": full["decision"]["score"],
                    "run": run,
                }
            )
        del reader
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("live", "replay", "paired"))
    p.add_argument("checkpoint", help="frozen .pt or training.json for paired mode")
    p.add_argument("output")
    p.add_argument("--subject", required=True, help="local subject directory or tiny")
    p.add_argument("--subject-id", required=True)
    p.add_argument("--subject-device", default="cpu")
    p.add_argument("--reader-device", default="cpu")
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--seed", type=int, required=True, help="request draw seed")
    p.add_argument("--split", choices=("dev", "test", "replicate"), default="dev")
    p.add_argument("--plan")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.split != "dev":
        p.error("use development draws for smoke evaluations")
    draws = tasks.requests(args.split, args.seed, per_task=1 if args.smoke else 8)
    opts = {"seconds": args.seconds, "small": args.smoke, "reload": not args.smoke}
    if args.smoke:
        torch.set_num_threads(1)
    with Verifier(args.subject, device=args.subject_device, max_new_tokens=8) as subject:
        if args.mode == "paired":
            rows = paired(
                subject,
                draws,
                args.subject_id,
                args.checkpoint,
                device=args.reader_device,
                plan=read(args.plan) if args.plan else None,
                **opts,
            )
        else:
            policy = load_reader(args.checkpoint, args.reader_device)
            run = live if args.mode == "live" else replay
            rows = [{"subject": args.subject_id, **run(subject, r, policy, **opts)} for r in draws]
    write(args.output, rows, lines=True, immutable=True)


if __name__ == "__main__":
    main()
