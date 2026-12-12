"""Tinker training stages, immutable dataset identities, checkpoints and resumption."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import torch
import tinker

from .common import digest, read, write, lock
from .environment import TOOLS
from .forecast import forecast_stats, forecast_step
from .training import PRIMARY, apply_bank_design


def nonconfirmatory(record):
    """Recognize study metadata and Tinker paths, even when used without their report."""
    if isinstance(record, dict):
        return bool(
            record.get("exploratory")
            or record.get("integration")
            or record.get("online")
            or record.get("pre_online") is False
            or str(record.get("study", "")).startswith("exploratory")
            or any(
                nonconfirmatory(record[key])
                for key in ("state", "starting_state", "sampler", "shared", "checkpoint")
                if key in record
            )
        )
    if not record:
        return False
    name = Path(unquote(urlsplit(str(record)).path)).name
    return name.startswith(
        ("exploratory-", "explore-", "blind-repair", "integration-", "online-", "signal-")
    )


def bank_rows(folder):
    root = Path(folder)
    manifest = read(root / "manifest.json")
    design = read(root / "design.json")
    if digest(design) != manifest["design"]:
        raise ValueError("bank design changed")
    for file, sha in manifest["files"].items():
        if file not in ("bank.jsonl", "evaluation.jsonl", "costs.jsonl"):
            raise ValueError("bad manifest")
        with (root / file).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("bank file checksum mismatch")
    if "bank.jsonl" not in manifest["files"]:
        raise ValueError("bank missing")
    # Do not retain numerical arrays in RAM on the tools track.
    rows = []
    marked = design.get("small") or nonconfirmatory(design)
    with (root / "bank.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            row.pop("slices", None)
            if row.get("split") != "train":
                raise ValueError("training bank must exclude other splits")
            apply_bank_design(row, design)
            if marked:
                row["exploratory"] = True
            rows.append(row)
    if len(rows) != manifest["rows"]:
        raise ValueError("incomplete bank")
    return rows


def warmups(rows):
    """Deterministic demonstrations of the tools, independent of held-out tasks."""
    examples = []
    unique = set()
    for row in rows:
        if row["request_id"] in unique:
            continue
        unique.add(row["request_id"])
        header = "\n".join(row["text"].splitlines()[:2])
        examples.extend(
            [
                dict(
                    text=header + "\nRead the norm of output unit 0 at the first layer.",
                    action="unitnorm(0,0)",
                ),
                dict(
                    text=header + "\nFind the two strongest output columns among the first eight.",
                    action="top(0,0,8,2)",
                ),
                dict(
                    text=header
                    + "\nInspect the first four entries of the gate row linked to unit 1.",
                    action="fetch('model.layers.0.mlp.gate_proj.weight',1,2,0,4)",
                ),
                dict(
                    text=header + "\nReturn the first four entries of its outgoing column.",
                    action="fetch('model.layers.0.mlp.down_proj.weight',0,4,1,2)",
                ),
            ]
        )
    return examples


def ce_batch(fmt, rows, stage):
    """Shift the input, targets and renderer loss mask exactly once."""
    data = []
    lengths = []
    tape = []
    for row in rows:
        if row.get("split", "train") != "train":
            raise ValueError("wrong training split")
        if stage == "cpt":
            # No hidden answers or post-action reward fields.
            text = TOOLS + "\n" + row["text"] + "\n" + row["action"]
            ids = list(fmt.tokenizer.encode(text, add_special_tokens=False))
            w = [1.0] * len(ids)
        elif stage in ("warmup", "sft"):
            if stage == "sft" and not row.get("accepted"):
                raise ValueError("unverified imitation")
            ids, w = fmt.supervised(TOOLS + "\n" + row["text"], row["action"])
        else:
            raise ValueError("unknown stage")
        if not 1 <= len(ids) - 1 <= fmt.cfg.context or not sum(w[1:]):
            raise ValueError("empty or oversized training example")
        weights = torch.tensor(w[1:], dtype=torch.float32)
        weights /= weights.sum() * len(rows)
        tape.append([ids, w])
        data.append(
            tinker.Datum(
                model_input=tinker.ModelInput.from_ints(ids[:-1]),
                loss_fn_inputs={"target_tokens": ids[1:], "weights": weights},
            )
        )
        lengths.append(len(ids) - 1)
    return data, {"batch_sha256": digest(tape), "lengths": lengths, "positions": sum(lengths)}


def ce_step(backend, client, batch, stage):
    data, ledger = ce_batch(backend.fmt, batch, stage)
    start = time.monotonic()
    fwd = client.forward_backward(data, loss_fn="cross_entropy").result()
    losses = [
        float((d.loss_fn_inputs["weights"].to_torch() * -out["logprobs"].to_torch()).sum())
        for d, out in zip(data, fwd.loss_fn_outputs, strict=True)
    ]
    if not all(math.isfinite(l) for l in losses):
        raise FloatingPointError("nonfinite imitation loss")
    client.optim_step(backend.optimizer).result()
    elapsed = time.monotonic() - start
    backend.charge(stage, train=ledger["positions"], seconds=elapsed)
    return dict(**ledger, loss=sum(losses), elapsed_seconds=elapsed)


@dataclass(frozen=True)
class Schedule:
    seeds: tuple = (0, 1, 2)
    arms: tuple = PRIMARY
    cpt: int = 0
    warmup: int = 50
    forecast: int = 1000
    sft: int = 250
    batch_size: int = 4
    save_every: int = 50
    pack: bool = True

    def __post_init__(self):
        if (
            min(self.cpt, self.warmup, self.forecast, self.sft) < 0
            or min(self.batch_size, self.save_every) < 1
            or not self.arms
            or not set(self.arms) <= set(PRIMARY)
            or not self.seeds
            or len(set(self.arms)) != len(self.arms)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("bad schedule")


def order(rows, seed, size, steps):
    rng = random.Random(seed)
    ids = list(range(len(rows)))
    if not ids and steps:
        raise ValueError("empty curriculum")
    remaining = []
    for _ in range(steps):
        while len(remaining) < size:
            rng.shuffle(ids)
            remaining.extend(ids)
        yield [rows[i] for i in remaining[:size]]
        del remaining[:size]


def demonstrations(rows):
    """Include an explicit terminal call for every independently verified edit."""
    result = []
    for row in rows:
        if not row["accepted"]:
            continue
        result.append(row)
        if row["action"] != "keep()":
            # Direct submission is legal and avoids inventing intermediate
            # feedback or a trial number that might refer to a failed edit.
            result.append(dict(row, action="submit(" + row["action"] + ")"))
    return result


def packed_order(rows, seed, size, steps, lengths, capacity):
    """Next-fit bins of independent datums, with no attention between histories."""
    if len(lengths) != len(rows) or not lengths or not 0 < min(lengths) <= max(lengths) <= capacity:
        raise ValueError("invalid packed lengths")
    rng = random.Random(seed)
    ids = list(range(len(rows)))
    at = len(ids)
    for _ in range(steps):
        current = []
        for _ in range(size):
            used = 0
            while True:
                if at == len(ids):
                    rng.shuffle(ids)
                    at = 0
                i = ids[at]
                if used + lengths[i] > capacity:
                    break
                current.append(rows[i])
                used += lengths[i]
                at += 1
                if used == capacity:
                    break
        yield current


def _lengths(fmt, rows, stage, stats):
    if stage in PRIMARY:
        from .forecast import forecast_batch

        suffix = forecast_batch(fmt.tokenizer, rows[:1], stats, fmt.cfg.context)[2]["positions"]
        suffix -= len(rows[0]["prefix_ids"]) + len(rows[0]["action_ids"])
        return [len(r["prefix_ids"]) + len(r["action_ids"]) + suffix for r in rows]
    return [ce_batch(fmt, [r], stage)[1]["positions"] for r in rows]


def _phase(backend, client, rows, seed, stage, steps, folder, plan, stats=None, *, prefix=""):
    if not steps:
        return client, []
    folder = Path(folder)
    path = folder / (stage + ".json")
    state = read(path) if path.exists() else {"updates": []}
    history = state["updates"]
    if history:
        if not prefix and nonconfirmatory(state):
            raise ValueError("cannot resume an exploratory phase in confirmatory training")
        client = backend.new(seed, state["checkpoint"], resume=True)
    if not rows:
        raise ValueError("no training rows for " + stage)
    if plan.pack:
        lengths = _lengths(backend.fmt, rows, stage, stats)
        batches = packed_order(rows, seed, plan.batch_size, steps, lengths, backend.cfg.context)
    else:
        batches = order(rows, seed, plan.batch_size, steps)
    for i, batch in enumerate(batches, 1):
        if i <= len(history):
            continue
        if stage in PRIMARY:
            event = forecast_step(
                client,
                backend.fmt.tokenizer,
                backend.optimizer,
                batch,
                stats,
                arm=stage,
                context=backend.cfg.context,
            )
            backend.charge(
                stage,
                forward=event["forward_positions"],
                train=event["forward_backward_positions"],
                seconds=event["elapsed_seconds"],
            )
        else:
            event = ce_step(backend, client, batch, stage)
        history.append(event)
        if i % plan.save_every == 0 or i == steps:
            name = f"{prefix}{stage}-{seed}-{i}"
            state["checkpoint"] = client.save_state(name, ttl_seconds=backend.cfg.ttl).result().path
            write(path, state)
    return client, history


def train(
    backend,
    rows,
    out,
    plan=Schedule(),
    *,
    pilot=None,
    probe=None,
    integration=False,
    exploratory=False,
    starting_state=None,
):
    """Keep confirmatory fits, exploratory schedules and bounded integration distinct."""
    root = Path(out)
    if any(r.get("split") != "train" for r in rows):
        raise ValueError("train split only")
    marked = nonconfirmatory(starting_state) or any(nonconfirmatory(r) for r in rows)
    if marked and not (integration or exploratory):
        raise ValueError("exploratory banks or checkpoints cannot enter confirmatory training")
    exploratory = exploratory or marked
    prefix = "exploratory-" if exploratory else "integration-" if integration else ""
    if integration:
        if max(plan.warmup, plan.cpt, plan.forecast, plan.sft) > 4 or len(plan.seeds) > 1:
            raise ValueError("integration is limited to four steps per phase and one seed")
    elif not exploratory and not (
        pilot
        and not nonconfirmatory(pilot)
        and pilot.get("launch")
        and pilot.get("gate", {}).get("passed")
        and pilot["gate"].get("complete")
        and pilot.get("model") == backend.cfg.model
        and pilot.get("rendering") in ("plain", "chat")
    ):
        raise ValueError("full research training requires the complete 32-request pilot gate")
    if plan.forecast and not (
        probe and probe.get("passed") and digest(probe["config"]) == digest(asdict(backend.cfg))
    ):
        raise ValueError("first pass the live continuous-loss calibration on this configuration")
    stats = forecast_stats(rows)
    lock(
        root / "experiment.json",
        dict(
            backend=asdict(backend.cfg),
            schedule=asdict(plan),
            training_rows=digest(rows),
            target_layout=stats["target_layout"],
            exploratory=exploratory,
            pilot=digest(pilot),
            probe=digest(probe),
            integration=integration,
            starting_state=starting_state,
        ),
    )
    forecast_rows = [backend.fmt.for_forecast(r) for r in rows] if plan.forecast else []
    lock(root / "statistics.json", stats)
    verified = demonstrations(rows)
    if plan.sft and not verified:
        raise ValueError("no verified demonstrations")
    if plan.forecast and not (integration or exploratory):
        lens = _lengths(backend.fmt, forecast_rows, "direct", stats)
        for seed in plan.seeds:
            batches = (
                packed_order(
                    forecast_rows,
                    seed + 3000,
                    plan.batch_size,
                    plan.forecast,
                    lens,
                    backend.cfg.context,
                )
                if plan.pack
                else order(forecast_rows, seed + 3000, plan.batch_size, plan.forecast)
            )
            if sum(len(batch) for batch in batches) < len(rows):
                raise ValueError("forecast curriculum would omit attempted edits")
    report = {
        "integration": integration,
        "exploratory": exploratory,
        "target_layout": stats["target_layout"],
        "seeds": {},
        "model": backend.cfg.model,
        "bank_rows": len(rows),
        "imitation_examples": len(verified),
    }
    for seed in plan.seeds:
        folder = root / str(seed)
        common = folder / "common.json"
        if not common.exists():
            phases = [("cpt", rows, 1), ("warmup", warmups(rows), 2)]
            if (folder / "warmup.json").exists():
                phases = phases[1:]
            resuming = any((folder / (phase + ".json")).exists() for phase, _, _ in phases)
            client = None if resuming else backend.new(seed, starting_state)
            for phase, curriculum, offset in phases:
                client, _ = _phase(
                    backend,
                    client,
                    curriculum,
                    seed + offset * 1000,
                    phase,
                    getattr(plan, phase),
                    folder,
                    plan,
                    prefix=prefix,
                )
            # All arms clone the exact adapter snapshot. Reset Adam for every arm.
            path = (
                client.save_state(f"{prefix}common-{seed}", ttl_seconds=backend.cfg.ttl)
                .result()
                .path
            )
            lock(common, {"state": path})
            del client
        parent = read(common)
        if not prefix and nonconfirmatory(parent):
            raise ValueError("exploratory shared checkpoint in confirmatory training")
        common_path = parent["state"]
        arms = report["seeds"][str(seed)] = {}
        for arm in plan.arms:
            d = folder / arm
            final = d / "frozen.json"
            if not final.exists():
                # Restore only the latest saved phase. Older Tinker URIs may have expired.
                mid_path = d / (arm + ".json")
                if (d / "sft.json").exists():
                    client = None
                    mid = read(mid_path)["updates"] if plan.forecast else []
                    if len(mid) != plan.forecast:
                        raise ValueError("incomplete forecast before imitation")
                else:
                    client = None if mid_path.exists() else backend.new(seed, common_path)
                    client, mid = _phase(
                        backend,
                        client,
                        forecast_rows,
                        seed + 3000,
                        arm,
                        plan.forecast,
                        d,
                        plan,
                        stats,
                        prefix=prefix,
                    )
                client, sft = _phase(
                    backend, client, verified, seed + 4000, "sft", plan.sft, d, plan, prefix=prefix
                )
                metrics = dict(
                    pre_online=True,
                    exploratory=exploratory,
                    shared=common_path,
                    batch_order=digest([entry["batch_sha256"] for entry in mid + sft]),
                    positions=sum(entry["positions"] for entry in mid + sft),
                    custom_forward=sum(entry["positions"] for entry in mid),
                    measured_seconds=sum(entry["elapsed_seconds"] for entry in mid + sft),
                )
                lock(final, dict(**metrics, **backend.save(client, f"{prefix}frozen-{arm}-{seed}")))
                del client
            arms[arm] = read(final)
            if arms[arm].get("exploratory", False) != exploratory or (
                not prefix and nonconfirmatory(arms[arm])
            ):
                raise ValueError("frozen state and experiment scope disagree")
        if (
            len({(r["positions"], r["custom_forward"], r["batch_order"]) for r in arms.values()})
            != 1
        ):
            raise RuntimeError("paired data or compute mismatch")
    report["usage"] = backend.totals()
    write(root / "training.json", report)
    return report
