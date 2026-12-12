"""Shared, strictly pre-online training and audit trail for programmer comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch.nn import functional as F

from .reader import ROLES, TML, Reader, ReaderConfig

PRIMARY = ("direct", "effects", "endpoints")
ARMS = PRIMARY + ("effects_only", "masked", "next", "mixture", "skip")


@dataclass(frozen=True)
class TrainConfig(ReaderConfig):
    seeds: tuple[int, ...] = (0, 1, 2)
    arms: tuple[str, ...] = PRIMARY
    warmup_steps: int = 50
    intermediate_steps: int = 1000
    supervised_steps: int = 250
    accumulation: int = 4
    pack: bool = False
    lr: float = 3e-4
    mask_rate: float = 0.1
    save_every: int = 50

    def __post_init__(self):
        super().__post_init__()
        if not self.seeds or not self.arms or not set(self.arms).issubset(ARMS):
            raise ValueError("check seeds and objective names")
        if len(set(self.arms)) != len(self.arms) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate arm or seed")
        if min(self.warmup_steps, self.intermediate_steps, self.supervised_steps) < 0:
            raise ValueError("negative step count")
        if min(self.save_every, self.accumulation, self.lr) <= 0 or not 0 <= self.mask_rate <= 1:
            raise ValueError("invalid hyperparameters")
        if self.system == "tools" and set(self.arms).intersection({"masked", "next", "mixture"}):
            raise ValueError("weight reconstruction requires numerical tokens")


def effect_targets(values):
    if len(values) == 2:
        m, edited = values
        return m, edited - m
    if len(values) == 5:
        m, a, b, j, c = values
        return m, a - m, b - m, a - j - m + b, a - c
    raise ValueError("endpoints must be [m,edited] or [m,a,b,j,c]")


def apply_bank_design(row, design):
    """Fill missing legacy metadata from the surrounding collection design."""
    if design.get("exploratory"):
        row.setdefault("exploratory", True)
    if row.get("exploratory", False) != design.get("exploratory", False):
        raise ValueError("exploratory marker disagrees with the locked bank design")
    if sizes := design.get("sizes", {}).get("margin"):
        counts = sizes[::2]
        if row.setdefault("margin_counts", counts) != counts:
            raise ValueError("margin counts disagree with the locked bank design")


def _margin_counts(row):
    """Banks store target cases first, then protected cases, without their prompts."""
    n = len(row.get("endpoints", ()))
    if "margin_counts" in row:
        counts = row["margin_counts"]
    elif "trial" in row and row.get("source") in ("random", "guided", "keep"):
        # Banks collected before the counts were recorded used exactly two layouts.
        if n not in (0, 4, 12):
            raise ValueError("unknown legacy bank margin layout")
        counts = (2, 2) if n == 4 else (8, 4)
    else:
        return None
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != 2
        or any(type(i) is not int or i < 1 for i in counts)
        or n not in (0, sum(counts))
    ):
        raise ValueError("expected target and protected margin counts in panel order")
    return counts


def target_layout(rows):
    grouped = {_margin_counts(r) is not None for r in rows}
    if len(grouped) > 1:
        raise ValueError("cannot mix bank skill means and explicit example slots")
    return "skill_means_v1" if any(grouped) else "explicit_slots"


def label_tensor(row, effects, slots):
    """Average measured channels within each skill when case prompts are absent."""
    result = torch.zeros((slots, 5), dtype=torch.float64)
    valid = torch.zeros((slots, 5), dtype=torch.bool)
    raw = row.get("endpoints", ())
    counts = _margin_counts(row)
    groups = (raw[: counts[0]], raw[counts[0] :]) if counts else ([v] for v in raw)
    for i, group in enumerate(groups):
        if i >= slots:
            raise ValueError("increase max_targets")
        observations = [v for v in group if v]
        if not observations:
            continue
        if len({len(v) for v in observations}) != 1 or len(observations[0]) not in (2, 5):
            raise ValueError("expected one consistent endpoint layout per skill")
        vectors = [effect_targets(v) for v in observations] if effects else observations
        means = [math.fsum(col) / len(vectors) for col in zip(*vectors, strict=True)]
        result[i, : len(means)] = torch.tensor(means, dtype=torch.float64)
        valid[i, : len(means)] = True
    if not result.isfinite().all():
        raise ValueError("nonfinite execution labels")
    return result, valid


def training_stats(rows, slots):
    """Estimate each slot/column separately, excluding unmeasured outcomes."""
    y = torch.tensor([r["score"] for r in rows], dtype=torch.float64)
    if not y.isfinite().all():
        raise ValueError("every attempted edit, including failures, needs a finite score")
    result = {"score": (float(y.mean()), float(y.std(correction=0)) or 1.0)}
    for effects in (True, False):
        count, sums, squares = torch.zeros((3, slots, 5), dtype=torch.float64)
        for row in rows:
            x, valid = label_tensor(row, effects, slots)
            count += valid
            sums += x
            squares += x.square()
        mean = sums / count.clamp_min(1)
        std = (squares / count.clamp_min(1) - mean.square()).clamp_min(0).sqrt()
        result["effects" if effects else "endpoints"] = (
            mean.float(),
            torch.where(std > 1e-7, std, 1).float(),
        )
    return result


def _slot_losses(model, item, output):
    """Link, locate, recover masked slices, and predict the next legal slice."""
    t = item.tokens
    z = output.slots
    if not len(t):
        # Text-only systems can learn on text actions, never the raw arrays.
        return (output.direct * 0,) * 4
    device = z.device
    metadata = t.metadata.to(device)
    where = model.heads["locate"](z)
    locate = F.cross_entropy(where[:, : len(ROLES)], t.role.to(device)) + F.mse_loss(
        where[:, -2:], metadata[:, 3:]
    )
    # Query a down slot for a preceding gate/up slot or vice versa.
    q = F.normalize(model.heads["link"](z), dim=-1)
    sim = q @ F.normalize(z, dim=-1).T * 5
    candidates = torch.ones_like(sim, dtype=torch.bool).tril(-1)
    same = (t.link[:, None] == t.link[None]).to(device) & candidates
    eligible = same.any(-1)
    link = (
        F.cross_entropy(
            sim[eligible].masked_fill(~candidates[eligible], -1e4),
            same[eligible].float() / same[eligible].sum(-1, keepdim=True),
        )
        if eligible.any()
        else sim.sum() * 0
    )
    target = torch.cat((t.direction.to(device), metadata[:, :2]), -1)
    valid = F.pad(t.valid.to(device), (0, 2), value=True)
    # Padding is never a reconstruction or prediction target.
    copy_err = (model.heads["reconstruct"](z) - target).square()
    copy = copy_err[valid].mean()
    masked = valid & t.masked.to(device)[:, None]
    reconstruct = (copy_err * masked).sum() / masked.sum().clamp_min(1)
    # Include prediction of the first patch from the conditioning prompt.
    before = output.states[item.start - 1 : item.start + len(t) - 1].float()
    nxt = (model.heads["next"](before) - target).square()[valid].mean()
    return locate + link + copy, reconstruct, nxt, copy


def objective(model, item, row, stats, stage):
    result = model(item)
    if stage == "supervised":
        loss = model.action_loss(item, result)
        if row.get("coefficient") is not None and model.cfg.system != "tools":
            loss = loss + (result.coefficient - float(row["coefficient"])).square()
        return loss
    if stage == "warmup":
        if model.cfg.system == "tools":
            return model.action_loss(item, result)
        return _slot_losses(model, item, result)[0]
    mean, scale = stats["score"]
    direct = (result.direct - (float(row["score"]) - mean) / scale).square()
    key = "endpoints" if stage == "endpoints" else "effects"
    offset, sd = stats[key]
    x, valid = label_tensor(row, key == "effects", model.cfg.max_targets)
    y = ((x.float() - offset) / sd).to(result.margins.device)
    mask = valid.to(y.device)
    # Identical heads and graph for all three primary arms. An explicit
    # zero weight keeps auxiliary gradients out of the direct-only fit.
    error = (result.margins - y).square()
    auxiliary = (error * mask).sum() / mask.sum().clamp_min(1)
    if stage in PRIMARY:
        return direct + float(stage != "direct") * auxiliary
    if stage == "effects_only":
        return auxiliary
    _, masked, nxt, _ = _slot_losses(model, item, result)
    return {"masked": masked, "next": nxt, "mixture": direct + (masked + nxt + auxiliary) / 3}[
        stage
    ]


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def save_state(path, model, optimizer=None, **metadata):
    """Portable adapter-only state. The backbone is reloaded from its own source."""
    cfg = {f.name: getattr(model.cfg, f.name) for f in fields(ReaderConfig)}
    cfg["passes"] = model.passes
    if model.kind != "tiny":
        cfg["revision"] = getattr(model.lm.config, "_commit_hash", None) or cfg["revision"]
    payload = {
        "config": cfg,
        "state": {k: p.detach().cpu() for k, p in trainable(model).items()},
        "score_scale": model.score_scale,
        **metadata,
    }
    if optimizer:
        payload["optimizer"] = optimizer.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore(model, state):
    named = trainable(model)
    if state["state"].keys() != named.keys():
        raise ValueError("incompatible adapter keys")
    with torch.no_grad():
        for name, param in named.items():
            param.copy_(state["state"][name])
    model.score_scale = state["score_scale"]


def load_reader(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Reader(ReaderConfig(**{**state["config"], "device": device}))
    restore(model, state)
    return model.eval()


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    elif torch.device(device).type == "mps":
        torch.mps.synchronize()


def _choice_probes():
    # Fixed, disposable retention checks. No benchmark questions.
    return {
        "code": [
            ("Python value of 9 // 2?", "4", "5"),
            ("Python value of len([3, 1])?", "2", "1"),
            ("Which Python keyword defines a function?", "def", "let"),
            ("Python value of 'abc'[0]?", "a", "c"),
        ],
        "reasoning": [
            ("Which number is prime?", "7", "8"),
            ("Which is larger?", "6", "2"),
            ("3 bags of 4, total?", "12", "14"),
            ("Next after Jan, Feb?", "Mar", "Jun"),
        ],
    }


@torch.no_grad()
def retention(model, probes=None):
    model.eval()

    def likelihood(prompt, answer):
        item = model.encode({"text": prompt, "action": answer})
        return float(model.action_loss(item, model(item)))

    result = {}
    for name, items in (probes or _choice_probes()).items():
        gaps = [likelihood(q, wrong) - likelihood(q, correct) for q, correct, wrong in items]
        result[name] = {
            "accuracy": sum(v > 0 for v in gaps) / len(gaps),
            "mean_nll_gap": sum(gaps) / len(gaps),
            "count": len(gaps),
        }
    return result


def _training_order(data, seed, steps, cfg, model):
    """Cycle shuffled epochs. A pack is a sequence budget of isolated examples.

    Independent forwards within each pack prevent cross-history attention.
    """
    rng = random.Random(seed)
    order = []
    index = 0
    packs = []
    cache = {}
    for _ in range(steps * cfg.accumulation):
        batch = []
        positions = 0
        while True:
            if index >= len(order):
                order = list(range(len(data)))
                rng.shuffle(order)
                index = 0
            i = order[index]
            if i not in cache:
                cache[i] = len(model.encode(data[i]))
            if positions + cache[i] > cfg.context:
                break
            batch.append(i)
            positions += cache[i]
            index += 1
            if not cfg.pack:
                break
        packs.append(batch)
    return packs


def _phase(model, cfg, stats, data, seed, stage, steps, path, run_id):
    if steps and not data:
        raise ValueError(f"empty training data for {stage}")
    opt = torch.optim.AdamW(trainable(model).values(), lr=cfg.lr, weight_decay=0.0)
    first = positions = observed = 0
    duration = total_loss = 0.0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["run_id"] != run_id or state["stage"] != stage:
            raise ValueError(f"checkpoint mismatch at {path}, use a fresh run directory")
        restore(model, state)
        opt.load_state_dict(state["optimizer"])
        first = state["step"]
        positions, observed = state["positions"], state["observed"]
        duration, total_loss = state["seconds"], state["total_loss"]
    packs = _training_order(data, seed, steps, cfg, model) if steps > first else []
    model.train()
    for step in range(first, steps):
        torch.manual_seed(seed + step)
        rng = random.Random(seed + step)
        synchronize(cfg.device)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        batch = [
            i
            for pack in packs[step * cfg.accumulation : (step + 1) * cfg.accumulation]
            for i in pack
        ]
        for idx in batch:
            row = data[idx]
            rate = 0.0 if stage == "warmup" else cfg.mask_rate
            item = model.encode(row, rng=rng, mask_rate=rate, shuffle=stage in ("next", "mixture"))
            if stage in ("masked", "mixture") and len(item.tokens) and not item.tokens.masked.any():
                item.tokens.masked[rng.randrange(len(item.tokens))] = True
            loss = objective(model, item, row, stats, stage)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite {stage} loss")
            (loss / len(batch)).backward()
            total_loss += float(loss.detach())
            observed += 1
            positions += len(item)
        torch.nn.utils.clip_grad_norm_(trainable(model).values(), 1.0, error_if_nonfinite=True)
        opt.step()
        synchronize(cfg.device)
        duration += time.perf_counter() - start
        if (step + 1) % cfg.save_every == 0 or step + 1 == steps:
            save_state(
                path,
                model,
                opt,
                step=step + 1,
                positions=positions,
                observed=observed,
                run_id=run_id,
                stage=stage,
                seconds=duration,
                total_loss=total_loss,
            )
    return {
        "steps": steps,
        "positions": positions,
        "examples": observed,
        "seconds": duration,
        "mean_loss": total_loss / observed if observed else None,
        "tokens_per_second": positions / duration if duration else None,
    }


def _digest(rows, cfg=None):
    h = hashlib.sha256()
    for row in ([asdict(cfg)] if cfg else []) + list(rows):
        h.update(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def fit(rows, out_dir, cfg: TrainConfig, *, probes=None, smoke=False, exploratory=False):
    """Clone exactly one warmed state per seed, then replay a fixed curriculum."""
    rows = list(rows)
    if not rows or any(r.get("split", "train") not in ("train", "training") for r in rows):
        raise ValueError("training rows only")
    marked = any(r.get("exploratory") for r in rows)
    if marked and not (exploratory or (smoke and cfg.backbone == "tiny" and len(cfg.seeds) == 1)):
        raise ValueError("exploratory banks require --exploratory or a local smoke test")
    exploratory = exploratory or marked
    if any(not isinstance(r["action"], str) or not r["action"] for r in rows):
        raise ValueError("serialize each action or failed attempt")
    accepted = [r for r in rows if r["accepted"]]
    if cfg.supervised_steps and not accepted:
        raise ValueError("imitation needs at least one accepted action, including KEEP")
    stats = training_stats(rows, cfg.max_targets)
    root = Path(out_dir).resolve()
    root.mkdir(exist_ok=True, parents=True)
    layout = target_layout(rows)
    scope = {"layout": layout, "smoke": smoke}
    if exploratory:
        scope["exploratory"] = True
    run_id = _digest([scope, *rows], cfg)
    report = {
        "config": asdict(cfg),
        "target_layout": layout,
        "exploratory": exploratory,
        "smoke": smoke,
        "run_id": run_id,
        "bank_sha256": _digest(rows),
        "requests": len({r["request_id"] for r in rows}),
        "attempts": len(rows),
        "imitation_rows": len(accepted),
        "by_seed": {},
        "checkpoints": {a: {} for a in cfg.arms},
    }
    for seed in cfg.seeds:
        torch.manual_seed(seed)
        model = Reader(cfg)
        model.score_scale = stats["score"]
        d = root / f"seed-{seed}"
        log = {"unadapted": retention(model, probes), "arms": {}, "actual_passes": model.passes}
        report["by_seed"][str(seed)] = log
        log["warmup"] = _phase(
            model,
            cfg,
            stats,
            accepted if cfg.system == "tools" else rows,
            seed,
            "warmup",
            cfg.warmup_steps,
            d / "warm.resume.pt",
            run_id,
        )
        log["after_warmup"] = retention(model, probes)
        shared = {k: v.detach().clone().cpu() for k, v in trainable(model).items()}
        for arm in cfg.arms:
            restore(model, {"state": shared, "score_scale": stats["score"]})
            info = log["arms"][arm] = {}
            info["intermediate"] = _phase(
                model,
                cfg,
                stats,
                rows,
                seed + 10000,
                arm,
                0 if arm == "skip" else cfg.intermediate_steps,
                d / f"{arm}.resume.pt",
                run_id,
            )
            info["after_intermediate"] = retention(model, probes)
            info["supervised"] = _phase(
                model,
                cfg,
                stats,
                accepted,
                seed + 20000,
                "supervised",
                cfg.supervised_steps,
                d / f"{arm}.sft.resume.pt",
                run_id,
            )
            info["after_supervised"] = retention(model, probes)
            path = d / f"{arm}.frozen.pt"
            save_state(
                path,
                model,
                arm=arm,
                seed=seed,
                run_id=run_id,
                phase="exploratory" if exploratory else "pre_online",
                exploratory=exploratory,
                stats=stats,
            )
            report["checkpoints"][arm][str(seed)] = str(path)
        for phase in ("intermediate", "supervised"):
            counts = [log["arms"][a][phase]["positions"] for a in PRIMARY if a in cfg.arms]
            if len(set(counts)) > 1:
                raise RuntimeError("token mismatch across primary arms")
        del model
        (root / "training.json").write_text(json.dumps(report, indent=2))
    return report


def _episode_batch(model, rollout, step, count, seed):
    model.eval()
    with torch.no_grad():
        attempts = [rollout(model, step, i, seed + step * count + i) for i in range(count)]
    if len({r["request_id"] for r in attempts}) != 1:
        raise ValueError("advantages require a common request")
    for r in attempts:
        if (
            r["split"] != "train"
            or not math.isfinite(r["score"])
            or r["executions"] < 1
            or len(r["turns"]) < 2
        ):
            raise ValueError("expected verified multi-step training episode")
    return attempts


def _policy_loss(model, turn):
    temperature = turn.get("temperature", 1.0)
    if temperature <= 0:
        raise ValueError("sampling needs positive temperature")
    if "candidates" in turn:
        # Same normalized direct scores and temperature as Reader.sample.
        items = [model.encode(row) for row in turn["candidates"]]
        scores = torch.stack([model(item).direct for item in items])
        if not 0 <= turn["index"] < len(items):
            raise ValueError("invalid action index")
        nll = -(scores / temperature).log_softmax(0)[turn["index"]]
        return nll, sum(map(len, items)), sum(len(x) ** 2 for x in items)
    item = model.encode(turn)
    if "action_ids" in turn:
        # Supply exact token IDs, including EOS only if it was sampled.
        item.action = turn["action_ids"]
    if not item.action or len(item) > model.cfg.context:
        raise ValueError("invalid sampled action length")
    z = model(item).states[len(item.ids) - 1 : -1]
    tokens = torch.tensor(item.action, device=z.device)
    loss = F.cross_entropy(model.logits(z) / temperature, tokens, reduction="sum")
    return loss, len(item), len(item) ** 2


def _matched(records, keys):
    return all(max(v) <= 1.05 * min(v) for v in ([r[k] for r in records] for k in keys))


def online_compare(
    checkpoint, rollout, evaluate, out_dir, *, updates, group_size=4, device="cpu", lr=1e-4, seed=0
):
    """Paired on-policy training. The rollout callback owns subject executions.

    Each step draws a group on a common request. Policy gradient uses centered
    returns. The control imitates only successful trajectories, computing zero-
    weighted gradients on failures so both arms perform equal training work.
    """
    if updates < 1 or group_size < 2:
        raise ValueError("insufficient online budget")
    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if meta.get("phase") != "pre_online":
        raise ValueError("start from a frozen, development-selected pre-online checkpoint")
    del meta
    path = Path(out_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    model = load_reader(checkpoint, device)
    pilot = _episode_batch(model, rollout, -1, group_size, seed + group_size + 1000000)
    del model
    scores = [x["score"] for x in pilot]
    report = {
        "pilot_scores": scores,
        "pilot_executions": sum(x["executions"] for x in pilot),
        "eligible": min(scores) <= 0 < max(scores),
        "branches": {},
    }
    if report["eligible"]:
        for branch in ("policy_gradient", "success_imitation"):
            model = load_reader(checkpoint, device)
            opt = torch.optim.AdamW(trainable(model).values(), lr=lr, weight_decay=0.0)
            log = {
                "positions": 0,
                "attention_pairs": 0,
                "executions": 0,
                "updates": updates,
                "training_scores": [],
                "requests": [],
            }
            for step in range(updates):
                attempts = _episode_batch(model, rollout, step, group_size, seed)
                scores = [r["score"] for r in attempts]
                log["training_scores"].append(scores)
                log["requests"].append(attempts[0]["request_id"])
                opt.zero_grad(set_to_none=True)
                # Keep evaluation mode to preserve the exact sampling distribution.
                for r in attempts:
                    weight = (
                        (r["score"] - sum(scores) / group_size) / 100.0
                        if branch == "policy_gradient"
                        else float(r["score"] > 0)
                    )
                    for turn in r["turns"]:
                        nll, positions, pairs = _policy_loss(model, turn)
                        (weight * nll / group_size).backward()
                        log["positions"] += positions
                        log["attention_pairs"] += pairs
                    log["executions"] += r["executions"]
                torch.nn.utils.clip_grad_norm_(
                    trainable(model).values(), 1.0, error_if_nonfinite=True
                )
                if branch == "policy_gradient" or max(scores) > 0:
                    opt.step()
                if (step + 1) % 50 == 0:
                    save_state(
                        path / f"{branch}.resume.pt",
                        model,
                        opt,
                        phase=branch,
                        step=step + 1,
                        history=log,
                    )
            output = path / f"{branch}.pt"
            save_state(output, model, phase=branch)
            log["checkpoint"] = str(output)
            with torch.no_grad():
                log["evaluation"] = evaluate(model.eval())
            if log["evaluation"]["split"] != "test":
                raise ValueError("evaluate online branches on fresh test cases")
            report["branches"][branch] = log
            del model, opt, nll
        a, b = report["branches"].values()
        report["matched"] = (
            a["executions"] == b["executions"]
            and a["requests"] == b["requests"]
            and _matched([a, b], ("positions", "attention_pairs"))
        )
    (path / "online.json").write_text(json.dumps(report, indent=2))
    return report


def compare_passes(checkpoint, rows, *, device="cpu", updates=37, lr=3e-4, seed=0):
    """Three versus five passes on cloned weights, then equal active-parameter work.

    The second run matches an active-parameter-token proxy. Observed timings are
    reported independently. Training rows and development rows must be separate.
    """
    rows = list(rows)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    if not train or not dev or len(train) + len(dev) != len(rows) or updates < 1:
        raise ValueError("provide training and development rows only")
    if {r["request_id"] for r in train} & {r["request_id"] for r in dev}:
        raise ValueError("overlapping requests")

    def mse(reader):
        pred = reader.predict(dev)
        return sum((r["score"] - p["score"]) ** 2 for r, p in zip(dev, pred)) / len(dev)

    report = {}
    for passes in (3, 5):
        model = load_reader(checkpoint, device)
        model.set_passes(passes)
        per_token = {3: 5.4, 5: 7.4}[passes] if model.kind == "tml" else passes
        result = {"same_weights_dev_mse": mse(model)}
        data = list(train)
        random.Random(seed).shuffle(data)
        opt = torch.optim.AdamW(trainable(model).values(), lr=lr, weight_decay=0.0)
        stats = training_stats(train, model.cfg.max_targets)
        stats["score"] = model.score_scale
        model.train()
        used = 0.0
        synchronize(device)
        start = time.perf_counter()
        i = 0
        while i < updates:
            row = data[i % len(data)]
            item = model.encode(row)
            cost = per_token * len(item)
            if passes == 5 and used + cost / 2 > report["3"]["work"]:
                break
            opt.zero_grad(set_to_none=True)
            objective(model, item, row, stats, "direct").backward()
            torch.nn.utils.clip_grad_norm_(trainable(model).values(), 1.0, error_if_nonfinite=True)
            opt.step()
            i += 1
            used += cost
        synchronize(device)
        result.update(
            seconds=time.perf_counter() - start, updates=i, work=used, retrained_dev_mse=mse(model)
        )
        report[str(passes)] = result
        del model, opt
    report["matched_work"] = _matched(list(report.values()), ("work",))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, help="JSON TrainConfig")
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--exploratory",
        action="store_true",
        help="allow exploratory banks and exclude the resulting fit from confirmation",
    )
    args = p.parse_args()
    if args.config and args.smoke:
        p.error("choose a config or --smoke")
    if args.smoke:
        torch.set_num_threads(1)
        cfg = TrainConfig(
            seeds=(0,), warmup_steps=3, intermediate_steps=5, supervised_steps=3, accumulation=1
        )
    elif args.config:
        cfg = TrainConfig(**json.loads(args.config.read_text()))
    else:
        cfg = TrainConfig(backbone=TML, device="cuda", pack=True)
    rows = [json.loads(line) for line in args.bank.read_text().splitlines() if line.strip()]
    design_path = args.bank.with_name("design.json")
    if args.bank.name == "bank.jsonl" and design_path.is_file():
        design = json.loads(design_path.read_text())
        for row in rows:
            apply_bank_design(row, design)
    run = fit(rows, args.out, cfg, smoke=args.smoke, exploratory=args.exploratory)
    print(json.dumps(run["checkpoints"], indent=2))


if __name__ == "__main__":
    main()
