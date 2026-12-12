"""Blind, single-submission repair of physically impaired MLP groups.

This trusted evaluator owns the clean reference and the working model. Its
student receives only a text observation of the current checkpoint.
"""

from contextlib import contextmanager
from random import Random
from time import monotonic

import torch

from .common import digest, seedof
from .environment import clean, submission
from .interface import Budget, Exceeded, Kernel, Store, down, scale
from .panels import evaluate
from .patches import InvalidPatch, prepare
from .rendering import ChatSubject, chat_case
from .scoring import score
from .subject import Subject
from .tasks import panel, panels, requests


@contextmanager
def _damaged(model, damage):
    """Make the damaged state the actual baseline of the standard validator."""
    originals, replacements, audit = prepare(model._weights, damage)
    try:
        with torch.no_grad():
            for name, value in replacements.items():
                model._weights[name].copy_(value)
        yield audit
    finally:
        with torch.no_grad():
            for name, value in originals.items():
                model._weights[name].copy_(value)


def _action(selected, multiplier):
    if not selected:
        return "keep()"
    terms = [
        f"scale({layer},units({start},{size}),{multiplier:g})" for layer, start, size in selected
    ]
    code = terms[0] if len(terms) == 1 else "combine(" + ",".join(terms) + ")"
    return "submit(" + code + ")"


def _measure(clean_run, damaged_run, repaired_run, status):
    reference, before = clean_run["hits"], damaged_run["hits"]
    after = repaired_run["hits"] if repaired_run else before
    decision = score(before, after, status=status)
    lost = [
        i
        for i, (a, b) in enumerate(zip(reference["target"], before["target"], strict=True))
        if a and not b
    ]
    recovered = [i for i in lost if after["target"][i]]
    clean_losses = {
        key: sum(c and not e for c, e in zip(reference[key], after[key], strict=True))
        for key in reference
    }
    verified = bool(
        status == "valid" and recovered and decision["accepted"] and not any(clean_losses.values())
    )
    return {
        "intact_correct": sum(reference["target"]),
        "damaged_correct": sum(before["target"]),
        "edited_correct": sum(after["target"]) if decision["valid"] else None,
        "lost": len(lost),
        "recovered": len(recovered),
        "lost_indices": lost,
        "recovered_indices": recovered,
        "clean_losses": clean_losses,
        "decision": decision,
        "verified_repair": verified,
    }


def _summary(attempts):
    lost = sum(x["lost"] for x in attempts)
    restored = sum(x["recovered"] for x in attempts)
    return {
        "attempts": len(attempts),
        "damaged": sum(x["injected"] for x in attempts),
        "eligible": sum(x["lost"] > 0 for x in attempts),
        "verified_repairs": sum(x["verified_repair"] for x in attempts),
        "kept_clean": sum(x["clean_keep"] for x in attempts),
        "invalid": sum(not x["decision"]["valid"] for x in attempts),
        "lost": lost,
        "recovered": restored,
        "recovery_rate": restored / lost if lost else None,
        "mean_gain_pp": sum(x["decision"]["score"] for x in attempts) / len(attempts),
        "seconds": sum(x["seconds"] for x in attempts),
    }


class Repair:
    """Controller-facing API. Supply the pinned subject or ChatSubject verifier."""

    def __init__(self, subject, seed=731, cases=64, controls=16, level="attenuation"):
        if level not in ("attenuation", "amplification", "composition", "mixed"):
            raise ValueError("unknown repair level")
        if type(seed) is not int or not all(
            type(v) is int and 0 < v <= 256 for v in (cases, controls)
        ):
            raise ValueError("use integer seed and panel sizes 1..256")
        self.seed = seed
        self.level = level
        self.sizes = (cases, controls, controls)
        self.reference = subject
        self.model = Subject(**subject.spec)
        self.chat = isinstance(subject, ChatSubject)
        self.working = ChatSubject(self.model) if self.chat else self.model
        self._profiles = {}
        self._dev = {}
        self._training = {}

    @torch.inference_mode()
    def _profile(self, split):
        """Rank candidate locations on separate calibration prompts, without reward labels."""
        if split in self._profiles:
            return self._profiles[split]
        calibration = requests(split, self.seed, 1, ("copy",))[0]
        prompts = panel(calibration, "discovery", 16)
        if self.chat:
            prompts = [chat_case(x) for x in prompts]
        layers = self.model.model.model.layers
        activity = {}
        handles = []

        def collect(i):
            def record(_, args):
                values = args[0][:, -1].float().abs().sum(0)
                activity[i] = activity.get(i, 0) + values

            return record

        try:
            for i, block in enumerate(layers):
                handles.append(block.mlp.down_proj.register_forward_pre_hook(collect(i)))
            self.model.margins(prompts)
        finally:
            for h in handles:
                h.remove()
        scores = []
        for i, block in enumerate(layers):
            w = block.mlp.down_proj.weight
            norms = w.float().norm(dim=0)
            # Interleaved 16-unit blocks permanently separate train/dev locations.
            eligible = torch.arange(w.shape[1], device=w.device) // 16 % 2 == int(split == "dev")
            power = (activity[i] * norms).cpu()
            scores.append((power, norms.cpu(), eligible.cpu()))
        self._profiles[split] = scores
        return scores

    def _pool(self, split, factor):
        rows = []
        for layer, (power, norms, eligible) in enumerate(self._profile(split)):
            for size in (16, 8, 4, 2, 1):
                groups = norms.numel() // size
                v = norms[: groups * size].reshape(groups, size)
                relative = v.norm(dim=1) * abs(1 - factor) / norms.norm()
                allowed = eligible[: groups * size].reshape(groups, size).all(1) & (
                    relative < 0.048
                )
                if int(allowed.sum()) < 4:
                    continue
                z = power[: groups * size].reshape(groups, size).sum(1)
                order = (z.masked_fill(~allowed, -1)).argsort(descending=True, stable=True)
                # Avoid showing decoys of a different size or location distribution.
                options = [(layer, int(j) * size, size) for j in order[:4]]
                rows.append((float(z[order[0]]), options))
                break
        if len(rows) < 2:
            raise ValueError("not enough legal groups on this subject")
        rows.sort(key=lambda row: -row[0])
        return [choices for _, choices in rows[:12]]

    def _plan(self, split, i):
        token = digest(["repair", self.seed, split, self.level, i])[:20]
        rng = Random(seedof(token))
        kind = self.level
        if kind == "mixed":
            kind = ("attenuation", "amplification", "composition")[i % 3]
        # Clean controls are interspersed with the exact same observation format.
        pristine = i % 5 == 4
        factor = 2.0 if kind == "amplification" else 0.25
        pool = self._pool(split, factor)
        first = i % len(pool)
        indices = [first]
        if kind == "composition":
            indices.append((first + rng.randrange(1, len(pool))) % len(pool))
        selected, groups = [], []
        for j in indices:
            choices = list(pool[j])
            # Give priority to groups that are active on calibration prompts.
            hidden = choices[(i // len(pool)) % len(choices)]
            if not pristine:
                selected.append(hidden)
            rng.shuffle(choices)
            groups.append(choices)
        damage = [
            scale(layer, list(range(start, start + n)), factor)[0] for layer, start, n in selected
        ]
        return {
            "id": token,
            "split": split,
            "index": i,
            "kind": kind,
            "groups": groups,
            "damage": damage,
            "teacher": _action(selected, 1 / factor),
        }

    def _observe(self, plan, budget):
        """Read current weights only. No access to the generating operation or its labels."""
        store = Store(self.model, budget)
        lines = [
            "One-turn blind repair. Recover exact copying while keeping other answers intact.",
            "Each table shows four groups of MLP output columns from the current checkpoint.",
            "Within a table a group may be unusually weak or strong. The others have normal scale.",
            "Repair a weak group with multiplier 4, a strong group with multiplier 0.5.",
            "If all groups look normal, answer keep(). Use current group norms only.",
            "Return submit(scale(layer,units(start,count),multiplier)) with the displayed integers.",
            "For two affected tables submit(combine(scale(...),scale(...))). No prose or trial.",
        ]
        for table in plan["groups"]:
            location, _, size = table[0]
            height = store.shapes[down(location)][0]
            lines.append(f"Layer {location}, count {size}. Start and current group norm")
            for layer, start, width in table:
                summary = store.summary(down(layer), 0, height, start, start + width)
                lines.append(f"{start}  {summary['norm']:.5g}")
        return "\n".join(lines)

    def _verify(self, plan, action, expected_text=None):
        start = monotonic()
        request = requests(plan["split"], self.seed, plan["index"] + 1, ("copy",))[-1]
        group = panels(request, "reward" if plan["split"] == "train" else "hidden", self.sizes)
        intact = evaluate(self.reference, group)
        budget = Budget()
        with _damaged(self.model, plan["damage"]) as damage_audit:
            text = self._observe(plan, budget)
            if expected_text is not None and expected_text != text:
                raise RuntimeError("blind observation changed before grading")
            damaged = evaluate(self.working, group) if plan["damage"] else intact
            repaired = error = audit = None
            try:
                if not isinstance(action, str) or len(action) > 8192:
                    raise ValueError("expected one bounded program")
                _, code = submission(clean(action))
                budget.reply(len(text.encode()), len(action.encode()))
                patch = Kernel(Store(self.model, budget), static=True).run(code)
                budget.trial()
                audit = self.model.validate(patch)
                status = "valid" if patch else "keep"
            except (
                InvalidPatch,
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                ArithmeticError,
                SyntaxError,
                RecursionError,
                Exceeded,
            ) as exc:
                status, error = "invalid", str(exc)[:200]
            meter = budget.submit()
            if status == "valid":
                repaired = evaluate(self.working, group, patch)
        values = _measure(intact, damaged, repaired, status)
        clean_keep = not plan["damage"] and status == "keep"
        record = {
            "id": plan["id"],
            "split": plan["split"],
            "kind": plan["kind"],
            "injected": bool(plan["damage"]),
            "damage_audit": damage_audit,
            "repair_audit": audit,
            "error": error,
            "action": action,
            "clean_keep": clean_keep,
            "meter": meter,
            "panel_hash": intact["panel_hash"],
            "seconds": monotonic() - start,
            **values,
        }
        return text, record

    @staticmethod
    def _count(count):
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError("use 1..256 repair draws")

    def collect(self, count=16):
        """Training only. Every draw is retained, only verified examples enter SFT."""
        self._count(count)
        rows, attempts = [], []
        for i in range(count):
            if i not in self._training:
                plan = self._plan("train", i)
                self._training[i] = self._verify(plan, plan["teacher"])
            text, record = self._training[i]
            attempts.append(record)
            if record["verified_repair"] or record["clean_keep"]:
                rows.append(
                    {
                        "request_id": record["id"],
                        "split": "train",
                        "text": text,
                        "action": record["action"],
                        "accepted": True,
                    }
                )
        return {"rows": rows, "attempts": attempts, "summary": _summary(attempts)}

    def prompts(self, count=8):
        """No reference weights, chosen damage or outcome can enter this return value."""
        self._count(count)
        items = []
        self._dev = {}
        for i in range(count):
            plan = self._plan("dev", i)
            with _damaged(self.model, plan["damage"]):
                text = self._observe(plan, Budget())
            self._dev[plan["id"]] = (plan, text)
            items.append({"id": plan["id"], "text": text})
        return items

    def evaluate(self, samples):
        by_id = {x["id"]: x.get("action", "") for x in samples}
        if not self._dev or len(samples) != len(by_id) or set(by_id) != set(self._dev):
            raise ValueError("one sample per blinded development item required")
        attempts = []
        for token, (plan, text) in self._dev.items():
            _, record = self._verify(plan, by_id[token], text)
            attempts.append(record)
        return {"attempts": attempts, "summary": _summary(attempts)}


def norm_baseline(prompts):
    """A deliberately simple fixed control, using the same public rounded observations."""
    import re
    from statistics import median

    result = []
    for prompt in prompts:
        rows = prompt["text"].splitlines()
        terms = []
        for i, header in enumerate(rows):
            match = re.fullmatch(r"Layer (\d+), count (\d+)\. Start and current group norm", header)
            if match is None:
                continue
            layer, size = map(int, match.groups())
            current = [
                (int(start), float(norm))
                for start, norm in (r.split() for r in rows[i + 1 : i + 5])
            ]
            center = median(x[1] for x in current)
            lo, hi = (f(current, key=lambda x: x[1]) for f in (min, max))
            if lo[1] < 0.5 * center:
                terms.append(f"scale({layer},units({lo[0]},{size}),4)")
            elif hi[1] > 1.5 * center:
                terms.append(f"scale({layer},units({hi[0]},{size}),0.5)")
        if not terms:
            action = "keep()"
        elif len(terms) == 1:
            action = f"submit({terms[0]})"
        else:
            action = "submit(combine(" + ",".join(terms) + "))"
        result.append({"id": prompt["id"], "action": action})
    return result
