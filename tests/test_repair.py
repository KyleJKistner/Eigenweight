"""Tests for the sealed damage and repair exercise. No credentials or GPUs."""

from contextlib import nullcontext

import pytest
import torch

from wsp.interface import down, scale
from wsp.patches import InvalidPatch
from wsp.rendering import ChatSubject
from wsp.repair import Repair, _damaged, _measure
from wsp.subject import Subject


@pytest.fixture(scope="module")
def ref():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject(max_new_tokens=1, batch_size=16)
    finally:
        torch.set_num_threads(old)


def test_validator_starts_at_the_damaged_checkpoint(ref):
    original = ref.tensor(down(0))
    norms = original.norm(dim=0) / original.norm()
    col = int(((norms > 0.03) & (norms < 0.047)).nonzero()[0])
    corrupt = scale(0, [col], 0.25)
    amplification = scale(0, [col], 8)
    # This edit would pass if validation erroneously used the clean base.
    ref.validate(corrupt + amplification)
    with _damaged(ref, corrupt):
        assert torch.equal(ref.tensor(down(0))[:, col], original[:, col] * 0.25)
        with pytest.raises(InvalidPatch):
            ref.validate(amplification)
        with ref.applied(scale(0, [col], 4)):
            assert torch.equal(ref.tensor(down(0)), original)
        assert torch.equal(ref.tensor(down(0))[:, col], original[:, col] * 0.25)
    assert torch.equal(ref.tensor(down(0)), original)


@pytest.mark.parametrize("level", ["attenuation", "amplification", "composition", "mixed"])
def test_blind_separation_and_failed_arms(ref, level):
    repair = Repair(ChatSubject(ref), seed=611, cases=2, controls=1, level=level)
    messages = repair.prompts(5)
    assert all(set(p) == {"id", "text"} for p in messages)
    original = ref.tensor(down(2))
    for i, p in enumerate(messages):
        assert p["id"] not in p["text"]
        a, b = repair._plan("train", i), repair._plan("dev", i)
        train = {
            (name, u) for t in a["groups"] for name, start, n in t for u in range(start, start + n)
        }
        dev = {
            (name, u) for t in b["groups"] for name, start, n in t for u in range(start, start + n)
        }
        assert train.isdisjoint(dev)
        assert b["id"] == p["id"]
        assert b["teacher"] not in p["text"] or b["teacher"] == "keep()"
    samples = [
        {"id": item["id"], "action": "" if i == 0 else "keep()"} for i, item in enumerate(messages)
    ]
    with pytest.raises(ValueError, match="blinded"):
        repair.evaluate(samples[:-1])
    result = repair.evaluate(samples)
    assert result["summary"]["invalid"] == 1
    assert result["summary"]["kept_clean"] == 1
    assert result["summary"]["verified_repairs"] == 0
    assert torch.equal(repair.model.tensor(down(2)), original)
    assert torch.equal(ref.tensor(down(2)), original)


def test_no_credit_for_fixing_different_items_or_losing_guards():
    def run(target, guard=True):
        return {"hits": {"target": target, "ordinary": [True], "protected": [guard]}}

    clean, bad = run([True, False]), run([False, False])
    wrong = _measure(clean, bad, run([False, True]), "valid")
    assert wrong["decision"]["score"] == 50 and not wrong["verified_repair"]
    assert not _measure(clean, bad, run([True, False], False), "valid")["verified_repair"]
    assert _measure(clean, bad, clean, "valid")["verified_repair"]
    assert not _measure(clean, clean, clean, "valid")["verified_repair"]


def test_real_validator_and_blind_student_with_controlled_output(ref, monkeypatch):
    # A test double supplies correct tokens exactly when the physical matrices
    # match the clean reference. No answer key is passed to the program.
    repair = Repair(ref, seed=731, cases=4, controls=2, level="mixed")
    stock = {name: ref.tensor(name) for name in ref.shapes() if ".down_proj." in name}

    def output(self, cases, patch=None):
        with self.applied(patch) if patch else nullcontext():
            intact = all(torch.equal(self.tensor(k), v) for k, v in stock.items())
            return [case.answer if intact else "" for case in cases]

    monkeypatch.setattr(Subject, "generate", output)
    result = repair.collect(5)
    assert result == repair.collect(5)
    assert result["summary"]["verified_repairs"] == 4
    assert result["summary"]["kept_clean"] == 1
    assert result["summary"]["recovered"] == result["summary"]["lost"] == 16
    assert len(result["rows"]) == 5
    for r, attempt in zip(result["rows"], result["attempts"], strict=True):
        assert r["split"] == "train" and r["accepted"] and r["action"] == attempt["action"]
        assert set(r) == {"request_id", "split", "text", "action", "accepted"}
        assert attempt["meter"]["trials"] == 1 and attempt["meter"]["submitted"]
        assert all(info["relative_norm"] < 0.05 for info in attempt["repair_audit"].values())
    messages = repair.prompts(5)
    samples = [
        {"id": x["id"], "action": repair._plan("dev", i)["teacher"]} for i, x in enumerate(messages)
    ]
    result2 = repair.evaluate(samples)
    assert result2["summary"]["verified_repairs"] == 4
    assert not (
        {a["panel_hash"] for a in result["attempts"]}
        & {a["panel_hash"] for a in result2["attempts"]}
    )
    assert "rows" not in result2


def test_blind_norm_control_reads_only_current_table():
    from wsp.repair import norm_baseline

    header = "Layer 8, count 8. Start and current group norm\n"

    def item(i, level):
        return {
            "id": str(i),
            "text": header + f"0  1.0\n16  {level}\n96  1.1\n32  0.96",
        }

    result = norm_baseline([item(0, 0.28), item(1, 1.0), item(2, 1.92)])
    assert [x["action"] for x in result] == [
        "submit(scale(8,units(16,8),4))",
        "keep()",
        "submit(scale(8,units(16,8),0.5))",
    ]
