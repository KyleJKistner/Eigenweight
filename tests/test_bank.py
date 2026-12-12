import json
from dataclasses import replace

import pytest
import torch

from wsp import bank
from wsp.common import digest, read
from wsp.interface import Budget, Kernel, Store
from wsp.scoring import score
from wsp.subject import Subject
from wsp.tasks import panels, requests


@pytest.fixture(scope="module")
def subject():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject(max_new_tokens=2, batch_size=16)
    finally:
        torch.set_num_threads(threads)


DRAW = requests("train", per_task=1)


def test_training_records_are_pre_action_and_separate(subject, tmp_path):
    r = DRAW[0]
    rows = bank.collect(subject, [r], tmp_path, small=True, subject_id="smoke")
    assert len(rows) == 9
    assert [x["source"] for x in rows] == ["random"] * 4 + ["guided"] * 4 + ["keep"]
    assert all(0 < x["proposal_probability"] < 1 for x in rows[:4])
    assert all(x["proposal_probability"] is None for x in rows[4:])
    assert all(x["request_id"] == r.id and x["split"] == "train" for x in rows)
    assert all(x["subject_id"] == "smoke" for x in rows)
    assert rows[-1]["action"] == "keep()" and rows[-1]["score"] == 0
    assert rows[-1]["accepted"]
    assert all(len(x) == 5 for x in rows[6]["endpoints"])
    assert len(rows[6]["endpoints"]) == 4
    assert len(rows[6]["slices"]) == 6
    assert len({s["link"] for s in rows[6]["slices"]}) == 2
    assert len(rows[0]["endpoints"][0]) == 2
    assert any(not x["endpoints"] for x in rows)
    log = read(tmp_path / "evaluation.jsonl")
    assert set(log["discovery_sources"]).isdisjoint(set().union(*log["margin_sources"].values()))
    code = Kernel(Store(subject, Budget()))
    for i, row in enumerate(rows[:-1]):
        assert all(prev["action"] in row["text"] for prev in rows[:i])
        assert row["action"] not in row["text"]
        assert not {"seconds", "decision", "practice", "audit"}.intersection(row)
        trace = log["trials"][i]
        assert trace["patch"] == code.run(row["action"])
        assert trace["evidence_digest"] == digest(
            {k: v for k, v in row.items() if k not in {"score", "accepted", "endpoints"}}
        )
        expected = (
            score(log["stock_reward"]["hits"], trace["reward"]["hits"])
            if trace["reward"]
            else score(log["stock_reward"]["hits"], status="invalid")
        )
        assert row["score"] == expected["score"]
        if trace["failure"]:
            assert not row["accepted"] and not row["endpoints"]
    audit = read(tmp_path / "costs.jsonl")
    assert audit["budget"]["trials"] == 8 and audit["budget"]["submitted"]
    assert audit["budget"]["reads"] == sum(a["count"] for a in audit["budget"]["log"])
    assert audit["phases"]["discovery_sign"]["cases"] == 6
    assert audit["phases"]["paired_margins"]["cases"] == 24
    assert rows == [json.loads(line) for line in (tmp_path / "bank.jsonl").read_text().splitlines()]
    assert rows == bank.collect(subject, [r], tmp_path, small=True, subject_id="smoke")


def test_reward_changes_do_not_change_inputs(subject, tmp_path, monkeypatch):
    r = DRAW[0]
    baseline = bank.collect(subject, [r], tmp_path / "base", small=True)
    rewards = {c.source for cases in panels(r, "reward", (8, 4, 4)).values() for c in cases}
    generate = subject.generate

    def altered(cases, patch=None):
        if cases and cases[0].source in rewards:
            assert all(c.source in rewards for c in cases)
            return [c.answer if patch else "" for c in cases]
        return generate(cases, patch)

    monkeypatch.setattr(subject, "generate", altered)
    changed = bank.collect(subject, [r], tmp_path / "changed", small=True)
    assert any(row["score"] == 100 and row["accepted"] for row in changed)
    assert all(row["score"] == 0 for row in baseline)
    for before, after in zip(baseline, changed):
        assert all(before[k] == after[k] for k in ("text", "slices", "action", "endpoints"))


def test_bank_refuses_nontrain_duplicates_and_modified_design(subject, tmp_path):
    for draws in (
        [requests()[0]],
        [DRAW[0]] * 2,
        [replace(DRAW[0], instruction="other")],
        [],
    ):
        with pytest.raises(ValueError):
            bank.collect(subject, draws, tmp_path, small=True)
    bank.collect(subject, DRAW[:1], tmp_path, small=True)
    with pytest.raises(ValueError, match="configuration"):
        bank.collect(subject, DRAW[1:2], tmp_path, small=True)
    with (tmp_path / "bank.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="changed"):
        bank.collect(subject, DRAW[:1], tmp_path, small=True)


def test_resume_and_separate_norm_matched_controls(subject, tmp_path, monkeypatch):
    original = bank._one
    calls = []

    def interrupt(*args):
        calls.append(args[1].id)
        if len(calls) == 2:
            raise InterruptedError("pause")
        return original(*args)

    monkeypatch.setattr(bank, "_one", interrupt)
    with pytest.raises(InterruptedError):
        bank.collect(subject, DRAW[:2], tmp_path, small=True, controls=True)
    assert not (tmp_path / "manifest.json").exists()
    assert len(bank.collect(subject, DRAW[:2], tmp_path, small=True, controls=True)) == 18
    assert calls == [DRAW[0].id, DRAW[1].id, DRAW[1].id]
    for line in (tmp_path / "evaluation.jsonl").read_text().splitlines():
        trace = json.loads(line)
        assert len(trace["controls"]) == 8
        for trial, control in zip(trace["trials"], trace["controls"]):
            for a, b in zip(trial["patch"], control["patch"]):
                assert a["op"] == b["op"] and a["name"] == b["name"]
                if a["op"] == "scale":
                    assert not set(a["columns"]) & set(b["columns"])
                    assert len(a["columns"]) == len(b["columns"])
