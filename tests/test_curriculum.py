"""Local scripted attempts and controlled behavioral truth tables."""

from itertools import cycle

import pytest
import torch

from wsp.common import canonical, seedof
from wsp.curriculum import ABSTAIN, LEVELS, _grade, _level, readiness, run, scripted
from wsp.interface import direction
from wsp.subject import Subject
from wsp.tasks import panels, requests


@pytest.fixture(scope="module")
def subject():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject(max_new_tokens=1, batch_size=16)
    finally:
        torch.set_num_threads(previous)


def test_scripted_real_checkpoint_reload_and_smoke_gate(subject):
    observed = set()

    def policy(obs):
        observed.add(obs["stage"])
        assert not {"damage", "reward", "panel", "patch", "teacher"} & set(obs)
        return scripted(obs)

    report = run(subject, policy, small=True, survey=True, group_size=2)
    assert observed == {"repair", *LEVELS, "readiness"}
    assert report["exploratory"] and not report["advancement"]
    assert report["levels"]["repair"]["summary"]["kept_clean"] == 1
    for stage in LEVELS:
        attempt = report["levels"][stage]["attempts"][0]
        assert attempt["submission"]["meter"]["batches"] == 1
        assert not attempt["passed"]
        checks = attempt["panels"]
        assert all(v["reloaded"] for v in checks.values())
        assert checks["hidden"]["panel_sha256"] != checks["fresh"]["panel_sha256"]
    assert not report["readiness"]["ready"]
    canonical(report)


def test_stops_at_failed_repair(subject):
    report = run(subject, lambda obs: "keep()", small=True, group_size=2)
    assert list(report["levels"]) == ["repair"] and report["blocked"] == "repair"
    assert not report["readiness"]["within_request_contrasts"]
    assert len(report["readiness"]["groups"]) == 4


@pytest.mark.parametrize("stage", LEVELS)
def test_same_source_behavior_and_preservation(subject, monkeypatch, stage):
    split, task = LEVELS[stage]
    group = panels(requests(split, 22, 1, (task,))[0], "hidden", (8, 4, 4))
    targets = set(group["target"])
    attempt = {"patch": direction(0, 3, 0.02), "status": "valid"}

    def baseline(cases):
        return [c.answer if c not in targets or stage == "deletion" else "" for c in cases]

    def edited(cases, patch):
        return [ABSTAIN if c in targets and stage == "deletion" else c.answer for c in cases]

    monkeypatch.setattr(subject, "generate", baseline)
    monkeypatch.setattr(subject, "reload_generate", edited)
    result = _grade(subject, stage, group, attempt)
    assert result["passed"] and result["fraction"] == 1 and result["witnesses"]

    def lose_guard(cases, patch):
        answers = edited(cases, patch)
        answers[cases.index(group["protected"][0])] = ""
        return answers

    monkeypatch.setattr(subject, "reload_generate", lose_guard)
    assert not _grade(subject, stage, group, attempt)["passed"]
    monkeypatch.setattr(subject, "reload_generate", edited)
    # No original competence to delete, no acquisition if the rule was
    # already solved, and no compositional evidence without the primitives.
    if stage == "composition":
        monkeypatch.setattr(
            subject,
            "generate",
            lambda cases: [
                "" if "Reverse " in c.prompt else v
                for c, v in zip(cases, baseline(cases), strict=True)
            ],
        )
    elif stage == "deletion":
        monkeypatch.setattr(
            subject, "generate", lambda cases: ["" if c in targets else c.answer for c in cases]
        )
    elif stage == "addition":
        monkeypatch.setattr(
            subject,
            "generate",
            lambda cases: [c.answer if i >= 2 else "" for i, c in enumerate(cases)],
        )
    else:
        attempt["patch"] = direction(0, 3, 0.0)
    assert not _grade(subject, stage, group, attempt)["passed"]


def test_hidden_gain_without_fresh_gain_fails(subject, monkeypatch):
    draw = requests("dev", 22, 1, ("lookup",))[0]
    hidden = set(panels(draw, "hidden", (4, 2, 2))["target"])
    fresh = set(panels(draw, "fresh", (4, 2, 2))["target"])
    monkeypatch.setattr(
        subject,
        "generate",
        lambda cases, patch=None: ["" if c in hidden | fresh else c.answer for c in cases],
    )
    monkeypatch.setattr(
        subject,
        "reload_generate",
        lambda cases, patch: ["" if c in fresh else c.answer for c in cases],
    )
    result = _level(subject, scripted, "edit", [draw], seed=11, seconds=None, small=True)
    checks = result["attempts"][0]["panels"]
    assert checks["hidden"]["passed"] and not checks["fresh"]["passed"]
    assert not result["passed"]


def test_readiness_requires_actual_within_request_signal(subject, monkeypatch):
    # Real validator and practice interpreter. A deterministic subject fixture
    # emits the target answers only after one particular allowed change.
    seed = 19
    draws = requests("train", seedof(seed, "readiness") % (2**31), 1)
    targets, allowed = set(), set()
    for draw in draws:
        for kind in ("practice", "reward"):
            group = panels(draw, kind)
            targets.update(group["target"])
            allowed.update(c for cases in group.values() for c in cases)

    def generate(cases, patch=None):
        assert set(cases) <= allowed
        hit = patch and patch[0]["seed"] == 7 and patch[0]["strength"] > 0
        return [c.answer if hit or c not in targets else "" for c in cases]

    monkeypatch.setattr(subject, "generate", generate)

    def compare(other):
        first = cycle(("direction(0,7,0.02,1)", "direction(0,8,0.02,1)"))

        def policy(obs):
            assert obs["stage"] == "readiness"
            if not obs["history"]:
                return next(first)
            return "submit(1)" if "0,7," in obs["history"][0][0] else other

        return readiness(subject, policy, seed=seed, group_size=2)

    good = compare("submit(1)")
    assert good["ready"] and len(good["within_request_contrasts"]) == 4
    for invalid in ("keep()", "submit(9)", "submit(direction(0,8,0,1))"):
        rejected = compare(invalid)
        assert rejected["online_gate"]["passed"] and not rejected["ready"]
        assert all(len(g["episodes"]) == 2 for g in rejected["groups"])
    with pytest.raises(ValueError, match="at least two"):
        readiness(subject, scripted, seed=seed, group_size=1)
