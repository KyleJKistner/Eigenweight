"""Disposable CPU integration of the local numerical-branch evaluation."""

import hashlib

import pytest
import torch

from wsp.bank import collect
from wsp.common import digest
from wsp.reader import Reader, ReaderConfig, tokenize_slices
from wsp.replay import _check_reader, compare_widths, live, paired, replay
from wsp.stats import _paired
from wsp.subject import Subject
from wsp.tasks import panels, requests
from wsp.training import PRIMARY, TrainConfig, fit

REQUEST = requests("dev", seed=42, per_task=1)[0]
OPT = {"small": True, "reload": False, "seconds": 60}


@pytest.fixture(scope="module")
def subject():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject(max_new_tokens=1, batch_size=16)
    finally:
        torch.set_num_threads(old)


def reader(**kwargs):
    return Reader(ReaderConfig(d_model=16, passes=1, max_targets=4, **kwargs))


def test_replay_freezes_text_slots_and_measurements(subject, monkeypatch):
    model = reader()
    calls = []
    actual = model.forward

    def capture(item):
        calls.append(item)
        return actual(item)

    monkeypatch.setattr(model, "forward", capture)
    result = replay(subject, REQUEST, model, **{**OPT, "reload": True})
    choices = list(result["choices"].values())
    assert set(result["choices"]) == {"correct", "masked", "reassigned"}
    assert len({c["ranking"]["layout"] for c in choices}) == 1
    assert len({c["ranking"]["evidence"] for c in choices}) == 1
    assert len({c["meter"]["reads"] for c in choices}) == 1
    assert all(c["meter"]["trials"] == 1 and not c["meter"]["batches"] for c in choices)
    assert all(c["ranking"]["slots"] > 0 for c in choices)
    assert all(c["decision"]["stock"] == choices[0]["decision"]["stock"] for c in choices)
    assert result["panel_hash"] == digest(panels(REQUEST, "hidden", (8, 4, 4)))
    assert len(calls) == 9
    for a, b, c in zip(calls[:3], calls[3:6], calls[6:], strict=True):
        assert a.ids == b.ids == c.ids and a.action == b.action == c.action
        assert not a.tokens.masked.any() and b.tokens.masked.all() and not c.tokens.masked.any()
        assert not torch.equal(a.tokens.direction, c.tokens.direction)
        assert torch.equal(a.tokens.role, c.tokens.role)
    with pytest.raises(ValueError, match="numerical"):
        replay(subject, REQUEST, reader(system="tools"), **OPT)


def test_live_policy_budget_and_common_panels(subject, monkeypatch):
    model = reader()
    with torch.no_grad():
        model.heads["score"].weight.zero_()  # deterministic first candidate
        model.heads["score"].bias.zero_()
    # Force a stock miss and an edit hit so a real practice decision is submitted.
    practice = panels(REQUEST, "practice")
    ids = {c.source for group in practice.values() for c in group}
    timeline = []

    def generated(cases, patch=None):
        timeline.append("practice" if cases[0].source in ids else "hidden")
        return [c.answer if patch else "" for c in cases]

    monkeypatch.setattr(subject, "generate", generated)
    result = live(subject, REQUEST, model, **OPT)
    assert len(result["turns"]) == 8
    assert all(t["positions"] <= 4096 for t in result["turns"])
    for arm in ("one", "full"):
        decision = result["choices"][arm]
        assert decision["decision"]["score"] == 100
        meter = decision["meter"]
        assert meter["submitted"] and meter["reads"] <= 4_000_000
        assert meter["calls"] == meter["trials"] == (1 if arm == "one" else 8)
        assert meter["replies"] <= 12 and meter["tokens"] <= 8192 and meter["batches"] <= 8
    assert timeline == sorted(timeline, reverse=True)
    assert result["hidden_runs"] == 2  # both decisions submitted the same edit


def test_whole_vectors_timeout_and_train_guards(subject):
    model = reader(system="numerical")
    comparison = compare_widths(
        subject,
        REQUEST,
        model,
        reader(system="numerical", whole=True, token_width=32),
        **OPT,
    )
    assert comparison["matched_reads"]
    with pytest.raises(ValueError, match="whole"):
        compare_widths(subject, REQUEST, model, reader(system="numerical", whole=True), **OPT)
    for func in (live, replay):
        with pytest.raises(ValueError, match="evaluation"):
            func(subject, requests("train")[0], model, **OPT)
        result = func(subject, REQUEST, model, **{**OPT, "seconds": 1e-12})
        assert all(c["decision"]["timeout"] for c in result["choices"].values())


def _fit(subject, tmp_path, seeds):
    training = collect(subject, requests("train", per_task=1)[:1], tmp_path / "bank", small=True)
    cfg = TrainConfig(
        seeds=seeds,
        warmup_steps=1,
        intermediate_steps=1,
        supervised_steps=1,
        accumulation=1,
        passes=1,
        d_model=16,
        max_targets=4,
    )
    report = fit(training, tmp_path / "fit", cfg)
    return report, tmp_path / "fit" / "training.json"


def test_paired_rows_and_checkpoint_identity(subject, tmp_path):
    report, path = _fit(subject, tmp_path, (2,))
    rows = paired(subject, [REQUEST], "tiny", path, **OPT)
    assert {x["arm"] for x in rows} == {"direct", "effects", "endpoints"}
    assert all(
        x["system"] == "hybrid" and x["token_width"] == 256 and not x["online"] for x in rows
    )
    assert all(x["split"] == "smoke" for x in rows)
    assert {x["subject_sha256"] for x in rows} == {"tiny-seed-0"}
    for key in ("request", "seed", "budget_hash", "data_order", "warmup_hash"):
        assert len({x[key] for x in rows}) == 1
    with pytest.raises(ValueError, match="lock"):
        paired(subject, requests("test"), "tiny", path, seconds=60)
    checkpoint = report["checkpoints"]["effects"]["2"]
    meta = torch.load(checkpoint, weights_only=True)
    meta["config"]["token_width"] = 128
    torch.save(meta, checkpoint)
    with pytest.raises(ValueError, match="256-value hybrid projection"):
        paired(subject, [REQUEST], "tiny", path, **OPT)
    meta["config"]["token_width"] = 256
    meta["phase"] = "online"
    torch.save(meta, checkpoint)
    with pytest.raises(ValueError, match="pre-online"):
        paired(subject, [REQUEST], "tiny", path, **OPT)


def test_reader_probes_real_tokenizer_width(monkeypatch):
    model = reader()
    assert model.cfg.token_width == 256

    def incorrect_width(slices, width, *args, **kwargs):
        return tokenize_slices(slices, 128, *args, **kwargs)

    monkeypatch.setattr("wsp.reader.tokenize_slices", incorrect_width)
    with pytest.raises(ValueError, match="tokenizer"):
        _check_reader(model)


def test_confirmatory_roster_and_statistics(subject, tmp_path, monkeypatch):
    checkpoint = tmp_path / "subject"
    subject.save(checkpoint)
    saved = Subject(checkpoint, max_new_tokens=1)
    weight_hash = hashlib.sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest()
    _, path = _fit(subject, tmp_path, (1, 2, 3))
    draws = requests("test")
    calls = []

    def simulated_live(subject, request, reader, **kwargs):
        calls.append(request.id)
        return {"choices": {"full": {"decision": {"score": 1.0}}}}

    def design(system="hybrid", sha=weight_hash, split="test"):
        plan = {
            "system": system,
            "manifest": [{"id": "alias", "split": split, "sha256": sha}],
            "development": {"seeds": [1, 2, 3], "requests": [REQUEST.id]},
        }
        plan["checksum"] = digest(plan)
        return plan

    monkeypatch.setattr("wsp.replay.live", simulated_live)
    for invalid, reason in [
        (design(system="tools"), "hybrid"),
        (design(sha="0" * 64), "fingerprint"),
        (design(split="replicate"), "unregistered"),
        ({**design(), "checksum": "modified"}, "lock"),
    ]:
        with pytest.raises(ValueError, match=reason):
            paired(saved, draws, "alias", path, seconds=60, plan=invalid)
    with pytest.raises(ValueError, match="development"):
        paired(saved, draws, "alias", path, plan=design(), **OPT)
    assert not calls
    plan = design()
    rows = paired(saved, draws, "alias", path, seconds=60, plan=plan)
    assert len(calls) == len(rows) == 288
    assert {x["subject_sha256"] for x in rows} == {weight_hash}
    assert {x["token_width"] for x in rows} == {256}
    _, meta = _paired(rows, plan["manifest"], "test", PRIMARY, "hybrid")
    assert all(meta["conditions"].values())
