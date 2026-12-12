"""Exercise the same attention, activation and serialization path as the pilot."""

import math

import pytest
import torch

from wsp.patches import InvalidPatch
from wsp.subject import Subject
from wsp.tasks import Case
from wsp.verifier import Verifier

A = "model.layers.0.mlp.down_proj.weight"
B = "model.layers.2.mlp.down_proj.weight"
EARLY = [{"op": "scale", "name": A, "columns": [7], "factor": 0}]
CASES = [
    Case("a", "a", "b", "1"),
    Case("longer input b", "ab", "ac", "2"),
    Case("c", "d", "dx", "3"),
]


@pytest.fixture(scope="module")
def subject():
    return Subject(batch_size=2, max_new_tokens=3)


def test_read_boundaries_and_frozen_state(subject):
    assert not subject.model.training
    assert all(not p.requires_grad for p in subject.model.parameters())
    assert subject.shapes()[A] == (32, 1024)
    assert "lm_head.weight" not in subject.shapes()
    orig = subject.tensor(A)
    assert orig[:2, 1:5].tolist() == subject.read(A, 0, 2, 1, 5)
    orig.zero_()
    assert subject.tensor(A).count_nonzero()
    with pytest.raises(ValueError):
        subject.read(A, -1, 0, 0, 1)
    with pytest.raises(KeyError):
        subject.read("lm_head.weight", 0, 1, 0, 1)


def test_greedy_and_diverging_margin(subject):
    # Left padding, sorting and KV cache agree with recomputing each
    # entire prefix independently. The three fixtures end in visible text.
    batched = subject.generate(CASES)
    assert batched == [subject.generate([c])[0] for c in CASES]
    for c, val, generated in zip(CASES, subject.margins(CASES), batched):
        with torch.no_grad():
            ids = subject._encode(c.prompt)
            captured = []
            for _ in range(3):
                logits = subject.model(torch.tensor([ids + captured])).logits[0, -1]
                captured.append(int(logits.argmax()))
            assert subject.tokenizer.decode(captured) == generated
            answer = subject._encode(c.answer) + [subject.tokenizer.eos_token_id]
            alt = subject._encode(c.alternative) + [subject.tokenizer.eos_token_id]
            k = next(i for i, (x, y) in enumerate(zip(answer, alt)) if x != y)
            row = torch.tensor([ids + answer[:k]])
            logits = subject.model(row).logits[0, -1]
            assert val == pytest.approx(float(logits[answer[k]] - logits[alt[k]]), abs=2e-6)
    with pytest.raises(ValueError):
        subject.margins([Case("x", "abc", "abc", "bad")])


def test_atomic_validated_trial_and_no_residue(subject):
    stock = subject.tensor(A)
    assert subject.validate([]) == {}
    audit = subject.validate(EARLY)[A]
    assert audit["columns"] == 1 and 0 < audit["relative_norm"] < 0.05
    with pytest.raises(LookupError), subject.applied(EARLY):
        assert not subject.tensor(A)[:, 7].any()
        with pytest.raises(RuntimeError):
            subject.validate(EARLY)
        raise LookupError("interrupted trial")
    assert torch.equal(subject.tensor(A), stock)
    malformed = EARLY + [dict(EARLY[0], name=B, columns=[-1])]
    with pytest.raises(InvalidPatch), subject.applied(malformed):
        pytest.fail("should not execute an invalid edit")
    assert torch.equal(subject.tensor(A), stock)


def test_validation_is_on_total_update(subject):
    write = {"name": A, "op": "direction", "rank": 1, "seed": 7, "strength": 0.03}
    assert subject.validate([write])[A]["relative_norm"] == pytest.approx(0.03)
    assert subject.validate([write, dict(write, strength=-0.03)])[A]["columns"] == 0
    with pytest.raises(InvalidPatch, match="norm"):
        subject.validate([write, write])
    ops = [dict(write, seed=i, strength=0.002) for i in range(5)]
    assert subject.validate(ops[:4])[A]["rank_bound"] == 4
    with pytest.raises(InvalidPatch, match="rank"):
        subject.validate(ops)
    # Five operations, but their joint rank is one.
    assert subject.validate(ops[:1] * 5)[A]["rank_bound"] == 1
    cols = [
        dict(EARLY[0], factor=0.99, columns=list(range(32))),
        dict(EARLY[0], factor=0.99, columns=[32]),
    ]
    assert subject.validate(cols[:1])[A]["columns"] == 32
    with pytest.raises(InvalidPatch, match="rank"):
        subject.validate(cols)
    excessive = [dict(write, name=n, strength=0.01) for n in list(subject.shapes())[:5]]
    with pytest.raises(InvalidPatch, match="matrices"):
        subject.validate(excessive)


def test_explicit_coefficients_and_column_transfer(subject):
    stock = subject.tensor(A)
    delta = -stock[:, [7]]
    copied = [{"op": "columns", "name": A, "columns": [7], "delta": delta.tolist()}]
    assert subject.margins(CASES, copied) == subject.margins(CASES, EARLY)
    left = [[0.01]] * 32
    right = [[0.001] * 1024]
    with subject.applied([{"op": "rank", "name": A, "left": left, "right": right, "alpha": -1}]):
        assert torch.allclose(subject.tensor(A), stock - 0.00001)


@pytest.mark.parametrize(
    "bad",
    [
        {"columns": []},
        {"columns": [-1]},
        {"columns": [1024]},
        {"columns": [True]},
        {"columns": [1, 1]},
        {"columns": list(range(33))},
        {"factor": math.nan},
        {"factor": math.inf},
        {"factor": True},
        {"factor": 8},
        {"name": "lm_head.weight"},
        {"op": "shell"},
        {"side_effect": ""},
        {"columns": [1.0]},
    ],
)
def test_malformed_operations_rejected(subject, bad):
    with pytest.raises(InvalidPatch):
        subject.validate([dict(EARLY[0], **bad)])


def test_bad_low_rank_shapes(subject):
    with pytest.raises(InvalidPatch):
        subject.validate([{"name": A, "op": "rank", "left": [[1]], "right": [[1]]}])
    with pytest.raises(InvalidPatch):
        subject.validate([{"name": A, "op": "direction", "seed": 1, "rank": 5, "strength": 0.001}])
    with pytest.raises(InvalidPatch):
        subject.validate(
            [
                {
                    "name": A,
                    "op": "rank",
                    "left": [[math.nan]] * 32,
                    "right": [[0] * 1024],
                }
            ]
        )


def test_clamp_and_delta_rescue_against_independent_hooks(subject):
    # Discover on a separate input and verify against three independent runs.
    cols = subject.discover([Case("discovery", "x", "y", "d")], EARLY, 2, k=1)
    late = [dict(EARLY[0], name=B, columns=cols)]
    result = subject.paired(CASES, EARLY, late)
    for key, patch in (("m", []), ("a", EARLY), ("b", late), ("j", EARLY + late)):
        assert result[key] == subject.margins(CASES, patch)
        assert result["answers"][key] == subject.generate(CASES, patch)
    assert "answers" not in subject.paired(CASES, EARLY, late, answers=False)
    target = subject.model.model.layers[2].mlp.down_proj
    for i, case in enumerate(CASES):
        measured = []

        def collect(_module, args, measured=measured):
            measured.append(args[0][:, :, cols].clone())

        handle = target.register_forward_pre_hook(collect)
        try:
            subject.margins([case])
            subject.margins([case], EARLY)
        finally:
            handle.remove()
        incoming = measured[0]
        change = measured[1] - measured[0]
        for key, addend in (("c", incoming), ("rescue", change)):
            # Physically remove both sets of columns. Inject the desired
            # vector *after* down_proj using the saved stock column.
            added = addend @ subject.tensor(B)[:, cols].T
            handle = target.register_forward_hook(lambda _m, _args, out, added=added: out + added)
            try:
                expected = subject.margins([case], EARLY + late)[0]
            finally:
                handle.remove()
            assert result[key][i] == pytest.approx(expected, abs=2e-6)
    assert result["answers"]["c"] == subject.generate_response(CASES, EARLY, late)
    with pytest.raises(ValueError):
        subject.paired(CASES, late, EARLY)
    assert not target._forward_pre_hooks


def test_permutation_and_standalone_reload(subject, tmp_path):
    perm = subject.permutation(0, seed=37)
    original = subject.tensor(A)
    gate = A.replace("down_proj", "gate_proj")
    prev_gate = subject.tensor(gate)
    initial = subject.margins(CASES)
    with subject.permuted({0: perm}):
        assert torch.equal(subject.tensor(A), original[:, perm])
        assert torch.equal(subject.tensor(gate), prev_gate[perm])
        assert subject.margins(CASES) == pytest.approx(initial, abs=2e-6)
    assert torch.equal(subject.tensor(A), original)
    with pytest.raises(ValueError), subject.permuted({0: perm, 1: [1, 1]}):
        pass
    assert torch.equal(subject.tensor(A), original)
    path = tmp_path / "independent"
    subject.save(path, EARLY, {0: perm})
    clone = Subject(path, batch_size=2, max_new_tokens=3)
    assert clone.margins(CASES) == pytest.approx(subject.margins(CASES, EARLY), abs=2e-6)
    assert clone.generate(CASES) == subject.generate(CASES, EARLY)
    assert not clone.tensor(A)[:, perm.index(7)].any()
    with pytest.raises(FileExistsError):
        subject.save(path)
    assert torch.equal(subject.tensor(A), original)


def test_verification_worker(subject):
    with Verifier(max_new_tokens=3, batch_size=2) as worker:
        assert worker.shapes() == subject.shapes()
        assert worker.read(A, 0, 2, 1, 20) == subject.read(A, 0, 2, 1, 20)
        assert worker.validate(EARLY) == subject.validate(EARLY)
        with pytest.raises(InvalidPatch):
            worker.validate([dict(EARLY[0], columns=[-1])])
        with pytest.raises(InvalidPatch):
            worker.validate([dict(EARLY[0], factor=math.inf)])
        assert worker.generate(CASES, EARLY) == worker.reload_generate(CASES, EARLY)
        assert worker.margins(CASES, EARLY) == pytest.approx(subject.margins(CASES, EARLY))
        assert worker.margins(CASES) == pytest.approx(subject.margins(CASES))
        worker.timeout_s = 0
        with pytest.raises(TimeoutError):
            worker.margins(CASES)
    assert worker._process.poll() is not None


def test_materialization_is_literal_source_delta(subject):
    direction = {
        "name": B,
        "op": "direction",
        "rank": 2,
        "seed": 111,
        "strength": -0.02,
    }
    patch = EARLY + [direction]
    literal = subject.materialize(patch)
    assert [p["op"] for p in literal] == ["columns", "rank"]
    with subject.applied(patch):
        edited_a, edited_b = subject.tensor(A), subject.tensor(B)
    with subject.applied(literal):
        assert torch.equal(subject.tensor(A), edited_a)
        assert torch.equal(subject.tensor(B), edited_b)
    other = Subject(seed=27)
    # Rerunning the procedure on another subject erases this unit. A literal
    # copy subtracts the *source* column and leaves its difference intact.
    delta = other.tensor(A)[:, 7] - subject.tensor(A)[:, 7]
    with other.applied(literal):
        assert torch.equal(other.tensor(A)[:, 7], delta)
        assert delta.abs().sum() > 0


def test_isolated_lesion_modes(subject):
    late = [dict(EARLY[0], name=B, columns=[2])]
    c = [
        {
            "name": "model.layers.1.mlp.down_proj.weight",
            "op": "direction",
            "seed": 42,
            "rank": 1,
            "strength": 0.01,
        }
    ]
    assert subject.generate_response(CASES, EARLY, late, "failure", c) == subject.generate(
        CASES, c + EARLY
    )
    assert subject.generate_response(CASES, EARLY, late, "joint", c) == subject.generate(
        CASES, c + EARLY + late
    )
