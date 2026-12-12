from types import SimpleNamespace

import pytest

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from wsp import tinker_backend
from wsp.online import IMITATION, RL, _batch, _gate, online_compare


def _turn():
    return {"prompt": [1, 2, 3], "tokens": [4, 5], "logprobs": [-0.25, -0.5]}


def _episode(score):
    return {"decision": {"score": score}, "cases": 16, "executions": 1, "turns": [_turn(), _turn()]}


def _group():
    return {"split": "train", "request": "r", "episodes": [_episode(10), _episode(-5)]}


def test_advantages_and_masks_use_logged_actions_only():
    rl, a = _batch(_group(), RL)
    sft, b = _batch(_group(), IMITATION)
    assert a["positions"] == b["positions"] == 16
    assert a["rollout_hash"] == b["rollout_hash"]
    assert a["weights"] == pytest.approx([0.0375, -0.0375])
    assert b["weights"] == [0.5, 0]
    for i, (x, y) in enumerate(zip(rl, sft)):
        assert x.model_input.to_ints() == y.model_input.to_ints() == [1, 2, 3, 4]
        inputs, imitation = x.loss_fn_inputs, y.loss_fn_inputs
        assert set(inputs) == {"target_tokens", "logprobs", "advantages"}
        assert inputs["target_tokens"].data == imitation["target_tokens"].data == [2, 3, 4, 5]
        assert inputs["logprobs"].data == [0, 0, -0.25, -0.5]
        assert inputs["advantages"].data == pytest.approx([0, 0] + [a["weights"][i // 2]] * 2)
        assert imitation["weights"].data == [0, 0] + [b["weights"][i // 2]] * 2


def test_no_hidden_or_unlogged_actions_in_rl():
    group = _group()
    group["episodes"][1]["split"] = "online"
    with pytest.raises(ValueError, match="mix"):
        _batch(group, RL)
    group = _group()
    group["episodes"][0]["turns"][1]["logprobs"] = [-0.5]
    with pytest.raises(ValueError, match="probabilities"):
        _batch(group, RL)
    group = _group()
    group["episodes"][1]["turns"].pop()
    assert not _gate([group])["passed"]


class FakeClient:
    def __init__(self, backend):
        self.backend = backend

    def forward_backward(self, data, objective):
        self.backend.history.append((objective, len(data)))
        return SimpleNamespace(result=lambda: SimpleNamespace(metrics={"loss:sum": 1.0}))

    def optim_step(self, params):
        self.backend.steps += 1
        return SimpleNamespace(result=lambda: None)


class FakeBackend:
    optimizer = object()

    def __init__(self, mode="pass"):
        self.mode = mode
        self.created = []
        self.steps = 0
        self.history = []
        self.saves = []
        self.played = []
        self.charges = []

    def snapshot(self, client):
        return "snapshot"

    def sampler(self, path):
        assert len(self.saves) >= 2
        return path

    def charge(self, stage, **kw):
        self.charges.append((stage, kw))

    def new(self, seed, checkpoint=None, resume=False):
        self.created.append((seed, checkpoint, resume))
        return FakeClient(self)

    def save(self, client, name):
        self.saves.append(name)
        return {"state": name, "sampler": name + "-sample"}


def _play(backend, sampler, env, request, *, training, small, seed, seconds, temperature, reload):
    assert reload == (not training and not small)
    assert request.split == ("train" if training else "online")
    assert temperature == (1.0 if training else 0.0)
    if training:
        score = -1 if len(backend.played) % 2 else 4
        if backend.mode == "fail" or (backend.mode == "no_success" and len(backend.played) >= 2):
            score = 0
    else:
        score = 2 if RL in sampler else 1
    backend.played.append((request.id, seed, training))
    return _episode(score)


def test_shared_rollouts_fresh_tests_and_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(tinker_backend, "play", _play)
    backend = FakeBackend()

    def launch():
        return online_compare(
            "selected", object(), backend, tmp_path, updates=2, seed=42, group_size=2, small=True
        )

    result = launch()
    assert result["eligible"] and result["matched"]
    assert result["status"] == "smoke" and result["rl_minus_imitation_pp"] == 1
    assert backend.created == [(42, "selected", False)] * 3
    assert backend.steps == 4
    assert [x[0] for x in backend.history] == ["importance_sampling"] * 2 + ["cross_entropy"] * 2
    assert sum(x[1]["train"] for x in backend.charges) == 64
    assert result["training_subject_cases"] == 64
    assert result["training_subject_executions"] == 4
    assert len(backend.played) == 2 + 4 + 8  # gate, shared training and both evaluations
    assert backend.played[-4:] == backend.played[-8:-4]
    assert launch() == result
    assert backend.steps == 4 and len(backend.played) == 14
    with pytest.raises(ValueError, match="configuration changed"):
        online_compare(
            "other", object(), backend, tmp_path, updates=2, seed=42, group_size=2, small=True
        )


@pytest.mark.parametrize("mode", ["fail", "no_success"])
def test_inconclusive_never_opens_fresh_panels(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(tinker_backend, "play", _play)
    backend = FakeBackend(mode)
    result = online_compare(
        "selected", object(), backend, tmp_path, updates=2, seed=42, group_size=2, small=True
    )
    assert result["status"] == "inconclusive"
    assert "rl_minus_imitation_pp" not in result
    assert all(e[-1] for e in backend.played)
    if mode == "fail":
        assert backend.steps == 0 and result["branches"] == {}
    else:
        assert backend.steps == 4
