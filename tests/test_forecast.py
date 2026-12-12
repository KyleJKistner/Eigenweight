"""Exercise the real SDK's local gradient conversion without a network client."""

from types import SimpleNamespace

import pytest
import torch

tinker = pytest.importorskip("tinker")

from wsp.forecast import (
    forecast_batch,
    forecast_evaluate,
    forecast_loss,
    forecast_predict,
    forecast_probe,
    forecast_stats,
    forecast_step,
    probe_tokens,
)
from wsp.reader import ByteTokenizer
from wsp.training import PRIMARY, effect_targets, label_tensor


def rows():
    return [
        {"text": "first", "action": "keep()", "score": 0.0, "endpoints": [[1, 2], None]},
        {
            "text": "second",
            "action": "scale(1,[1],0.)",
            "score": 3.0,
            "endpoints": [[2, 5, 4, 1, 2], [4, 3, 2, 0, 1]],
        },
        {"text": "failed", "action": "invalid", "score": -6.0, "endpoints": []},
    ]


def test_effect_map_and_standardization():
    # Explicit inverse independent of the implementation.
    for raw in ([2.0, 7.0], [2.0, 7.0, -1.5, 3.25, 1.25]):
        m, da, *pair = effect_targets(raw)
        a = m + da
        recovered = [m, a]
        if pair:
            db, extra, benefit = pair
            b = m + db
            recovered.extend([b, a - m + b - extra, a - benefit])
        assert recovered == raw
    stats = forecast_stats(rows())
    assert stats["score"] == pytest.approx([-1.0, 14**0.5])
    assert stats["effects"][0][0] == pytest.approx([1.5, 2.0, 2.0, 6.0, 3.0])
    assert stats["endpoints"][0][0] == pytest.approx([1.5, 3.5, 4.0, 1.0, 2.0])
    assert stats["effects"][1][0] == pytest.approx([0.5, 1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("counts", [(8, 4), (2, 2)])
def test_banked_auxiliaries_predict_skill_means_not_case_indices(counts):
    # Blind the inputs to case order. Both label paths should be invariant.
    n, m = counts
    target = [[i, i + 1, i - 1, i + 2, i + 3] for i in range(n)]
    guard = [[i, i - 3, i, i - 4, i - 5] for i in range(m)]
    legacy = dict(rows()[1], trial=7, source="guided", endpoints=target + guard)
    current = dict(legacy, margin_counts=counts, endpoints=target[::-1] + guard[::-1])
    stats = forecast_stats([current])
    assert forecast_stats([legacy]) == stats
    assert stats["slots"] == 2 and stats["target_layout"] == "skill_means_v1"
    assert stats["effects"][0] == [[(n - 1) / 2, 1, -1, -2, -2], [(m - 1) / 2, -3, 0, 1, 2]]
    for effects in (True, False):
        labels, mask = label_tensor(legacy, effects, 2)
        key = "effects" if effects else "endpoints"
        assert mask.all() and labels.tolist() == stats[key][0]
    failed = dict(current, endpoints=[])
    assert not label_tensor(failed, True, 2)[1].any()
    assert forecast_stats([failed])["slots"] == 2
    assert forecast_batch(ByteTokenizer(), [current, failed], stats)[2]["probe_count"] == 11
    with pytest.raises(ValueError, match="target layout"):
        forecast_loss([current], forecast_stats(rows()), "effects", [])
    with pytest.raises(ValueError, match="counts"):
        forecast_stats([dict(current, endpoints=guard)])
    with pytest.raises(ValueError, match="mix"):
        forecast_stats([legacy, rows()[1]])


def test_prompt_is_label_blind_and_preserves_rendered_prefix():
    r = rows()
    stats = forecast_stats(r)
    tok = ByteTokenizer()
    a, slots, ledger = forecast_batch(tok, r, stats)
    unlabeled = [{"text": x["text"], "action": x["action"]} for x in r]
    b, bslots, bledger = forecast_batch(tok, unlabeled, stats)
    assert slots == bslots and ledger == bledger
    assert ledger["probe_count"] == 11
    assert ledger["positions"] == sum(x.model_input.length for x in a)
    for x, y, where in zip(a, b, slots):
        assert x.model_input.to_ints() == y.model_input.to_ints()
        assert set(x.loss_fn_inputs) == {"target_tokens", "weights"}
        assert not x.loss_fn_inputs["weights"].to_torch().any()
        assert x.loss_fn_inputs["target_tokens"].shape == [x.model_input.length, 2]
        assert where[-1] == x.model_input.length - 1
    prefix = [{"prefix_ids": [7, 8], "action_ids": [9]}]
    d, _, _ = forecast_batch(tok, prefix, stats)
    assert d[0].model_input.to_ints()[:3] == [7, 8, 9]
    with pytest.raises(ValueError, match="context"):
        forecast_batch(tok, r, stats, 8)


def _response(logps):
    return tinker.types.ForwardBackwardOutput(
        loss_fn_output_type="test_local_only",
        loss_fn_outputs=[
            {"logprobs": tinker.types.TensorData.from_torch(lp.detach())} for lp in logps
        ],
    )


@pytest.mark.parametrize("arm", PRIMARY)
def test_sdk_surrogate_matches_gradient_of_true_logit_contrast(arm):
    r = rows()
    data, positions, ledger = forecast_batch(ByteTokenizer(), r, forecast_stats(r))
    callback = forecast_loss(r, forecast_stats(r), arm, positions)
    generator = torch.Generator().manual_seed(101)
    # K=4 logits. Callback receives only two selected log probabilities.
    logits = [
        torch.randn((n, 4), generator=generator, requires_grad=True) for n in ledger["lengths"]
    ]
    lps = [z.log_softmax(-1)[:, :2] for z in logits]
    loss, metrics = callback(data, lps)
    grads = torch.autograd.grad(loss, logits, retain_graph=True)
    direct = [z[where[0], 0] - z[where[0], 1] for z, where in zip(logits, positions)]
    y = torch.tensor([1.0, 4.0, -5.0]) / 14**0.5
    expected = (torch.stack(direct) - y).square().mean()
    assert metrics["direct_mse"] == pytest.approx(float(expected.detach()))
    # Independently reconstruct this batch's standardized observations.
    # Both shared columns are increasing here. All other columns occur once.
    if arm != "direct":
        for i, targets in enumerate(([-1.0, -1.0], [1.0, 1.0] + [0.0] * 8)):
            values = logits[i][positions[i][1 : 1 + len(targets)]]
            difference = values[:, 0] - values[:, 1]
            expected = expected + (difference - torch.tensor(targets)).square().mean() / 3
    torch.testing.assert_close(loss, expected)
    for actual, independent in zip(grads, torch.autograd.grad(expected, logits)):
        torch.testing.assert_close(actual, independent)
    assert metrics["auxiliary_labels"] == (0 if arm == "direct" else 12)
    assert metrics["probe_gradient_l2"] == pytest.approx(float(torch.cat(grads).norm()), rel=1e-5)
    for grad, where in zip(grads, positions):
        assert torch.allclose(grad[:, 0], -grad[:, 1], atol=1e-6)
        assert grad[:, 2:].abs().max() < 1e-6
        unused = torch.ones(len(grad), dtype=torch.bool)
        unused[where] = False
        assert not grad[unused].any()
    assert not grads[-1][positions[-1][1:]].any()  # failed action
    assert not grads[0][positions[0][3:]].any()  # missing paired measurements
    if arm == "direct":
        assert not grads[1][positions[1][1:]].any()
    custom = tinker.TrainingClient._compute_custom_loss(data, callback, _response(lps))
    assert custom.loss_sum == pytest.approx(float(loss.detach()))
    surrogate = -sum(
        (d.loss_fn_inputs["weights"].to_torch() * lp).sum() for d, lp in zip(custom.data, lps)
    )
    surrogate_grads = torch.autograd.grad(surrogate, logits)
    for a, b in zip(grads, surrogate_grads):
        torch.testing.assert_close(a, b)


class LocalTraining:
    """Trainable logits exercising the SDK custom loss plus a local SGD update."""

    def __init__(self):
        self.weights = torch.zeros(8, 256, 3, requires_grad=True)
        self.updates = 0

    def _forward(self, data):
        return [
            self.weights[i, : d.model_input.length].log_softmax(-1)[:, :2]
            for i, d in enumerate(data)
        ]

    def forward(self, data, name):
        assert name == "cross_entropy"
        result = _response(self._forward(data))
        return SimpleNamespace(result=lambda: result)

    def forward_backward_custom(self, data, callback):
        lp = self._forward(data)
        result = tinker.TrainingClient._compute_custom_loss(data, callback, _response(lp))
        loss = -sum(
            (d.loss_fn_inputs["weights"].to_torch() * z).sum() for d, z in zip(result.data, lp)
        )
        loss.backward()
        return SimpleNamespace(result=lambda: result)

    def optim_step(self, params):
        with torch.no_grad():
            self.weights.add_(self.weights.grad, alpha=-params.learning_rate)
            self.weights.grad = None
            self.updates += 1
        return SimpleNamespace(result=lambda: None)


@pytest.mark.parametrize("arm", PRIMARY)
def test_disposable_probe_can_train_through_sdk_and_inference_is_label_free(arm):
    client = LocalTraining()
    tok = ByteTokenizer()
    result = forecast_probe(
        client, tok, tinker.types.AdamParams(learning_rate=0.1), steps=3, arm=arm
    )
    assert result["improved"] and result["gradients_nonzero"]
    assert result["forward_positions"] == result["final"]["positions"] * 4
    assert result["forward_backward_positions"] == result["final"]["positions"] * 3
    assert client.updates == 3
    r = rows()
    stats = forecast_stats(r)
    evaluation = forecast_evaluate(client, tok, r, stats, arm)
    pred = forecast_predict(
        client, tok, [{"text": x["text"], "action": x["action"]} for x in r], stats, arm
    )
    assert pred["predictions"] == evaluation["predictions"]
    assert evaluation["score_rmse_pp"] >= 0
    assert evaluation["forward_backward_positions"] == 0 and client.updates == 3


def test_validation_precedes_client_calls():
    r = rows()
    stats = forecast_stats(r)
    r[1]["split"] = "test"
    with pytest.raises(ValueError, match="training data"):
        forecast_stats(r)
    with pytest.raises(ValueError, match="training data"):
        forecast_step(None, ByteTokenizer(), None, r, stats)
    r[1]["split"] = "train"
    r[1]["score"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        forecast_step(None, ByteTokenizer(), None, r, stats)
    with pytest.raises(ValueError, match="atomic"):
        probe_tokens(SimpleNamespace(encode_ordinary=lambda s: [1, 1]))


def test_failed_actions_without_margins_still_train():
    r = [rows()[-1]]
    stats = forecast_stats(r)
    result = forecast_step(
        LocalTraining(),
        ByteTokenizer(),
        tinker.types.AdamParams(learning_rate=0.1),
        r,
        stats,
        arm="effects",
    )
    assert result["probe_count"] == 1
    assert result["auxiliary_labels"] == 0
