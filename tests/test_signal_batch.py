"""Network-free compatibility tests using Tinker's actual datum and chunk helpers."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tinker import types
from tinker.lib.chunked_fwdbwd_helpers import combine_fwd_bwd_output_results
from tinker.lib.public_interfaces.training_client import TrainingClient
from tinker.types.client_config_response import ClientConfigResponse

from wsp import signal_batch, signal_run
from wsp.common import digest, read, write
from wsp.reader import ByteTokenizer
from wsp.weight_signal import design

SCALE = np.array([0.12, 0.075])


def panels(count):
    groups = []
    for index, (request, layer, units) in enumerate(design()["dev"][:count]):
        rows = []
        for i, unit in enumerate(units[:8]):
            rows.append(
                {
                    "unit": unit,
                    "rms": [float(i + 1), 1.5, 0.2],
                    "directions": [str((index + i + j) % 9) * 1024 for j in range(3)],
                    "changes": [float(i)] * 8 + [float(index - i)] * 4,
                }
            )
        groups.append(
            {
                "split": "dev",
                "index": index,
                "request": request.id,
                "layer": layer,
                "rows": rows,
            }
        )
    return groups


class Backend:
    def __init__(self):
        self.cfg = SimpleNamespace(context=4096, model="local-test")
        self.fmt = SimpleNamespace(tokenizer=ByteTokenizer())
        self.ledger = []

    def charge(self, stage, *, forward, seconds, candidate_rows=4):
        assert candidate_rows % 4 == 0 and candidate_rows > 0
        assert seconds >= 0
        self.ledger.append((stage, forward))


def logits(datum):
    # A different but reproducible readout for every distinct prompt, with a
    # position-dependent second column to catch incorrect probe indexing.
    ids = np.array(datum.model_input.to_ints(), dtype="<i4")
    assert datum.loss_fn_inputs["target_tokens"].shape == [len(ids), 2]
    signal = int.from_bytes(sha256(ids.tobytes()).digest()[:3], "big") / 2**24
    lp = torch.empty((len(ids), 2))
    lp[:, 0] = -signal
    lp[:, 1] = -torch.arange(len(ids)) / len(ids)
    return {"logprobs": types.TensorData.from_torch(lp)}


class OfflineClient:
    """Only emulate inference. Split and combine using the pinned SDK's own code."""

    def __init__(self, *, interrupt=None, model_id="test"):
        self.holder = SimpleNamespace(_client_config=ClientConfigResponse())
        self.model_id = model_id
        self.interrupt = interrupt
        self.calls = []
        self.sizes = []
        self.transport = []

    def forward(self, data, loss_fn):
        assert loss_fn == "cross_entropy"
        if self.interrupt is not None and len(self.calls) == self.interrupt:
            raise TimeoutError("interrupted")
        self.calls.append(len(data))
        self.sizes.append(sum(d.model_input.length for d in data))
        chunks = list(TrainingClient._chunked_requests_generator(self, data))
        self.transport.append([c.estimated_bytes_count for c in chunks])
        response = combine_fwd_bwd_output_results(
            [
                types.ForwardBackwardOutput("test", [logits(d) for d in chunk.data])
                for chunk in chunks
            ]
        )
        return SimpleNamespace(result=lambda: response)


@pytest.mark.parametrize("size", [32, 64])
def test_batched_forward_matches_four_rows_and_position_counts(size):
    groups = panels(9)
    base, reference = Backend(), OfflineClient()
    expected = signal_run.measure(base, reference, groups, SCALE)
    backend, client = Backend(), OfflineClient()
    actual = signal_batch.measure(backend, client, groups, SCALE, rows_per_call=size)
    assert actual == expected
    assert client.calls == ([32, 32, 8] if size == 32 else [64, 8]) * 3
    assert sum(client.sizes) == sum(reference.sizes)
    assert client.sizes == [n for _, n in backend.ledger]
    assert [stage for stage, _ in backend.ledger] == [
        "check_" + t for t in signal_batch.TREATMENTS for _ in range(len(client.calls) // 3)
    ]
    # 64 rows exceed the 0.43.0 default proto byte count. Multiple transport
    # chunks are still one ordered SDK future and one position charge.
    assert len(client.transport[0]) == (1 if size == 32 else 2)
    # Four-byte input, two int64 targets and the all-zero weights' CSR row
    # indices (one additional int64 sentinel per datum).
    assert sum(client.transport[0]) == 28 * client.sizes[0] + 8 * size


def test_partial_resume_preserves_order_and_adds_treatments(tmp_path):
    groups = panels(7)
    expected = signal_run.measure(Backend(), OfflineClient(), groups, SCALE)
    write(
        tmp_path / "design.json",
        {
            "checkpoint": "frozen",
            "scale": SCALE.tolist(),
            "panels": digest(groups),
            "seed": 3,
            "arm": "fresh",
        },
    )
    first, client = Backend(), OfflineClient(interrupt=1)
    with pytest.raises(TimeoutError):
        signal_batch.measure(first, client, groups, SCALE, cache=tmp_path, treatments=("correct",))
    assert client.calls == [32] and len(first.ledger) == 1
    assert len(list((tmp_path / "correct").glob("*.json"))) == 8
    # A freshly restored client can reuse the immutable checkpoint and a
    # different batch size. Cached rows incur no further usage.
    resumed, client = Backend(), OfflineClient(model_id="restored")
    correct = signal_batch.measure(
        resumed, client, groups, SCALE, cache=tmp_path, rows_per_call=20, treatments=("correct",)
    )
    assert client.calls == [20, 4]
    assert set(correct["loss"]) == {"correct", "zero"}
    assert correct["predictions"] == {"correct": expected["predictions"]["correct"]}
    actual = signal_batch.measure(resumed, client, groups, SCALE, cache=tmp_path)
    assert actual == expected and client.calls == [20, 4, 32, 24, 32, 24]
    assert (
        sum(n for _, n in first.ledger + resumed.ledger) == sum(client.sizes) + first.ledger[0][1]
    )
    zero = Backend()
    assert (
        signal_batch.measure(
            zero, OfflineClient(interrupt=0), groups, SCALE, cache=tmp_path, rows_per_call=4
        )
        == expected
    )
    assert not zero.ledger


def test_resume_with_gaps_and_legacy_cache(tmp_path):
    groups = panels(3)
    legacy = tmp_path / "legacy"
    expected = signal_run.measure(Backend(), OfflineClient(), groups, SCALE, cache=legacy)
    cache = tmp_path / "resumed"
    for name in ("0000-4.json", "0001-0.json", "0002-4.json"):
        item = read(legacy / "correct" / name)
        item.pop("binding", None)
        write(cache / "correct" / name, item)
    client = OfflineClient()
    actual = signal_batch.measure(Backend(), client, groups, SCALE, cache=cache)
    assert actual == expected and client.calls == [12, 24, 24]
    # Existing readers must also accept newly written four-row shards.
    assert (
        signal_run.measure(Backend(), OfflineClient(interrupt=0), groups, SCALE, cache=cache)
        == expected
    )
    path = cache / "correct/0000-0.json"
    item = read(path)
    item["predictions"][0][0] += 1
    write(path, item)
    with pytest.raises(ValueError, match="changed signal"):
        signal_batch.measure(Backend(), OfflineClient(interrupt=0), groups, SCALE, cache=cache)


@pytest.mark.parametrize("change", ["panel", "model", "scale"])
def test_cache_bound_to_measurement(tmp_path, change):
    backend, groups = Backend(), panels(1)
    kwargs = {"cache": tmp_path, "treatments": ("correct",)}
    signal_batch.measure(backend, OfflineClient(), groups, SCALE, **kwargs)
    client = OfflineClient(interrupt=0, model_id="another" if change == "model" else "test")
    if change == "panel":
        groups[0]["rows"][0]["changes"][0] += 3
    scale = SCALE * 2 if change == "scale" else SCALE
    with pytest.raises(ValueError, match="configuration changed"):
        signal_batch.measure(backend, client, groups, scale, **kwargs)


def test_no_partial_cache_on_truncated_output(tmp_path):
    client = OfflineClient()
    forward = client.forward

    def truncated(data, loss_fn):
        result = forward(data, loss_fn)
        result.result().loss_fn_outputs.pop()
        return result

    client.forward = truncated
    backend = Backend()
    with pytest.raises(ValueError, match="number"):
        signal_batch.measure(backend, client, panels(2), SCALE, cache=tmp_path)
    assert len(backend.ledger) == 1 and not (tmp_path / "correct").exists()


def test_reject_invalid_options_before_submission():
    for kwargs in (
        {"rows_per_call": 0},
        {"rows_per_call": 6},
        {"treatments": ()},
        {"treatments": ("correct", "correct")},
        {"treatments": ("unknown",)},
    ):
        with pytest.raises(ValueError):
            signal_batch.measure(Backend(), OfflineClient(interrupt=0), panels(1), SCALE, **kwargs)
