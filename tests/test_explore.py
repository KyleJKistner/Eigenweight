from wsp.common import digest, write
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
import tinker

from wsp import effect_fit as fit, effects_data as dataset
from wsp.common import read
from wsp.subject import Subject
from wsp.tinker_backend import Config, Backend


@pytest.fixture(scope="module")
def tiny():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject("tiny", batch_size=16, max_new_tokens=1)
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def data(tiny, tmp_path_factory):
    root = tmp_path_factory.mktemp("experiments")
    tr, dev = dataset.local_blocks(tiny, root, dict(subject="tiny"), seed=478, train=1, dev=1)
    return root, tr, dev


def test_collection(data, tiny):
    root, tr, dev = data
    assert len(tr) == len(dev) == 36
    assert {r["source"] for r in tr} == {"random", "guided", "control"}
    assert sum(r["ood"] for r in dev) == 16
    assert all(r["exploratory"] for r in tr + dev)
    assert {r["request_id"] for r in tr}.isdisjoint(r["request_id"] for r in dev)

    def coordinates(rows):
        return {(r["layer"], k) for r in rows for k in r["columns"]}

    assert coordinates(tr).isdisjoint(coordinates(dev))
    for row in tr + dev:
        for e in row["examples"]:
            assert e["before"] == e["repeat_before"] and e["after"] == e["repeat_after"]
            if row["source"] == "control":
                assert e["before"] == e["after"]
        if row["source"] != "control":
            assert set(row["evidence"]) == set(fit.FIELDS)
            assert len(row["evidence"]["gate"]) == 12 * row["k"]
    assert dataset.local_blocks(tiny, root, dict(subject="tiny"), 478, 1, 1) == (tr, dev)


def test_receipt_rejects_modified_row(data, tmp_path):
    import shutil

    original, _, _ = data
    root = tmp_path / "data"
    shutil.copytree(original, root)
    file = next(root.glob("block-*/train-*.json"))
    x = read(file)
    x["rows"][0]["examples"][0]["after"] += 1
    write(file, x)
    with pytest.raises(ValueError, match="changed measurement"):
        dataset.load_rows(root)


def test_heldout_inputs_and_mask(data):
    _, tr, dev = data
    with pytest.raises(ValueError):
        fit.targets(dev[:1])
    with pytest.raises(ValueError):
        fit.targets(tr[8:9])
    b = Backend(Config(), service=object())
    original = tr[0]
    edited = deepcopy(original)
    edited["examples"][0].update(before=2e7, after=3e8, edited_hit=False, answer="NOT AN INPUT")
    assert fit.observable(edited) == fit.observable(original)
    tok = b.fmt.tokenizer
    x = fit.observable(original)
    ids, pos = fit.encode(tok, x)
    for i in [0, 5, 11]:
        temp = deepcopy(x)
        temp["examples"][i]["prompt"] += " uniquely identified example"
        other, where = fit.encode(tok, temp)
        assert ids[: pos[i] + 1] != other[: where[i] + 1]
        if i:
            assert ids[: pos[i - 1] + 1] == other[: where[i - 1] + 1]
    ds, where, _ = fit.batch(b, [x])
    lp = torch.zeros(len(ids), 2, requires_grad=True)
    loss, _ = fit.loss_callback(torch.ones((1, len(pos))), where)(ds, [lp])
    loss.backward()
    assert torch.where(lp.grad[:, 0] != 0)[0].tolist() == pos
    assert torch.equal(lp.grad[:, 0], -lp.grad[:, 1])


def test_shape_matched_shuffle(data):
    rows = [r for r in data[2] if r["k"]]
    keys = fit.shuffled(rows, 312)
    assert sorted(keys) == list(range(len(rows)))
    for i, j in enumerate(keys):
        a, b = rows[i], rows[j]
        assert a["request_id"] != b["request_id"]
        assert a["evidence"] != b["evidence"]
        assert all(a[k] == b[k] for k in ["k", "source", "ood"])


class Stub:
    def __init__(self):
        self.steps = 0

    def forward_backward_custom(self, data, callback):
        loss, metrics = callback(
            data, [torch.zeros((d.model_input.length, 2), requires_grad=True) for d in data]
        )
        loss.backward()
        return NS(result=lambda: NS(metrics=metrics))

    def optim_step(self, optimizer):
        self.steps += 1
        return NS(result=lambda: NS())

    def save_state(self, name, ttl_seconds):
        return NS(result=lambda: NS(path=name))

    save_weights_for_sampler = save_state

    def forward(self, data, objective):
        out = [
            dict(
                logprobs=tinker.types.TensorData.from_torch(torch.zeros((d.model_input.length, 2)))
            )
            for d in data
        ]
        return NS(result=lambda: NS(loss_fn_outputs=out))


def test_exploratory_run_is_separate(data, tmp_path):
    _, tr, dev = data
    backend = Backend(Config(), service=object(), out=tmp_path)
    client = Stub()
    backend.new = lambda *args, **kwargs: client
    opts = dict(batch_size=8, epochs=1)
    report = fit.fit(backend, tr, dev, tmp_path, **opts)
    assert report["study"] == "exploratory"
    assert client.steps == 4
    assert report["metrics"]["zero"] == report["metrics"]["inkling"]
    assert fit.fit(backend, tr, dev, tmp_path, **opts) == report
    with pytest.raises(ValueError):
        fit.fit(backend, tr, dev, tmp_path, epochs=2)
    changed = deepcopy(dev)
    changed[0]["examples"][0]["source"] = tr[0]["examples"][0]["source"]
    with pytest.raises(ValueError, match="overlap"):
        fit.fit(backend, tr, changed, tmp_path / "conflict", **opts)


def test_predictions_are_bound_to_the_measured_inputs_and_run(data, tmp_path):
    from wsp.repeat import forecasts, reproduce
    import shutil

    root, train, dev = data
    write(tmp_path / "experiment.json", dict(train=digest(train), dev=digest(dev)))
    path = tmp_path / "predictions.json"
    write(
        path,
        dict(ids=[r["id"] for r in dev if r["family"] != "identity"], predictions={"base": []}),
    )
    assert forecasts([path], train, dev) == {"base": []}
    corrupted = deepcopy(dev)
    corrupted[0]["factor"] += 0.1
    with pytest.raises(ValueError, match="different measurements"):
        forecasts([path], train, corrupted)
    copied = tmp_path / "copied"
    shutil.copytree(root, copied)
    with pytest.raises(ValueError, match="cached"):
        reproduce(root, copied)


def test_real_zero_change_and_aggregate_baselines(data):
    from wsp.effect_stats import compare

    _, train, dev = data
    pred = [[0.0] * len(r["examples"]) for r in dev]
    stats = compare(train, dev, {"shuffled": pred})
    assert stats["paired"]["shuffled"]["zero"]["per_example"]["mae"]["ci95"] is None
    moved = deepcopy(train)
    for r in moved:
        r["examples"][:8] = r["examples"][:8][::-1]
    expected = compare(moved, dev, {"shuffled": pred})
    for method in ["metadata_ridge", "summary_ridge", "train_mean"]:
        assert expected["metrics"][method]["per_example"]["mae"] == pytest.approx(
            stats["metrics"][method]["per_example"]["mae"]
        )


def test_repair_never_trains_unverified_actions(tmp_path):
    from wsp.explore import learn_repair

    write(tmp_path / "design.json", dict(exploratory=True))
    write(tmp_path / "prompts.json", [dict(id="dev", text="held")])
    write(
        tmp_path / "demonstrations.json",
        dict(
            rows=[dict(request_id="t", split="train", action="malformed")],
            summary=dict(verified_repairs=1),
            attempts=[dict(id="t", verified_repair=True, action="proved")],
        ),
    )
    with pytest.raises(ValueError, match="unverified"):
        learn_repair(None, tmp_path, tmp_path / "invalid")


def test_grade_frozen_predictions_against_an_independent_repeat(data, tiny, tmp_path):
    from wsp.repeat import score_repeat, _key

    root, train, dev = data
    other = tmp_path / "repeat"
    dataset.local_blocks(tiny, other, dict(subject="tiny"), 478, 1, 1)
    write(tmp_path / "experiment.json", dict(train=digest(train), dev=digest(dev)))
    path = tmp_path / "predictions.json"
    held = [r for r in dev if r["family"] != "identity"]
    write(
        path,
        dict(
            ids=[r["id"] for r in held],
            predictions={"frozen": [[0.0] * len(r["examples"]) for r in held]},
        ),
    )
    result = score_repeat(root, other, [path])
    scores = result["comparison"]["metrics"]
    assert scores["zero"] == scores["frozen"]
    assert not result["audit"]["dev"]["unmatched_ids"]
    assert _key(dev[0]) != _key(dict(dev[0], factor=3.0))
    with pytest.raises(ValueError, match="independent run"):
        score_repeat(root, root, [path])
