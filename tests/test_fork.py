"""Verify the smaller learning curve without network or GPU access."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wsp import fork_data as bank, fork_run as runner, tinker_backend
from wsp.common import digest, read, write
from wsp.panels import QWEN_SHA
from wsp.reader import ByteTokenizer
from wsp.weight_signal import design, targets


class Remote:
    info = dict(
        subject=QWEN_SHA,
        gpu="A100 test",
        device="cuda",
        rendering="chat",
        dtype="float16",
        batch_size=64,
    )

    def __init__(self):
        self.n = 0

    def call(self, name, **params):
        if name == "rendering":
            return self.info
        assert name == "precision"
        self.n += 1
        split, start = params["split"], params["start"]
        self.settings = bank._settings(self.info, split, start, params["dtype"])
        self.rows = []
        for i in range(start, start + 8):
            req, layer, units = design()[split][i]
            changes = np.arange(48, dtype=float)
            rows = [
                dict(
                    unit=unit,
                    rms=[float(1 + j), 2.0, 3.0],
                    directions=[str(j) * 1024] * 3,
                    changes=(changes + j).tolist(),
                )
                for j, unit in enumerate(units[:8])
            ]
            self.rows.append(
                dict(
                    index=i,
                    split=split,
                    request=req.id,
                    layer=layer,
                    task=req.task,
                    protected=req.protected,
                    case_hash=digest(bank.expanded_cases(req)),
                    clean=[0.0] * 48,
                    rows=rows,
                    rejected=[],
                )
            )
        return digest(self.rows)

    def download(self, remote, folder):
        write(Path(folder) / "settings.json", self.settings)
        write(Path(folder) / "panels.json", self.rows)


def test_folds_and_receipts(tmp_path):
    r = Remote()
    bank.collect(r, tmp_path)
    bank.collect(r, tmp_path)
    assert r.n == 4
    train, dev = bank.load(tmp_path)
    assert len(train) == 16 and len(dev) == 8
    np.testing.assert_allclose(targets(train[0])[0], [21.5, 27.5])
    row = tmp_path / "train-0000-float32.json"
    item = read(row)
    item["panels"][0]["clean"][14] = 777
    write(row, item)
    with pytest.raises(ValueError, match="measurement"):
        bank.load(tmp_path)


def test_matching():
    a, b, c = (np.asarray(runner.order(k, 5)) for k in ["shared", "repeat", "fresh"])
    assert np.all(c == b + 64) and a.shape == (8, 8)
    assert sorted(a.ravel()) == sorted(b.ravel()) == list(range(64))


def test_fork_and_recovery(tmp_path, monkeypatch):
    bank.collect(Remote(), tmp_path / "bank")
    from contextlib import contextmanager

    queue = []
    active = set()

    @contextmanager
    def session(arm):
        assert arm not in active
        active.add(arm)
        try:
            yield
        finally:
            active.remove(arm)

    class Backend:
        def __init__(self, cfg, out):
            self.fmt = NS(tokenizer=ByteTokenizer())
            self.cfg = cfg
            self.stage = out.name
            self.service = session(self.stage)

        def new(self, seed, state, resume):
            assert self.stage in active
            queue.append((self.stage, state, resume))
            return NS(save_state=lambda name, ttl_seconds: NS(result=lambda: NS(path=name)))

    def measure(b, client, groups, scale, *, treatments, **kw):
        predictions = {name: np.zeros((len(groups), 8, 2)).tolist() for name in treatments}
        return dict(
            predictions=predictions, panel_hash=digest(groups), ids=[g["request"] for g in groups]
        )

    steps = []

    def step(b, client, x, y):
        assert len(x) == 8 and y.shape == (8, 2)
        steps.append(b.stage)
        if len(steps) == 6:
            raise TimeoutError("test interrupt")
        return 0.0

    monkeypatch.setattr(tinker_backend, "Backend", Backend)
    monkeypatch.setattr(runner, "step", step)
    monkeypatch.setattr(runner, "measure", measure)
    probe = dict(config=asdict(tinker_backend.Config()), passed=True)
    with pytest.raises(ValueError, match="probe"):
        runner.fit(tmp_path, dict(probe, passed=False))
    with pytest.raises(TimeoutError):
        runner.fit(tmp_path, probe, parallel=False)
    assert not active
    runner.fit(tmp_path, probe)
    assert ("shared", "signal-fork-774-shared-4", True) in queue
    for arm in ["fresh", "repeat"]:
        assert (arm, "signal-fork-774-shared-8", True) in queue
        assert steps.count(arm) == 8
    assert len(steps) == 26
    assert not active
    before = len(queue)
    runner.fit(tmp_path, probe)
    assert len(queue) == before
    endpoint = tmp_path / "repeat" / "frozen.json"
    edit = read(endpoint)
    edit["parent"] = "foreign"
    write(endpoint, edit)
    with pytest.raises(ValueError, match="different run"):
        runner.score(tmp_path)


def test_controls_keep_labels_out_of_predictions(tmp_path):
    from copy import deepcopy
    from wsp.fork_controls import controls, _predict

    bank.collect(Remote(), tmp_path)
    train, dev = bank.load(tmp_path)
    results = controls(train, dev)
    altered = deepcopy(dev)
    altered[0]["rows"][0]["changes"] = [1e9] * 12
    for i, name in enumerate(["linear", "interactions"]):
        pred = results["models"][name]["predictions"]
        assert _predict(train, altered, bool(i)) == pred
        assert np.all(np.asarray(pred["masked"]) == 0)
        stats = results["models"][name]["by_condition"]
        for k in ("selected_mean_delta", "selected_gain_for_correct", "selected_paired95"):
            assert stats["masked"][k] == stats["zero"][k]
        assert np.max(np.abs(np.mean(pred["correct"], axis=1))) < 1e-10


def test_cpu_reference_and_layer_followup(tmp_path, monkeypatch):
    from wsp import fork_balance as secondary

    cpu = tmp_path / "cpu"
    supplement = tmp_path / "supplement"
    settings = dict(
        subject=QWEN_SHA,
        config=dict(device="cpu", dtype="float32", batch_size=64),
        rendering="chat",
        folds=4,
    )
    write(cpu / "design.json", settings)
    write(supplement / "design.json", dict(original=settings, split="dev", start=8, count=8))
    source = Remote()
    for split in ("train", "dev"):
        for start in (0, 8):
            source.call("precision", split=split, start=start, dtype="float32")
            for g in source.rows:
                i = g["index"]
                d = cpu if split == "train" or i < 8 else supplement
                write(d / (f"{i}.json" if split == "train" else f"dev-{i}.json"), dict(panel=g))

    def collect_local(path, out, dtype, counts):
        assert dtype == "float16" and counts == (("train", 8),)
        write(out / "design.json", dict(settings, config=dict(settings["config"], dtype=dtype)))
        for i in range(8):
            write(out / f"{i}.json", read(cpu / f"{i}.json"))

    monkeypatch.setattr(bank, "_collect_local", collect_local)
    bank.collect_half(None, tmp_path)
    matched = read(tmp_path / "half" / "compare.json")
    assert matched["by_folds"]["4"]["centered_rmse"] == [0, 0]
    a, b = bank.load_reference(cpu)
    cfg = tinker_backend.Config()
    primary = dict(runner.plan(a, b, cfg, 774), source="cpu")
    write(tmp_path / "design.json", primary)
    one, two, training, dev, extra = secondary.load(tmp_path)
    assert primary == one and len(training) == 16 and len(extra) == 8 and dev == b
    assert [p["layer"] for p in dev + extra] == [p["layer"] for p in training]
    for arm in runner.ARMS:
        if arm != "untrained":
            parent = None if arm == "shared" else "shared"
            write(
                tmp_path / arm / "frozen.json",
                dict(
                    parent=parent,
                    arm=arm,
                    state=arm,
                    run=digest(one),
                    updates=[dict(rows=r) for r in one["schedule"][arm]],
                ),
            )
        for folder, scope, panels in [(tmp_path, one, dev), (supplement, two, extra)]:
            predictions = {k: np.zeros((8, 8, 2)).tolist() for k in scope["treatments"][arm]}
            write(
                folder / arm / "predictions.json",
                dict(
                    arm=arm,
                    run=digest(scope),
                    seed=774,
                    ids=[g["request"] for g in panels],
                    panel_hash=digest(panels),
                    predictions=predictions,
                    prediction_hash=digest(predictions),
                    checkpoint=digest(None if arm == "untrained" else arm),
                    seen={"untrained": 0, "shared": 64, "repeat": 128, "fresh": 128}[arm],
                ),
            )
    result = secondary.score(tmp_path)
    assert result["combined"]["panels"] == 16 and result["additional"]["panels"] == 8
    from wsp.fork_summary import comparison

    comparison(tmp_path)
    diagnostics = read(tmp_path / "selection.json")["combined"]["by_model"]["fresh"]
    assert len(diagnostics["leave_one_out_gain"]) == 16
    assert diagnostics["tied_maxima"] == 16
    assert len((tmp_path / "candidates.csv").read_text().splitlines()) == 129
    altered = read(supplement / "dev-9.json")
    altered["panel"]["rows"][0]["changes"][0] += 1
    write(supplement / "dev-9.json", altered)
    with pytest.raises(ValueError):
        secondary.score(tmp_path)


def test_remote_rejects_reserved_or_unscoped_precision_shards():
    from wsp.remote import Service

    env = Service.__new__(Service)
    env.info = Remote.info
    env.chat = True
    args = dict(
        out="/content/bank-precision-test", split="train", start=0, folds=4, dtype="float32"
    )
    for override in (
        {"split": "confirm"},
        {"dtype": "float64"},
        {"start": 1},
        {"folds": 50},
        {"out": "/content/bank-test"},
    ):
        with pytest.raises(ValueError):
            env.dispatch("precision", **dict(args, **override))


def test_gpu_replay_requires_identical_visible_weights(tmp_path):
    from copy import deepcopy
    from wsp.fork_summary import rescore

    bank.collect(Remote(), tmp_path)
    _, held = bank.load(tmp_path)
    pred = np.zeros((8, 8, 2)).tolist()
    records = {
        arm: dict(
            predictions={"correct": pred}, panel_hash=digest(held), ids=[g["request"] for g in held]
        )
        for arm in runner.ARMS
    }
    records["fresh"]["predictions"].update(swapped=pred, masked=pred)
    replay = deepcopy(held)
    original = rescore(held, replay, records)
    replay[0]["rows"][0]["changes"][0] += 1000
    revised = rescore(held, replay, records)
    assert revised["forecasts"] == original["forecasts"]
    assert (
        revised["by_condition"]["fresh"]["centered_rmse"][0]
        > original["by_condition"]["fresh"]["centered_rmse"][0]
    )
    replay[0]["rows"][0]["directions"][0] = "8" * 1024
    with pytest.raises(ValueError, match="evidence"):
        rescore(held, replay, records)
