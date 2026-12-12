"""Network-free checks. No model weights or ML client required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
from wsp.signal_report import budget

from wsp import tasks
from wsp.common import digest, read, write
from wsp.interface import down
from wsp.panels import QWEN_SHA
from wsp.weight_signal import (
    SIZES,
    design,
    encode,
    probes,
    inputs,
    partners,
    targets,
    compare,
    panel,
    validate,
)
from wsp.signal_report import repeatability, norm_baseline, report
from wsp.signal_run import collect, load, schedule


class FakeSubject:
    def __init__(self):
        self.calls = 0

    def shapes(self):
        return {
            down(i).replace("down_proj", role + "_proj"): (1024, 3072)
            if role == "down"
            else (3072, 1024)
            for i in range(28)
            for role in ("gate", "up", "down")
        }

    def read(self, name, r, r1, c, c1):
        v = np.arange(1024) + r + c
        return ((v % 23 - 11) * (1 + (r + c) % 5)).reshape(r1 - r, c1 - c)

    def margins(self, cases, patch=None):
        self.calls += 1
        if not patch:
            return [3.0] * 12
        change = 0.01 * (1 + patch[0]["columns"][0] % 100)
        return [3.0 + change] * 8 + [3.0 - change] * 4


class FakeRemote:
    def __init__(self):
        self.worker = FakeSubject()
        self.machine = {"subject": QWEN_SHA, "rendering": "chat"}

    def call(self, method, **opts):
        if method == "rendering":
            return self.machine
        self.opts = {k: opts[k] for k in ("split", "start")}
        self.groups = [panel(self.worker, opts["split"], opts["start"] + i) for i in range(8)]
        return digest(self.groups)

    def download(self, remote, folder):
        write(Path(folder) / "settings.json", dict(machine=self.machine, **self.opts))
        write(Path(folder) / "panels.json", self.groups)


def fixture():
    with patch.dict(sys.modules, {"wsp.patches": SimpleNamespace(InvalidPatch=ArithmeticError)}):
        return panel(FakeSubject(), "train", 0)


class Checks(unittest.TestCase):
    def test_capacity(self):
        with TemporaryDirectory() as tmp:
            end = budget(Path(tmp))["forecast"][8192]
            self.assertEqual(end["cumulative_optimizer_steps"], 3840)
            self.assertEqual(end["validation_rows"], 24576)
            self.assertEqual(end["subject_prompt_margins"], 145152)
            self.assertEqual(end["max_position_visits"], 226492416)
            self.assertIsNone(end["projected_api_hours"])

    def test_partitions(self):
        ids, reserved = [], []
        for name, seq in design().items():
            self.assertEqual(len(seq), SIZES[name])
            for request, layer, pool in seq:
                ids.extend(c.source for c in probes(request))
                reserved.extend((layer, u) for u in pool)
        self.assertEqual(len(set(reserved)), len(reserved))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(ids), 16128)

    def test_old_and_corrected_foils(self):
        errors = []
        for task in ("carry", "substitute"):
            old, new = [], []
            for req, _, _ in design()["train"]:
                if req.task == task:
                    old.extend(tasks.panel(req, "margin", 8))
                    new.extend(probes(req)[:8])
            self.assertTrue(all(c.answer[0] != c.alternative[0] for c in old))
            self.assertTrue(all(a.answer == b.answer for a, b in zip(old, new)))
            errors.append(sum(c.answer[0] == c.alternative[0] for c in new))
        self.assertEqual(errors, [2045, 1574])

    def test_coverage(self):
        fresh = list(schedule("fresh", 8192, 0))
        repeated = list(schedule("repeat", 8192, 0))
        self.assertEqual(len(fresh), 2048)
        self.assertEqual(fresh[:256], repeated[:256])
        self.assertEqual(len({i for b in fresh for i in b}), 8192)
        self.assertEqual(len({i for b in repeated for i in b}), 1024)

    def test_only_signed_values_vary(self):
        g = fixture()
        tokenizer = SimpleNamespace(encode_ordinary=lambda s: list(s.encode()))
        real = inputs(g, tokenizer)
        masked = inputs(g, tokenizer, "masked")
        swapped = inputs(g, tokenizer, "swapped")
        self.assertEqual(len(real), 8)
        self.assertNotEqual(real, swapped)
        for a, b, c in zip(real, masked, swapped):
            sizes = [len(x["prefix_ids"]) + len(x["action_ids"]) for x in (a, b, c)]
            self.assertTrue(sizes[0] == sizes[1] == sizes[2] < 4000)
            self.assertEqual(a["action_ids"], c["action_ids"])
            segments = [bytes(x["prefix_ids"]).splitlines() for x in (a, b, c)]
            self.assertEqual(segments[0][0:2], segments[2][0:2])
            self.assertEqual(segments[0][1::2], segments[1][1::2])
            self.assertEqual(segments[0][1::2], segments[2][1::2])
            self.assertEqual(segments[1][2::2], [b"4" * 1024] * 3)
        g["rows"][0]["changes"] = [9999.0] * 12
        self.assertEqual(real, inputs(g, tokenizer))
        pairs = partners(g)
        self.assertTrue(all(i != j and pairs[j] == i for i, j in enumerate(pairs)))

    def test_sign(self):
        x = [
            dict(layer=1, unit=11, link=9, role=r, values=[1.0] * 1024)
            for r in ("gate", "up", "down")
        ]
        a = encode(x)
        x[2]["values"] = [-1.0] * 1024
        b = encode(x)
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])

    def test_integrity(self):
        g = fixture()
        validate(g, "train", 0)
        with self.assertRaises(ValueError):
            validate(g, "dev", 0)
        g["rows"][0]["unit"] = g["rows"][1]["unit"]
        with self.assertRaises(ValueError):
            validate(g, "train", 0)

    def test_collection_and_resume(self):
        with patch.dict(
            sys.modules, {"wsp.patches": SimpleNamespace(InvalidPatch=ArithmeticError)}
        ):
            with TemporaryDirectory() as d:
                remote = FakeRemote()
                for _ in range(2):
                    collect(remote, Path(d), "train", 8)
                rows = load(Path(d), "train", 8)
                self.assertEqual(len(rows), 8)
                self.assertEqual(remote.worker.calls, 72)
                p = Path(d) / "train/0000.json"
                data = read(p)
                data["panels"][0]["clean"][0] = 1e6
                write(p, data)
                with self.assertRaises(ValueError):
                    load(Path(d), "train", 8)

    def test_metric(self):
        g = fixture()
        t = targets(g)
        np.testing.assert_allclose(t[:, 0], -t[:, 1])
        np.testing.assert_allclose(repeatability([g]), [1, 1])
        test = compare([g], {"correct": [t], "swapped": [t[partners(g)]]})
        self.assertTrue(np.allclose(test["correct"]["centered_mse"], 0))
        self.assertTrue(np.all(np.asarray(test["swapped"]["centered_mse"]) > 0))
        self.assertEqual(test["correct"]["picked"][0][0], max(t[:, 0]))
        self.assertTrue(np.isfinite(norm_baseline([g], [g])["mse"]).all())

    def test_paired_report(self):
        g = fixture()
        panels = [dict(g, request=f"dev-{i}", split="dev") for i in range(64)]
        y = np.stack([targets(g)] * 64)
        training = [g] * 256
        with (
            TemporaryDirectory() as tmp,
            patch("wsp.signal_report.load", side_effect=[panels, training]),
        ):
            for arm, prediction in (("fresh", y), ("repeat", -y)):
                directory = Path(tmp) / f"{arm}-0"
                checkpoint = f"tinker://{arm}/weights/signal-2048"
                write(directory / "block-2048.json", {"checkpoint": checkpoint})
                write(directory / "train-0.json", digest(training[:128]))
                if arm == "fresh":
                    write(directory / "train-128.json", digest(training[128:]))
                predictions = {
                    "correct": prediction.tolist(),
                    "swapped": (-y).tolist(),
                    "masked": np.zeros_like(y).tolist(),
                }
                result = {
                    "ids": [p["request"] for p in panels],
                    "arm": arm,
                    "seed": 0,
                    "seen": 2048,
                    "split": "dev",
                    "predictions": predictions,
                    "prediction_hash": digest(predictions),
                    "checkpoint": checkpoint,
                    "panel_hash": digest(panels),
                    "loss": compare(panels, predictions),
                }
                write(directory / "dev-2048.json", result)
            result = report(Path(tmp), 0, 2048)
        self.assertGreater(result["by_condition"]["repeat"]["paired95"][0][0], 0)

    def test_state_machine_with_inert_clients(self):
        from dataclasses import asdict, dataclass
        from wsp import signal_run as driver

        @dataclass
        class Config:
            model: str
            allow_paid: bool
            ttl: int

        saves = []
        calls = []

        class Backend:
            def __init__(self, cfg, out):
                if cfg.allow_paid or cfg.model != driver.FREE:
                    raise AssertionError()
                self.fmt = SimpleNamespace(tokenizer=None)
                self.cfg = cfg

            def new(self, seed, state, resume):
                calls.append((state, resume))
                return self

            def save_state(self, name, ttl_seconds):
                saves.append(name)
                return SimpleNamespace(
                    result=lambda: SimpleNamespace(
                        path=name if name == "signal-1024" else f"{name}-{len(calls)}"
                    )
                )

        g = fixture()
        probe = dict(passed=True, config=asdict(Config(driver.FREE, False, 86400)))
        with (
            TemporaryDirectory() as d,
            patch.dict(
                sys.modules, {"wsp.tinker_backend": SimpleNamespace(Backend=Backend, Config=Config)}
            ),
            patch.object(driver, "load", side_effect=lambda root, split, n: [g] * n),
            patch.object(driver, "step", return_value=0.0) as stub,
            patch.object(driver, "measure", return_value={"predictions": {}}),
            patch.object(driver, "inputs", return_value=[{}] * 8),
        ):
            root = Path(d)
            driver.run(root, "fresh", 1024, 0, probe)
            self.assertEqual(stub.call_count, 256)
            with self.assertRaises(ValueError):
                driver.run(root, "fresh", 1024, 0, probe, True)
            driver.run(root, "fresh", 8192, 0, probe)
            driver.run(root, "repeat", 8192, 0, probe)
            self.assertEqual(calls, [(None, False), ("signal-1024", True), ("signal-1024", True)])
            self.assertEqual(stub.call_count, 3840)
            self.assertEqual(len(saves), 30)
            for name in ("fresh", "repeat"):
                driver.run(root, name, 8192, 0, probe, True)
            with self.assertRaises(ValueError):
                driver.run(root, "repeat", 8192, 0, probe)

    def test_loss_and_sdk_on_developer_machine(self):
        try:
            import torch
            import tinker
        except ImportError:
            self.skipTest("optional CPU check requires the project ML dependencies")
        from wsp.signal_run import _batch, _values

        tok = SimpleNamespace(encode_ordinary=lambda s: list(s.encode()))
        be = SimpleNamespace(fmt=SimpleNamespace(tokenizer=tok), cfg=SimpleNamespace(context=4096))
        data, idx, total = _batch(be, inputs(fixture(), tok)[:4])
        self.assertTrue(all(isinstance(row, tinker.Datum) for row in data))
        self.assertTrue(4 * 3072 < total <= 4 * 4096)
        logps = [torch.zeros(len(d.model_input.to_ints()), 2, requires_grad=True) for d in data]
        y = _values(logps, idx)
        self.assertEqual(tuple(y.shape), (4, 2))
        (y - 1.0).square().mean().backward()
        for t in logps:
            self.assertEqual(t.grad.count_nonzero().item(), 4)


def test_signal_checkpoint_and_early_holdout_are_isolated(tmp_path):
    import pytest

    from wsp.stages import nonconfirmatory

    assert nonconfirmatory("tinker://study/weights/signal-1024")
    with pytest.raises(ValueError, match="finish both"):
        collect(None, tmp_path, "confirm", 8)


def test_partial_prediction_replay_and_tamper(tmp_path):
    import pytest
    import torch
    from wsp.signal_run import measure

    tok = SimpleNamespace(encode_ordinary=lambda s: list(s.encode()))
    charged = []
    backend = SimpleNamespace(
        fmt=SimpleNamespace(tokenizer=tok),
        cfg=SimpleNamespace(context=4096),
        charge=lambda stage, **kw: charged.append(stage),
    )

    def forward(data, objective):
        assert objective == "cross_entropy"
        values = [
            dict(
                logprobs=SimpleNamespace(to_torch=lambda d=d: torch.zeros(d.model_input.length, 2))
            )
            for d in data
        ]
        return SimpleNamespace(result=lambda: SimpleNamespace(loss_fn_outputs=values))

    client = SimpleNamespace(forward=forward)
    groups = [fixture()]

    def run():
        return measure(backend, client, groups, np.ones(2), cache=tmp_path)

    stored = run()
    assert len(charged) == 6 and run() == stored and len(charged) == 6
    row = tmp_path / "masked" / "0000-0.json"
    rec = read(row)
    rec["predictions"][0][1] = 1e6
    write(row, rec)
    with pytest.raises(ValueError, match="changed signal readout"):
        run()


def test_train_only_signal_summary():
    import pytest
    from wsp.signal_report import inspect_train

    group = fixture()
    summary = inspect_train([group])
    assert summary["unique_units"] == 8
    assert summary["positive_panel_means"] == [8, 0]
    assert summary["negative_panel_means"] == [0, 8]
    with pytest.raises(ValueError, match="training panels"):
        inspect_train([dict(group, split="confirm")])
