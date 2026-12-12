"""Exercise probe expansion and paired diagnostics with an inert subject."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wsp import precision, weight_signal
from wsp.common import digest
from wsp.interface import down
from wsp.rendering import ChatSubject
from wsp.signal_report import repeatability


class InvalidPatch(ValueError):
    pass


class Subject:
    def __init__(self, reject=()):
        self.reject = set(reject)
        self.batches = []
        self.reads = []

    def shapes(self):
        return {
            down(i).replace("down_proj", role + "_proj"): (1024, 3072)
            if role == "down"
            else (3072, 1024)
            for i in range(28)
            for role in ("gate", "up", "down")
        }

    def read(self, name, r, r1, c, c1):
        self.reads.append(name)
        x = np.arange(1024) + r + c
        return (x % 13 - 6).reshape(r1 - r, c1 - c)

    def margins(self, cases, patch=None):
        self.batches.append(cases)
        clean = np.arange(len(cases), dtype=float)
        if patch is None:
            return clean.tolist()
        (op,) = patch
        (unit,) = op["columns"]
        if op["op"] != "scale" or op["factor"] != 0.5:
            raise AssertionError("unexpected intervention")
        if unit in self.reject:
            raise InvalidPatch("too large")
        # Distinct candidate and block effects make role mixing observable.
        return (clean + (1 + unit) * (1 + clean // 12) * np.where(clean % 12 < 8, 1, -2)).tolist()


class PrecisionChecks(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(
            sys.modules, {"wsp.patches": SimpleNamespace(InvalidPatch=InvalidPatch)}
        )
        modules.start()
        self.addCleanup(modules.stop)

    def test_case_partition(self):
        sources = set()
        for split in ("train", "dev"):
            for req, _, _ in weight_signal.design()[split]:
                cases = precision.expanded_cases(req)
                self.assertEqual(cases[:12], weight_signal.probes(req))
                self.assertEqual(len(cases), 48)
                sources.update(c.source for c in cases)
        self.assertEqual(len(sources), 48 * (1024 + 64))
        for req, _, _ in weight_signal.design()["confirm"]:
            self.assertTrue(sources.isdisjoint(c.source for c in weight_signal.probes(req)))

    def test_stable_expansion_and_foils(self):
        for req, _, _ in weight_signal.design()["dev"][:4]:
            cases = precision.expanded_cases(req, 4)
            self.assertEqual(cases[:24], precision.expanded_cases(req, 2))
            for i, c in enumerate(cases):
                skill = req.task if i % 12 < 8 else req.protected
                self.assertNotEqual(c.answer, c.alternative)
                if skill in ("carry", "nocarry"):
                    delta = -10 if skill == "carry" else 10
                    self.assertEqual(int(c.alternative), int(c.answer) + delta)
                elif skill == "substitute":
                    self.assertEqual(c.alternative, c.prompt[-6:-1])
                elif skill == "copy":
                    self.assertEqual(sum(a != b for a, b in zip(c.answer, c.alternative)), 1)

    def test_compatible_first_panel_and_rejections(self):
        req, _, units = weight_signal.design()["train"][0]
        subject = Subject(units[:2])
        group = precision.expanded_panel(ChatSubject(subject), "train", 0)
        precision.validate(group, "train", 0)
        self.assertEqual(len(subject.batches), 11)
        self.assertTrue(all(len(x) == 48 for x in subject.batches))
        self.assertTrue(subject.batches[0][0].prompt.startswith("<|im_start|>user"))
        self.assertEqual(group["case_hash"], digest(precision.expanded_cases(req)))
        self.assertEqual(len(subject.reads), 24)
        self.assertEqual([r["unit"] for r in group["rows"]], list(units[2:10]))
        original = weight_signal.panel(Subject(units[:2]), "train", 0)
        self.assertEqual(precision.expanded_panel(Subject(units[:2]), "train", 0, 1), original)
        for half in (None, 0, 1):
            np.testing.assert_equal(
                precision.targets(group, 1, half), weight_signal.targets(original, half)
            )
        np.testing.assert_equal(precision.targets(group), 2.5 * weight_signal.targets(original))
        with self.assertRaisesRegex(ValueError, "too few legal"):
            precision.expanded_panel(Subject(units), "train", 0)

    def test_reliability(self):
        groups = [precision.expanded_panel(Subject(), "dev", i) for i in range(2)]
        results = precision.reliability(groups)
        self.assertEqual(results["panels"], 2)
        metrics = results["by_folds"]
        self.assertEqual(metrics["4"]["cases_per_panel"], [32, 16])
        original = [weight_signal.panel(Subject(), "dev", i) for i in range(2)]
        np.testing.assert_allclose(metrics["1"]["split_half_correlation"], repeatability(original))
        np.testing.assert_allclose(metrics["2"]["replicate_correlation"], [1, 1])
        self.assertIsNone(metrics["3"]["replicate_correlation"])
        self.assertEqual(metrics["4"]["zero_change_fraction"], [0, 0])
        # Whole-fold inversion flips replicate correlation but leaves half agreement intact.
        for group in groups:
            for row in group["rows"]:
                row["changes"][12:24] = [-x for x in row["changes"][12:24]]
        metrics = precision.reliability(groups)["by_folds"]
        np.testing.assert_allclose(metrics["1"]["replicate_correlation"], [-1, -1])
        np.testing.assert_allclose(metrics["2"]["split_half_correlation"], [1, 1])

    def test_precision_pairing_centering_and_degenerate_data(self):
        ref = [precision.expanded_panel(Subject(), "dev", i) for i in range(2)]
        short = [weight_signal.panel(Subject(), "dev", i) for i in (1, 0)]
        for group in short:
            for row in group["rows"]:
                row["changes"] = [x + 7 for x in row["changes"]]
        result = precision.compare_precision(ref, short)
        self.assertEqual((result["reference_folds"], result["measured_folds"]), (4, 1))
        self.assertEqual(list(result["by_folds"]), ["1"])
        first = result["by_folds"]["1"]
        np.testing.assert_allclose(first["centered_correlation"], [1, 1])
        self.assertEqual(first["relative_centered_rmse"], [0, 0])
        self.assertEqual(first["mean_bias"], [7, 7])
        for group in short:
            for row in group["rows"]:
                row["changes"] = [0.0] * 12
        result = precision.compare_precision(ref, short)["by_folds"]["1"]
        self.assertEqual(result["centered_correlation"], [None, None])
        self.assertEqual(result["measured_zero_fraction"], [1, 1])
        self.assertEqual(result["relative_centered_rmse"], [1, 1])
        zero = precision.compare_precision(short, short)["by_folds"]["1"]
        self.assertEqual(zero["relative_centered_rmse"], [None, None])
        json.dumps(precision.reliability(short), allow_nan=False)

    def test_inconsistent_evidence_rejected(self):
        group = precision.expanded_panel(Subject(), "train", 0)
        for value in (0, -1, 2.2, True):
            with self.assertRaises(ValueError):
                precision.expanded_panel(Subject(), "train", 0, value)
        for split, index in (("confirm", 0), ("dev", -1), ("train", 1024)):
            with self.assertRaises(ValueError):
                precision.expanded_panel(Subject(), split, index)
        bad = deepcopy(group)
        bad["rows"][2]["changes"][-1] = float("inf")
        baseline = deepcopy(group)
        baseline["clean"][-1] = float("nan")
        for row in (bad, baseline, dict(group, case_hash="wrong")):
            with self.assertRaises(ValueError):
                precision.validate(row, "train", 0)
        with self.assertRaises(ValueError):
            precision.reliability([group, group])
        with self.assertRaises(ValueError):
            precision.targets(group, 5)
        unit = weight_signal.design()["train"][0][2][0]
        alternate = precision.expanded_panel(Subject([unit]), "train", 0)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            precision.compare_precision([group], [alternate])


if __name__ == "__main__":
    unittest.main()
