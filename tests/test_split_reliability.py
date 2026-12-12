"""Deterministic raw-panel fixtures. No subject, GPU or external client."""

import json
import unittest

import numpy as np

from wsp import precision, split_reliability as audit, weight_signal
from wsp.common import digest


def panel(index, values):
    request, layer, units = weight_signal.design()["dev"][index]
    cases = precision.expanded_cases(request, values.shape[1])
    return dict(
        request=request.id,
        index=index,
        split="dev",
        task=request.task,
        protected=request.protected,
        layer=layer,
        case_hash=digest(cases),
        clean=[0.0] * len(cases),
        rejected=[],
        rows=[
            dict(
                unit=u,
                rms=[1.0] * 3,
                directions=["4" * 1024] * 3,
                changes=values[i].ravel().tolist(),
            )
            for i, u in enumerate(units[:8])
        ],
    )


def cohort():
    rng = np.random.default_rng(11)
    return [panel(i, rng.standard_normal((8, 4, 12))) for i in (9, 2, 15)]


class SplitReliabilityChecks(unittest.TestCase):
    def test_balanced_masks(self):
        def masks(idx=2, channel="target"):
            return audit._partitions(("dev", idx), channel, 2, 16, 81, 774)

        a = masks()
        self.assertEqual(a.shape, (81, 16))
        self.assertEqual(a.dtype, np.dtype(bool))
        self.assertTrue((a.sum(axis=1) == 8).all())
        self.assertGreater(len(np.unique(a, axis=0)), 1)
        np.testing.assert_equal(a, masks())
        self.assertFalse(np.array_equal(a, masks(idx=3)))
        self.assertFalse(np.array_equal(a, masks(channel="protected")))

    def test_random_matches_explicit_correlations(self):
        groups = cohort()
        draws = 31
        result = audit.analyze(groups, draws=draws)
        ids, values = precision._cohort(groups)
        # Independent reference: select the same stimulus positions in each
        # candidate and concatenate centered paired vectors only after selection.
        vectors = values[:, :, :3, 8:].reshape(len(groups), 8, 12)
        masks = [audit._partitions(key, "protected", 3, 12, draws, 774) for key, _ in ids]
        pooled, equal = [], []
        for draw in range(draws):
            pairs = []
            for matrix, choices in zip(vectors, masks, strict=True):
                mask = choices[draw]
                a = matrix[:, mask].mean(1)
                b = matrix[:, ~mask].mean(1)
                pairs.append([a - a.mean(), b - b.mean()])
            pooled.append(np.corrcoef(np.concatenate(pairs, axis=1))[0, 1])
            equal.append(np.mean([np.corrcoef(pair)[0, 1] for pair in pairs]))
        report = result["by_folds"]["3"]["protected"]
        self.assertEqual(report["cases_per_half"], 6)
        for name, expected in (("pooled", pooled), ("equal_panel", equal)):
            self.assertEqual(report[name]["valid_draws"], draws)
            np.testing.assert_allclose(
                [report[name][p] for p in ("p10", "median", "p90")],
                np.quantile(expected, [0.1, 0.5, 0.9]),
            )

    def test_alternating_matches_existing_diagnostic_and_omissions(self):
        groups = cohort()
        result = audit.analyze(groups, draws=50)
        self.assertEqual(result, audit.analyze(groups[::-1], draws=50))
        self.assertNotEqual(
            result["by_folds"], audit.analyze(groups, draws=50, seed=775)["by_folds"]
        )
        self.assertEqual(list(result["by_folds"]), ["1", "2", "3", "4"])
        expected = precision.reliability(groups)["by_folds"]
        for k, block in result["by_folds"].items():
            actual = [block[c]["pooled"]["alternating"] for c in result["outcomes"]]
            np.testing.assert_allclose(actual, expected[k]["split_half_correlation"])
        for omitted in groups:
            partial = precision.reliability([g for g in groups if g is not omitted])["by_folds"]
            for k, block in result["by_folds"].items():
                actual = [
                    block[c]["pooled"]["alternating_leave_one_out"][str(omitted["index"])]
                    for c in result["outcomes"]
                ]
                np.testing.assert_allclose(actual, partial[k]["split_half_correlation"])
        json.dumps(result, allow_nan=False)

    def test_equal_panel_influence_and_constants(self):
        x = np.arange(8.0)[:, None, None] * np.ones((8, 1, 12))
        y = x.copy()
        y[:, :, 1::2] *= -1
        groups = [panel(1, x * 1e12), panel(2, y), panel(3, x * 0)]
        report = audit.analyze(groups, draws=32)["by_folds"]
        self.assertEqual(list(report), ["1"])
        stats = report["1"]["target"]
        self.assertAlmostEqual(stats["pooled"]["alternating"], 1.0)
        self.assertAlmostEqual(stats["equal_panel"]["alternating"], 0.0)
        self.assertEqual(stats["equal_panel"]["alternating_defined_panels"], 2)
        for name in ("pooled", "equal_panel"):
            self.assertAlmostEqual(stats[name]["alternating_leave_one_out"]["1"], -1.0)
            self.assertAlmostEqual(stats[name]["alternating_leave_one_out"]["2"], 1.0)
        constant = audit.analyze(groups[-1:], draws=4)
        for name in ("pooled", "equal_panel"):
            summary = constant["by_folds"]["1"]["protected"][name]
            self.assertIsNone(summary["alternating"])
            self.assertIsNone(summary["alternating_leave_one_out"]["3"])
            self.assertEqual(summary["valid_draws"], 0)
            self.assertIsNone(summary["median"])
        json.dumps(constant, allow_nan=False)

    def test_reject_bad_measurements_and_arguments(self):
        groups = cohort()
        for kwargs in (dict(draws=0), dict(draws=True), dict(seed=1.25)):
            with self.assertRaises(ValueError):
                audit.analyze(groups, **kwargs)
        with self.assertRaises(ValueError):
            audit.analyze(groups + groups, draws=1)
        groups[-1]["case_hash"] = "stale"
        with self.assertRaises(ValueError):
            audit.analyze(groups, draws=1)


if __name__ == "__main__":
    unittest.main()
