"""Regression checks for original-flow isolation and conformal accounting."""

import json
import unittest

import numpy as np

from revision import sample_training, split_data
from revision_data import CLASSES
from revision_metrics import conformal_sets, evaluate


class RevisionTests(unittest.TestCase):
    def test_grouped_partition_and_smote_keep_original_validators(self):
        n_per_class = 100
        labels = np.repeat(np.arange(len(CLASSES)), n_per_class)
        scenarios = [(name, i) for i, name in enumerate(CLASSES)] + [("DDoS held", 1)]
        groups = labels.copy()
        groups[100:120] = 6
        config = {"holdouts": {"capture": ["DDoS held"]}, "calibration_fraction_of_development": .2}
        train, calibration, test = split_data(labels, groups, scenarios, config, 42, "capture")
        np.testing.assert_array_equal(test, np.arange(100, 120))
        self.assertFalse(np.intersect1d(train, calibration).size)
        # The first feature is an original row ID. Interpolated IDs must stay
        # inside the range of the original fitting rows for their class.
        x = np.arange(len(labels), dtype=np.float32)[:, None]
        x_fit, y_fit = sample_training(x, labels, train, {"DDoS": 80, "MITM": 95}, 5, 42)
        np.testing.assert_array_equal(x_fit[:len(train)], x[train])
        np.testing.assert_array_equal(y_fit[:len(train)], labels[train])
        self.assertEqual(np.bincount(y_fit)[1], 80)
        self.assertEqual(np.bincount(y_fit)[3], 95)
        for label in (1, 3):
            originals = x[train[labels[train] == label]]
            sampled = x_fit[y_fit == label]
            self.assertGreaterEqual(sampled.min(), originals.min())
            self.assertLessEqual(sampled.max(), originals.max())

    def test_label_conditional_ranks_include_ties_and_use_infinite_threshold(self):
        labels = np.array([0] * 40 + [1] * 19 + [2])
        calibration = np.zeros((len(labels), len(CLASSES)))
        calibration[:, 5] = .9  # top label is irrelevant to category choice
        calibration[:39, 0] = .4
        calibration[39, 0] = .1
        calibration[40:59, 1] = .2
        test = np.array([[.4, .19, 0, 0, 0, .41], [.39, .2, 0, 0, 0, .41]])
        sets, thresholds, counts = conformal_sets(calibration, labels, test, .05, True)
        self.assertEqual(counts[:3], [40, 19, 1])
        self.assertIsNone(thresholds[2])
        np.testing.assert_array_equal(sets[:, :3], [[True, False, True], [False, True, True]])

    def test_empty_sets_are_misses_before_fallback(self):
        labels = np.repeat(np.arange(len(CLASSES)), 20)
        calibration = np.full((len(labels), len(CLASSES)), .04)
        calibration[np.arange(len(labels)), labels] = .8
        probabilities = np.array([
            [.9, .02, .02, .02, .02, .02],
            [.6, .08, .08, .08, .08, .08],
            [.6, .08, .08, .08, .08, .08],
            [.3, .14, .14, .14, .14, .14],
        ])
        truth = np.array([0, 0, 1, 2])
        scenarios = [(name, label) for label, name in enumerate(CLASSES)]
        config = {"alpha": .05, "fallback_min_probability": .55, "calibration_bins": 15}
        result = evaluate(calibration, labels, probabilities, truth, truth, scenarios, config, True)
        json.dumps(result, allow_nan=False)
        overall = result["overall"]
        self.assertEqual(overall["raw_coverage"], .25)
        self.assertEqual(overall["raw_empty_rate"], .75)
        self.assertEqual(overall["fallback_rate"], .5)
        self.assertEqual(overall["fallback_accuracy"], .5)
        self.assertEqual(overall["final_coverage"], .5)
        self.assertEqual(overall["final_empty_rate"], .25)


if __name__ == "__main__":
    unittest.main()
