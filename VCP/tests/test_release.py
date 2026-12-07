"""Check the published task scores and the PC3 evaluation split."""
import unittest

import numpy as np
import torch

from downstream.pc3 import evaluate as pc3
from downstream.u2os import evaluate as u2os
from model import load_v27
from model.train import TRAINING_INPUTS


class ReleaseTests(unittest.TestCase):
    def test_pc3_scores_and_split(self):
        torch.set_num_threads(2)
        model, _ = load_v27()
        reference = (
            ("chemical", "drug_holdout", 64, 32, [0.08260757, 0.00554478, 0.08254542]),
            ("genetic", "gene_target_holdout", 48, 24, [0.13245106, 0.01662949, 0.10572642]),
        )
        with np.load(pc3.INPUTS) as test, np.load(TRAINING_INPUTS) as train:
            np.testing.assert_array_equal(test["genes"], train["genes"])
            for domain, task, rows, groups, scores in reference:
                measured = set(test["subset_row"][test["task"] == task])
                for block in ("A", "T"):
                    self.assertTrue(measured.isdisjoint(train[f"{domain}/{block}/row"]))
                value = pc3.evaluate(model, test, task, "cpu")
                self.assertEqual((value["rows"], value["groups"]), (rows, groups))
                actual = [value[k] for k in ("forward_mse", "recovery_mse", "cycle_mse")]
                np.testing.assert_allclose(actual, scores, atol=1e-6, rtol=0)

    def test_u2os_scores(self):
        reference = [(18, 0.88080845, 0.89530237), (5, 0.87808894, 0.89604617),
                     (6, 0.77220587, 0.79098425)]
        with np.load(u2os.HERE / "panels.npz") as data:
            for panel, (count, copy, blend) in zip(u2os.PANELS, reference):
                fields = ("delta", "mask", "cell", "perturbation", "hours", "log_dose")
                delta, *other = [data[f"{panel}_{field}"] for field in fields]
                n, copy_score, blend_score = u2os.evaluate(delta.astype(np.float32), *other)
                self.assertEqual(n, count)
                np.testing.assert_allclose([copy_score, blend_score], [copy, blend], atol=1e-6, rtol=0)
