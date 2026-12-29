"""Check first-pass continuity and the independent retry path in isolation."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

if __name__ != "__main__" and os.environ.get("HACK_AF_PREDICTOR_TESTS") != "1":
    raise unittest.SkipTest("Run predictor regressions in the isolated NumPy runner")

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "submission" / "predict.py"
SPEC = importlib.util.spec_from_file_location("gap_predict", SOURCE)
predict = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predict)


class HelixGapTests(unittest.TestCase):
    def test_both_sites_must_pay_the_threshold(self):
        scores = np.array([0., .30, .30, 0.])
        self.assertEqual(predict.first_pass_labels("AAAA", "HCCH", scores), "HHHH")
        for i in (1, 2):
            weak = scores.copy()
            weak[i] = .29
            self.assertEqual(predict.first_pass_labels("AAAA", "HCCH", weak), "HCCH")

    def test_keep_special_residues_other_boundaries_and_longer_gaps(self):
        for seq in ("AAGA", "AAPA", "AGAA", "APAA"):
            self.assertEqual(predict.first_pass_labels(seq, "HCCH", np.ones(4)), "HCCH")
        for labels in ("HCCCH", "HCCCCH", "ECCH", "HCCE", "CCH", "HCC"):
            result = predict.first_pass_labels("A"*len(labels), labels, np.ones(len(labels)))
            self.assertEqual(result, labels)

    def test_multiple_gaps_are_independent(self):
        labels = "HHHCCHHHCCHHHCCHHH"
        scores = np.ones(len(labels))
        scores[8] = 0.
        result = predict.first_pass_labels("A"*len(labels), labels, scores)
        self.assertEqual(result, "H"*8 + "CC" + "H"*8)

    def test_original_blocks_and_retry_survive(self):
        labels = "H"*6 + "CC" + "H"*6
        sequence = "A"*len(labels)
        proposal = predict.first_pass_labels(sequence, labels, np.ones(len(labels)))
        # Accept the first block, reject all 12 ranked continuations, accept retry.
        with patch.object(predict, "candidates", wraps=predict.candidates) as draws, \
             patch.object(predict, "clear", side_effect=[True] + [False]*12 + [True]):
            predict.build(sequence, labels, np.random.default_rng(42), proposal)
        self.assertEqual([(c.args[1], c.args[3]) for c in draws.call_args_list],
                         [("H"*6, 0), ("H"*8, 0), ("CC" + "H"*6, 1)])


if __name__ == "__main__":
    unittest.main()
