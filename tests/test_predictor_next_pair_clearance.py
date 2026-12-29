"""Check that growth skips only unavoidable next-residue clashes."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

if __name__ != "__main__" and os.environ.get("HACK_AF_PREDICTOR_TESTS") != "1":
    raise unittest.SkipTest("Run predictor regressions in the isolated NumPy runner")

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "submission" / "predict.py"
SPEC = importlib.util.spec_from_file_location("next_pair_predict", SOURCE)
predict = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predict)


# The first block clears internally, but its next N would be only 1.876
# angstroms from a non-neighbor. The second block can be extended.
OPTIONS = np.array([[0, 0, 0, 8, 10], [3, 3, 3, 3, 3]])


class NextPairTests(unittest.TestCase):
    def test_every_next_state_hits_the_same_obstacle(self):
        blocks, end, axes = predict.extend(np.zeros(3), np.eye(3), OPTIONS)
        block = blocks[0]
        empty = block[:0]
        self.assertTrue(predict.clear(empty, block))
        codes = np.arange(len(predict.STATES))[:, None]
        following, _, _ = predict.extend(end[0], axes[0], codes)
        pair = following[0, 0, :2]
        self.assertFalse(predict.clear(empty, block, pair))
        for option in following:
            np.testing.assert_allclose(option[0, :2], pair)
            self.assertFalse(predict.clear(block, option))

    def test_only_the_immediate_neighbor_is_exempt(self):
        old = np.zeros((1, 4, 3))
        candidate = np.full((1, 4, 3), 10.)
        pair = np.full((2, 3), 10.)
        self.assertTrue(predict.clear(old, candidate, pair))
        for atom in range(2):
            close = pair.copy()
            close[atom] = [2., 0., 0.]
            self.assertFalse(predict.clear(old, candidate, close))
            close[atom, 0] = 2.1
            self.assertTrue(predict.clear(old, candidate, close))

    def test_build_skips_blocked_choice_only_when_growth_continues(self):
        # Fix the proposal order so ranking cannot hide the clearance decision.
        for labels, index in (("CCEEE", 0), ("CCEEEC", 1)):
            draws = [OPTIONS, np.array([[3]])]
            with patch.object(predict, "candidates", side_effect=draws) as sample, \
                    patch.object(predict, "rank", side_effect=[[0, 1], [0]]):
                coords = predict.build("A" * len(labels), labels, None)
            expected, _, _ = predict.extend(np.zeros(3), np.eye(3), OPTIONS)
            np.testing.assert_allclose(coords[:5], expected[index])
            self.assertEqual(sample.call_count, 1 if index == 0 else 2)


if __name__ == "__main__":
    unittest.main()
