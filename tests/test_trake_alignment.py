import unittest

import numpy as np

from src.retrieval.trake.pipeline import _monotonic_alignment


class TrakeAlignmentTest(unittest.TestCase):
    def test_alignment_preserves_event_order(self):
        scores = np.asarray([
            [0.9, 0.2, 0.1, 0.0],
            [0.1, 0.8, 0.7, 0.2],
            [0.0, 0.1, 0.3, 0.9],
        ], dtype=np.float32)
        score, rows = _monotonic_alignment(scores)
        self.assertEqual(rows, [0, 1, 3])
        self.assertAlmostEqual(score, (0.9 + 0.8 + 0.9) / 3, places=5)


if __name__ == "__main__":
    unittest.main()
