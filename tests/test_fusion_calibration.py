from __future__ import annotations

import unittest

from scripts.calibrate_fusion_qa import _calibrate


class FusionCalibrationTests(unittest.TestCase):
    def test_high_issue_metric_selects_separating_threshold(self) -> None:
        result = _calibrate(
            [0.08, 0.12, 0.62, 0.81],
            [False, False, True, True],
            issue_when="high",
            minimum_recall=0.80,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 1.0)
        self.assertGreater(result["threshold"], 0.12)
        self.assertLess(result["threshold"], 0.62)

    def test_low_issue_metric_respects_recall_floor(self) -> None:
        result = _calibrate(
            [0.15, 0.30, 0.72, 0.88],
            [True, True, False, False],
            issue_when="low",
            minimum_recall=0.80,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertGreaterEqual(result["recall"], 0.80)


if __name__ == "__main__":
    unittest.main()
