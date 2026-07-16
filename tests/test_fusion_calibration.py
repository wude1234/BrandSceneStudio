from __future__ import annotations

import unittest

from scripts.calibrate_fusion_qa import _calibrate, _oof_evaluate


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

    def test_oof_evaluation_does_not_score_on_training_fold(self) -> None:
        result = _oof_evaluate(
            [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.80, 0.82, 0.85, 0.88, 0.90, 0.95],
            [False] * 6 + [True] * 6,
            issue_when="high",
            minimum_recall=0.80,
            fold_count=3,
            seed=7,
            bootstrap_samples=50,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(len(result["fold_thresholds"]), 3)


if __name__ == "__main__":
    unittest.main()
