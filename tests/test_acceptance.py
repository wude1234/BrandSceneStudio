from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from brandscene.acceptance import evaluate_fusion_acceptance


class AcceptanceTests(unittest.TestCase):
    def test_missing_human_and_oof_evidence_blocks_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "summary.json").write_text(
                json.dumps({"case_count": 50, "cases": [{}] * 50}), encoding="utf-8"
            )
            (root / "human_labels.json").write_text(
                json.dumps({"labels": [{"preference": None}] * 50}), encoding="utf-8"
            )
            report = evaluate_fusion_acceptance(root)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("human_review_complete", report["failures"])
        self.assertIn("diagnostic_proxy_oof", report["failures"])

    def test_complete_evidence_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "summary.json").write_text(json.dumps({"case_count": 50}), encoding="utf-8")
            (root / "human_labels.json").write_text(
                json.dumps({"labels": [{"preference": "v2"}] * 50}), encoding="utf-8"
            )
            (root / "evaluation_oof_metrics.json").write_text(
                json.dumps(
                    {
                        "human_evaluation": {
                            "preference": {"v2_win_rate_non_ties": 0.8, "tie_adjusted_v2_score": 0.8},
                            "identity_preservation_rate": 1.0,
                        },
                        "activated_metrics": {"edge_halo_max": {}},
                    }
                ),
                encoding="utf-8",
            )
            (root / "evaluation_automated_metrics.json").write_text(
                json.dumps(
                    {
                        "identity_hard_pass_count": 50,
                        "ocr": {
                            "v1": {"all_text_pass_case_count": 49},
                            "v2": {"all_text_pass_case_count": 49},
                        },
                        "deterministic_seconds": {"p95": 0.1},
                    }
                ),
                encoding="utf-8",
            )
            report = evaluate_fusion_acceptance(root)
        self.assertEqual(report["status"], "pass")


if __name__ == "__main__":
    unittest.main()
