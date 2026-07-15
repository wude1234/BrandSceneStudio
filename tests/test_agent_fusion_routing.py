from __future__ import annotations

import unittest

from brandscene.agent_trace import route_retry_target


class AgentFusionRoutingTests(unittest.TestCase):
    def _route(self, fusion_report):
        return route_retry_target(
            quality_report={"status": "pass", "warnings": []},
            visual_qa_report={"status": "pass", "checks": {}},
            aesthetic_report={"status": "pass", "findings": []},
            fusion_qa_report=fusion_report,
        )

    def test_calibrated_fusion_failure_routes_to_fusion_only(self) -> None:
        route = self._route(
            {
                "calibrated": True,
                "status": "fail",
                "reason": "product_is_not_aligned_to_support_surface",
            }
        )
        self.assertEqual(route["retry_target"], "fusion")

    def test_report_only_warning_does_not_trigger_retry(self) -> None:
        route = self._route(
            {
                "calibrated": False,
                "status": "warn",
                "reason": "fusion_thresholds_unavailable_report_only",
            }
        )
        self.assertEqual(route["retry_target"], "none")


if __name__ == "__main__":
    unittest.main()
