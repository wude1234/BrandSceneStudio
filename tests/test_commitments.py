from __future__ import annotations

import unittest

from brandscene.commitments import build_commitment_report, build_generation_spec
from brandscene.schemas import PipelineInput, ProductPlacement, SceneLayout


def _layout() -> SceneLayout:
    return SceneLayout(
        scene_id="scene_001",
        background_prompt="no product, no package, no logo, no readable text",
        style="minimal",
        camera_view="front",
        product=ProductPlacement(
            name="Bottle",
            description="test",
            bbox=[100, 100, 200, 240],
            scale="hero",
            placement_reason="test",
            lighting_hint="soft",
        ),
        text_safe_area=[10, 10, 80, 40],
    )


class CommitmentTests(unittest.TestCase):
    def _report(self, *, identity_pass=True, ocr_pass=True):
        request = PipelineInput(
            product_name="Bottle", campaign_prompt="Test", product_image="product.png"
        )
        layout = _layout()
        return build_commitment_report(
            request=request,
            layout=layout,
            layout_quality={"status": "pass"},
            fusion_report={"backend": "harmonize"},
            fusion_qa_report={
                "checks": {
                    "identity_protection": {"pass": identity_pass, "core_lock_ratio": 1.0},
                    "support_alignment": {"pass": None, "layout_retry": False},
                    "lighting_mismatch": {"pass": None},
                }
            },
            quality_report={
                "errors": [],
                "warnings": [] if ocr_pass else [{"type": "ocr_text_mismatch"}],
                "checks": {"product_image": {"available": True}, "ocr": {"available": True, "items": []}},
            },
            visual_qa_report={
                "checks": {
                    "text_overlap": {"pass": True},
                    "background_reserved_area": {"pass": True},
                    "background_product_surrounding": {"pass": True},
                    "background_busyness": {"pass": True},
                }
            },
            aesthetic_report={"status": "pass", "score": 0.8},
        )

    def test_generation_spec_is_fixed_and_has_four_domain_skills(self) -> None:
        spec = build_generation_spec(
            PipelineInput(product_name="Bottle", campaign_prompt="Test"), _layout()
        )
        self.assertTrue(spec["policy"]["fixed_during_retry"])
        self.assertEqual(len(spec["skills"]), 4)
        self.assertIn("identity.product_locked", {item["id"] for item in spec["constraints"]})

    def test_unknown_perceptual_checks_require_review_but_do_not_fail_entity_gate(self) -> None:
        report = self._report()
        self.assertEqual(report["overall_status"], "manual_review")
        self.assertTrue(report["entity_gate_passed"])
        self.assertEqual(report["summary"]["retry_target"], "review")

    def test_identity_failure_closes_hard_gate(self) -> None:
        report = self._report(identity_pass=False)
        self.assertEqual(report["overall_status"], "fail")
        self.assertFalse(report["entity_gate_passed"])
        self.assertIn("identity.product_locked", report["summary"]["hard_failures"])


if __name__ == "__main__":
    unittest.main()
