from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

from brandscene.fusion_qa import (
    build_fusion_qa_report,
    evaluate_refine_acceptance,
    retry_options,
)
from brandscene.fusion_v2 import FusionOptions, harmonize_product
from brandscene.schemas import ProductPlacement, SceneLayout


def _fixture(temp_dir: str):
    product_path = Path(temp_dir) / "product.png"
    product = Image.new("RGBA", (60, 100), (0, 0, 0, 0))
    ImageDraw.Draw(product).rectangle((10, 5, 50, 96), fill=(220, 70, 50, 255))
    product.save(product_path)
    background = Image.new("RGB", (256, 256), (215, 215, 215))
    draw = ImageDraw.Draw(background)
    draw.rectangle((0, 190, 255, 255), fill=(145, 140, 130))
    draw.line((0, 190, 255, 190), fill=(70, 70, 70), width=3)
    layout = SceneLayout(
        scene_id="qa",
        background_prompt="test",
        style="minimal",
        camera_view="front",
        product=ProductPlacement(
            name="test",
            description="test",
            bbox=[90, 70, 80, 120],
            scale="hero",
            placement_reason="test",
            lighting_hint="test",
        ),
        text_safe_area=[8, 8, 50, 30],
    )
    return background, harmonize_product(background, layout, str(product_path))


class FusionQATests(unittest.TestCase):
    def test_missing_thresholds_is_report_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            report = build_fusion_qa_report(
                result=result,
                background=background,
                thresholds_path=Path(temp_dir) / "missing.json",
            )
        self.assertEqual(report["status"], "warn")
        self.assertEqual(report["mode"], "report_only")
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["retry_target"], "none")
        self.assertIsNone(report["checks"]["edge_halo"]["pass"])

    def test_material_contrast_is_not_treated_as_lighting_residual(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            report = build_fusion_qa_report(
                result=result,
                background=background,
                thresholds_path=Path(temp_dir) / "missing.json",
            )
        lighting = report["checks"]["lighting_mismatch"]
        self.assertGreater(lighting["material_contrast_delta_l"], lighting["delta_l"])
        self.assertIn("gradient_mismatch", lighting)

    def test_calibrated_support_failure_routes_only_support_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            report = build_fusion_qa_report(
                result=result,
                background=background,
                thresholds_path=None,
                thresholds_override={
                    "edge_halo_max": 1.0,
                    "boundary_sharpness_mismatch_max": 1.0,
                    "lighting_delta_l_max": 255.0,
                    "lighting_delta_ab_max": 255.0,
                    "contact_gap_px_max": 999.0,
                    "support_confidence_min": 1.1,
                    "support_overlap_min": 0.0,
                    "contact_coverage_min": 0.0,
                    "core_lock_ratio_min": 0.95,
                },
            )
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["retry_target"], "support_alignment")
        options = retry_options(report, FusionOptions())
        self.assertTrue(options.support_retry)
        self.assertEqual(options.harmonization_strength, 0.5)
        self.assertEqual(options.extra_feather_px, 0)

    def test_identity_failure_has_highest_routing_priority(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            report = build_fusion_qa_report(
                result=result,
                background=background,
                thresholds_path=None,
                core_lock_ratio=0.8,
                thresholds_override={"core_lock_ratio_min": 0.95},
            )
        self.assertEqual(report["retry_target"], "identity_protection")
        self.assertEqual(retry_options(report, FusionOptions()), FusionOptions())

    def test_identity_hard_failure_is_active_without_perceptual_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            report = build_fusion_qa_report(
                result=result,
                background=background,
                thresholds_path=Path(temp_dir) / "missing.json",
                core_lock_ratio=0.8,
            )
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["retry_target"], "identity_protection")

    def test_outer_edge_ghost_increases_halo_residual(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            background, result = _fixture(temp_dir)
            baseline = build_fusion_qa_report(
                result=result, background=background, thresholds_path=None
            )
            ghosted = result.image.copy()
            ghost_mask = result.masks["edge"]
            ghost_layer = Image.new("RGB", ghosted.size, (0, 0, 0))
            ghosted.paste(ghost_layer, (0, 0), ghost_mask)
            candidate = build_fusion_qa_report(
                result=replace(result, image=ghosted),
                background=background,
                thresholds_path=None,
            )
        self.assertGreater(
            candidate["checks"]["edge_halo"]["blend_residual"],
            baseline["checks"]["edge_halo"]["blend_residual"],
        )

    def test_uncalibrated_refiner_candidate_cannot_be_accepted(self) -> None:
        report = {
            "calibrated": False,
            "checks": {
                "edge_halo": {"score": 0.1, "blend_residual": 0.01},
                "boundary_sharpness_mismatch": {"score": 0.1},
                "lighting_mismatch": {"delta_l": 1.0, "delta_ab": 1.0},
                "support_alignment": {
                    "placement_mode": "floating",
                    "contact_gap_px": 0,
                },
                "shadow_alignment": {"contact_coverage": 1.0},
                "identity_protection": {"core_lock_ratio": 1.0},
            },
        }
        decision = evaluate_refine_acceptance(
            baseline_report=report,
            candidate_report=report,
            backend_status="completed",
            core_lock_ratio=1.0,
        )
        self.assertFalse(decision["accepted"])
        self.assertIn("fusion_qa_thresholds_not_calibrated", decision["blockers"])


if __name__ == "__main__":
    unittest.main()
