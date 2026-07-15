from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

from brandscene.fusion_v2 import (
    _shadows,
    _support_line,
    core_mask,
    harmonize_product,
    powerpaint_edit_mask,
)
from brandscene.powerpaint_backend import PowerPaintPersistentBackend
from brandscene.schemas import BrandSceneConfig, ProductPlacement, SceneLayout


def _layout(placement_mode: str = "supported") -> SceneLayout:
    return SceneLayout(
        scene_id="scene_test",
        background_prompt="clean studio",
        style="minimal",
        camera_view="front",
        product=ProductPlacement(
            name="test product",
            description="synthetic test fixture",
            bbox=[88, 72, 80, 120],
            scale="hero",
            placement_reason="test",
            lighting_hint="soft left light",
            placement_mode=placement_mode,
        ),
        text_safe_area=[8, 8, 70, 36],
    )


def _background() -> Image.Image:
    image = Image.new("RGB", (256, 256), (210, 216, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 190, 255, 255), fill=(152, 145, 136))
    draw.line((0, 190, 255, 190), fill=(82, 78, 73), width=3)
    return image


def _product(path: Path, *, with_thin_part: bool = False) -> None:
    image = Image.new("RGBA", (72, 112), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((13, 12, 59, 105), radius=8, fill=(232, 72, 54, 255))
    draw.rectangle((26, 4, 46, 18), fill=(235, 210, 160, 255))
    draw.rectangle((21, 43, 51, 72), fill=(250, 245, 238, 255))
    if with_thin_part:
        draw.line((59, 28, 69, 91), fill=(40, 40, 40, 255), width=2)
    image.save(path)


class FusionV2Tests(unittest.TestCase):
    def test_support_detection_is_deterministic(self) -> None:
        background = np.full((256, 256, 3), 210, dtype=np.uint8)
        cv2.line(background, (40, 190), (180, 190), (20, 20, 20), 4)
        decisions = [
            _support_line(
                background,
                (110, 90, 60, 100),
                "supported",
                False,
                (145, 165),
                (40, 180),
            )
            for _ in range(5)
        ]
        keys = (
            "source",
            "confidence",
            "horizontal_shift_px",
            "requested_shift_px",
            "candidate_count",
            "qualified_candidate_count",
        )
        signatures = [tuple(decision.get(key) for key in keys) for decision in decisions]
        self.assertEqual(len(set(signatures)), 1)

    def test_cast_shadow_requires_reliable_support(self) -> None:
        background = np.full((256, 256, 3), 210, dtype=np.uint8)
        alpha = np.zeros((256, 256), dtype=np.uint8)
        alpha[90:190, 110:170] = 255
        product_box = (110, 90, 60, 100)

        low_contact, low_cast, low_report = _shadows(
            alpha,
            background,
            product_box,
            {"placement_mode": "supported", "confidence": 0.30, "layout_retry": False},
            [-1.0, -1.0],
            False,
        )
        self.assertGreater(int(low_contact.sum()), 0)
        self.assertEqual(int(low_cast.sum()), 0)
        self.assertEqual(low_report["cast_disabled_reason"], "low_support_confidence")

        _, high_cast, high_report = _shadows(
            alpha,
            background,
            product_box,
            {"placement_mode": "supported", "confidence": 0.60, "layout_retry": False},
            [-1.0, -1.0],
            False,
        )
        self.assertGreater(int(high_cast.sum()), 0)
        self.assertTrue(high_report["cast_enabled"])

        _, retry_cast, retry_report = _shadows(
            alpha,
            background,
            product_box,
            {"placement_mode": "supported", "confidence": 0.80, "layout_retry": True},
            [-1.0, -1.0],
            False,
        )
        self.assertEqual(int(retry_cast.sum()), 0)
        self.assertEqual(retry_report["cast_disabled_reason"], "layout_retry")

    def test_horizontal_support_snap_is_bounded(self) -> None:
        background = np.full((256, 256, 3), 210, dtype=np.uint8)
        cv2.line(background, (104, 190), (132, 190), (20, 20, 20), 4)
        snapped = _support_line(
            background,
            (110, 90, 60, 100),
            "supported",
            False,
            (145, 165),
        )
        self.assertEqual(snapped["source"], "sobel_hough")
        self.assertLess(snapped["horizontal_shift_px"], 0)
        self.assertLessEqual(
            abs(snapped["horizontal_shift_px"]), snapped["maximum_horizontal_shift_px"]
        )
        self.assertGreaterEqual(snapped["horizontal_overlap_ratio"], 0.25)

        cv2.line(background, (138, 190), (176, 190), (20, 20, 20), 4)
        preserved = _support_line(
            background,
            (110, 90, 60, 100),
            "supported",
            False,
            (145, 165),
        )
        self.assertEqual(preserved["source"], "local_edge_support")
        self.assertEqual(preserved["horizontal_shift_px"], 0)

        far_background = np.full((256, 256, 3), 210, dtype=np.uint8)
        cv2.line(far_background, (45, 190), (85, 190), (20, 20, 20), 4)
        rejected = _support_line(
            far_background,
            (110, 90, 60, 100),
            "supported",
            False,
            (145, 165),
            (40, 180),
        )
        self.assertTrue(rejected["layout_retry"])
        self.assertEqual(rejected["horizontal_shift_px"], 0)
        self.assertGreater(
            abs(rejected["requested_horizontal_shift_px"]),
            rejected["maximum_horizontal_shift_px"],
        )

    def test_supported_product_emits_identity_safe_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            product_path = Path(temp_dir) / "product.png"
            _product(product_path, with_thin_part=True)
            result = harmonize_product(_background(), _layout(), str(product_path))

        self.assertEqual(result.image.size, (256, 256))
        self.assertEqual(result.report["backend"], "harmonize")
        self.assertIn("horizontal_overlap_ratio", result.report["placement"])
        self.assertGreater(np.asarray(result.masks["clean"]).sum(), 0)
        self.assertGreater(np.asarray(result.masks["contact_shadow"]).sum(), 0)
        for name in (
            "mask_clean_composite.png",
            "harmonize_only_composite.png",
            "contact_shadow.png",
            "cast_shadow.png",
            "composite_v2.png",
        ):
            self.assertIn(name, result.artifacts)

        editable = np.asarray(powerpaint_edit_mask(result)) > 127
        locked = np.asarray(core_mask(result)) > 127
        self.assertGreater(int(locked.sum()), 0)
        self.assertEqual(int(np.logical_and(editable, locked).sum()), 0)

    def test_floating_product_has_no_shadow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            product_path = Path(temp_dir) / "product.png"
            _product(product_path)
            result = harmonize_product(
                _background(), _layout("floating"), str(product_path)
            )

        self.assertEqual(result.report["placement"]["placement_mode"], "floating")
        self.assertFalse(result.report["shadow"]["enabled"])
        self.assertEqual(int(np.asarray(result.masks["contact_shadow"]).sum()), 0)
        self.assertEqual(int(np.asarray(result.masks["cast_shadow"]).sum()), 0)

    def test_powerpaint_unavailable_is_a_lossless_fallback(self) -> None:
        config = BrandSceneConfig(
            powerpaint_python=Path("/missing/python"),
            powerpaint_repo=Path("/missing/repo"),
            powerpaint_checkpoint=Path("/missing/checkpoint"),
        )
        backend = PowerPaintPersistentBackend(config)
        baseline = Image.new("RGB", (64, 64), (12, 34, 56))
        output, report, artifacts = backend.refine(
            deterministic=baseline,
            edit_mask=Image.new("L", baseline.size, 255),
            core_mask=Image.new("L", baseline.size, 255),
            bbox=[8, 8, 48, 48],
            output_dir=Path("/tmp/brandscene_powerpaint_unavailable_test"),
            seed=42,
        )
        self.assertEqual(report["status"], "skipped_unavailable")
        self.assertEqual(artifacts, {})
        self.assertTrue(np.array_equal(np.asarray(output), np.asarray(baseline)))


if __name__ == "__main__":
    unittest.main()
