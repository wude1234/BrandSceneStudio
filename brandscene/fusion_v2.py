"""Identity-safe deterministic product harmonization.

The module keeps product geometry and opaque core pixels intact. It only
cleans alpha boundaries, applies bounded photometric adjustment, aligns a
supported product to a detected surface, and renders mask-derived shadows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageStat

from .schemas import SceneLayout


@dataclass(frozen=True)
class FusionOptions:
    harmonization_strength: float = 0.50
    extra_erode_px: int = 0
    extra_feather_px: int = 0
    support_retry: bool = False
    shadow_retry: bool = False


@dataclass
class FusionResult:
    image: Image.Image
    report: dict[str, Any]
    artifacts: dict[str, Image.Image] = field(default_factory=dict)
    masks: dict[str, Image.Image] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def _pil_rgba(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGBA")


def _pil_l(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")


def _full_mask(size: tuple[int, int], local: np.ndarray, x: int, y: int) -> np.ndarray:
    canvas = np.zeros((size[1], size[0]), dtype=np.uint8)
    height, width = local.shape[:2]
    left = max(0, x)
    top = max(0, y)
    right = min(size[0], x + width)
    bottom = min(size[1], y + height)
    if right > left and bottom > top:
        canvas[top:bottom, left:right] = local[top - y : bottom - y, left - x : right - x]
    return canvas


def _clean_binary_mask(alpha: np.ndarray, short_side: int, extra_erode_px: int) -> tuple[np.ndarray, dict[str, Any]]:
    binary = (alpha >= 8).astype(np.uint8)
    foreground = int(binary.sum())
    if foreground == 0:
        raise ValueError("product alpha mask is empty")

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    min_component = max(1, int(foreground * 0.001))
    kept = np.zeros_like(binary)
    removed_components = 0
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_component:
            kept[labels == index] = 1
        else:
            removed_components += 1

    inverted = (1 - kept).astype(np.uint8)
    hole_count, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(inverted, 8)
    max_hole = max(1, int(max(1, int(kept.sum())) * 0.0025))
    filled_holes = 0
    for index in range(1, hole_count):
        left = int(hole_stats[index, cv2.CC_STAT_LEFT])
        top = int(hole_stats[index, cv2.CC_STAT_TOP])
        width = int(hole_stats[index, cv2.CC_STAT_WIDTH])
        height = int(hole_stats[index, cv2.CC_STAT_HEIGHT])
        touches_edge = left == 0 or top == 0 or left + width == kept.shape[1] or top + height == kept.shape[0]
        area = int(hole_stats[index, cv2.CC_STAT_AREA])
        if not touches_edge and area <= max_hole:
            kept[hole_labels == index] = 1
            filled_holes += 1

    close_radius = int(_clamp(round(short_side * 0.003), 1, 4))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_radius * 2 + 1, close_radius * 2 + 1)
    )
    kept = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, close_kernel)
    if extra_erode_px > 0:
        erode_radius = int(extra_erode_px)
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_radius * 2 + 1, erode_radius * 2 + 1)
        )
        eroded = cv2.erode(kept, erode_kernel)
        if int(eroded.sum()) >= max(16, int(kept.sum() * 0.70)):
            kept = eroded

    return kept, {
        "foreground_pixels_before": foreground,
        "foreground_pixels_after": int(kept.sum()),
        "minimum_component_pixels": min_component,
        "removed_components": removed_components,
        "maximum_hole_pixels": max_hole,
        "filled_holes": filled_holes,
        "closing_radius_px": close_radius,
        "extra_erode_px": int(extra_erode_px),
    }


def _soft_alpha(binary: np.ndarray, feather_px: int) -> np.ndarray:
    inside = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((1 - binary).astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(1.0, float(feather_px))
    signed = inside - outside
    softened = np.clip((signed + feather) / (2.0 * feather), 0.0, 1.0)
    softened[binary == 0] = np.minimum(softened[binary == 0], 0.49)
    return np.round(softened * 255.0).astype(np.uint8)


def _mask_rings(binary: np.ndarray, feather_px: int) -> tuple[np.ndarray, np.ndarray]:
    inner_radius = max(1, feather_px + 2)
    outer_radius = max(inner_radius + 1, feather_px * 2)
    inner_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (inner_radius * 2 + 1, inner_radius * 2 + 1)
    )
    outer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (outer_radius * 2 + 1, outer_radius * 2 + 1)
    )
    inner = cv2.erode(
        binary,
        inner_kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    outer = cv2.dilate(
        binary,
        outer_kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    edge = np.clip(outer - inner, 0, 1).astype(np.uint8)
    return inner * 255, edge * 255


def _decontaminate_edges(rgba: np.ndarray, soft_alpha: np.ndarray, inner_mask: np.ndarray) -> tuple[np.ndarray, float]:
    rgb = rgba[:, :, :3].copy()
    interior = inner_mask >= 250
    if not np.any(interior):
        interior = soft_alpha >= 242
    if not np.any(interior):
        output = np.dstack([rgb, soft_alpha])
        return output, 0.0

    distance_input = (~interior).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        distance_input,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    interior_coords = np.argwhere(distance_input == 0)
    label_indices = np.clip(labels.astype(np.int64) - 1, 0, max(0, len(interior_coords) - 1))
    nearest_y = interior_coords[label_indices, 0]
    nearest_x = interior_coords[label_indices, 1]
    nearest_rgb = rgb[nearest_y, nearest_x]

    edge = (soft_alpha > 12) & (soft_alpha < 243)
    alpha_ratio = soft_alpha.astype(np.float32) / 255.0
    weight = np.clip((1.0 - alpha_ratio) * 0.85, 0.0, 0.85)
    original = rgb.astype(np.float32)
    adjusted = original.copy()
    adjusted[edge] = (
        original[edge] * (1.0 - weight[edge, None])
        + nearest_rgb[edge].astype(np.float32) * weight[edge, None]
    )
    delta = float(np.mean(np.abs(adjusted[edge] - original[edge]))) if np.any(edge) else 0.0
    output = np.dstack([np.clip(adjusted, 0, 255).astype(np.uint8), soft_alpha])
    return output, delta


def _prepare_product(
    product_image: str,
    bbox: list[int],
    options: FusionOptions,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    with Image.open(product_image) as source_file:
        source_size = source_file.size
        source = source_file.convert("RGBA")
    alpha_bbox = source.getchannel("A").getbbox()
    if alpha_bbox is None:
        raise ValueError("product image has no visible alpha")
    source = source.crop(alpha_bbox)
    _, _, box_w, box_h = [int(value) for value in bbox]
    source.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
    rgba = np.asarray(source, dtype=np.uint8).copy()
    short_side = max(1, min(source.size))
    binary, cleanup = _clean_binary_mask(rgba[:, :, 3], short_side, options.extra_erode_px)
    feather = int(_clamp(round(short_side * 0.006) + options.extra_feather_px, 2, 8))
    alpha = _soft_alpha(binary, feather)
    inner, edge = _mask_rings(binary, feather)
    decontaminated, edge_delta = _decontaminate_edges(rgba, alpha, inner)
    cleanup.update(
        {
            "feather_radius_px": feather,
            "extra_feather_px": int(options.extra_feather_px),
            "edge_decontamination_mean_delta": round(edge_delta, 3),
            "source_size": list(source_size),
            "cropped_size": list(source.size),
            "source_alpha_bbox": list(alpha_bbox),
        }
    )
    return decontaminated, cleanup, {
        "raw": rgba[:, :, 3],
        "clean": alpha,
        "inner": inner,
        "edge": edge,
        "binary": binary * 255,
    }


def _support_line(
    background: np.ndarray,
    initial_box: tuple[int, int, int, int],
    placement_mode: str,
    retry: bool,
    contact_span: tuple[int, int] | None = None,
    search_x_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    x, y, width, height = initial_box
    initial_contact_y = y + height - 1
    if placement_mode == "floating":
        return {
            "placement_mode": "floating",
            "support_y": None,
            "confidence": 1.0,
            "source": "not_required",
            "horizontal_shift_px": 0,
            "requested_horizontal_shift_px": 0,
            "maximum_horizontal_shift_px": 0,
            "vertical_shift_px": 0,
            "layout_retry": False,
            "line": None,
        }

    canvas_h, canvas_w = background.shape[:2]
    margin_x = max(8, int(width * 0.12))
    search_left, search_right = search_x_range or (x, x + width - 1)
    left = max(0, min(x - margin_x, search_left - margin_x))
    right = min(canvas_w, max(x + width + margin_x, search_right + margin_x + 1))
    top = max(0, y + int(height * (0.45 if retry else 0.55)))
    bottom = min(canvas_h, y + int(height * 1.05))
    roi = background[top:bottom, left:right]
    candidates: list[dict[str, float]] = []
    current_support_coverage = 0.0
    current_edge_strength = 0.0
    if roi.size:
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        sobel_y = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        threshold = max(24.0, float(np.percentile(sobel_y, 84)))
        edges = (sobel_y >= threshold).astype(np.uint8) * 255
        span_left, span_right = contact_span or (x, x + width - 1)
        roi_span_left = max(0, span_left - left)
        roi_span_right = min(edges.shape[1] - 1, span_right - left)
        current_y = int(round(initial_contact_y - top))
        current_radius = int(_clamp(round(height * 0.03), 4, 12))
        current_top = max(0, current_y - current_radius)
        current_bottom = min(edges.shape[0], current_y + current_radius + 1)
        if roi_span_right >= roi_span_left and current_bottom > current_top:
            current_band = edges[
                current_top:current_bottom,
                roi_span_left : roi_span_right + 1,
            ]
            current_band = cv2.dilate(
                current_band,
                cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
            )
            current_support_coverage = float(np.mean(np.any(current_band > 0, axis=0)))
            current_edge_strength = float(
                np.mean(
                    sobel_y[
                        current_top:current_bottom,
                        roi_span_left : roi_span_right + 1,
                    ]
                )
            )
        cv2.setRNGSeed(0)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=max(18, int(width * 0.12)),
            minLineLength=max(20, int(width * 0.35)),
            maxLineGap=max(6, int(width * 0.08)),
        )
        if lines is not None:
            for row in lines[:, 0, :]:
                x1, y1, x2, y2 = [int(value) for value in row]
                length = float(np.hypot(x2 - x1, y2 - y1))
                angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
                angle = min(angle, abs(180.0 - angle))
                if angle > 12.0 or length < width * 0.35:
                    continue
                line_y = top + (y1 + y2) / 2.0
                sample_y = int(_clamp((y1 + y2) / 2.0, 0, sobel_y.shape[0] - 1))
                sx1, sx2 = sorted((max(0, x1), min(sobel_y.shape[1] - 1, x2)))
                edge_strength = float(np.mean(sobel_y[sample_y, sx1 : sx2 + 1])) if sx2 >= sx1 else 0.0
                global_x1, global_x2 = sorted((left + x1, left + x2))
                span_left, span_right = contact_span or (x, x + width - 1)
                span_width = max(1, span_right - span_left + 1)
                current_center = (span_left + span_right) / 2.0
                line_width = max(1, global_x2 - global_x1 + 1)
                if line_width >= span_width:
                    target_center = _clamp(
                        current_center,
                        global_x1 + (span_width - 1) / 2.0,
                        global_x2 - (span_width - 1) / 2.0,
                    )
                else:
                    target_center = (global_x1 + global_x2) / 2.0
                horizontal_shift = int(round(target_center - current_center))
                shifted_left = span_left + horizontal_shift
                shifted_right = span_right + horizontal_shift
                line_overlap = max(
                    0,
                    min(shifted_right, global_x2) - max(shifted_left, global_x1) + 1,
                ) / span_width
                roi_span_left = max(0, shifted_left - left)
                roi_span_right = min(edges.shape[1] - 1, shifted_right - left)
                band_top = max(0, sample_y - 2)
                band_bottom = min(edges.shape[0], sample_y + 3)
                if roi_span_right >= roi_span_left and band_bottom > band_top:
                    support_band = edges[band_top:band_bottom, roi_span_left : roi_span_right + 1]
                    support_band = cv2.dilate(
                        support_band,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
                    )
                    edge_coverage = float(np.mean(np.any(support_band > 0, axis=0)))
                else:
                    edge_coverage = 0.0
                support_coverage = max(float(line_overlap), edge_coverage)
                if support_coverage < 0.25:
                    continue
                distance_ratio = abs(line_y - initial_contact_y) / max(1.0, float(height))
                horizontal_distance_ratio = abs(horizontal_shift) / max(1.0, float(width))
                score = (
                    (length / max(1.0, width))
                    * (edge_strength / 255.0)
                    * (0.35 + 0.65 * support_coverage)
                    / (1.0 + distance_ratio * 4.0 + horizontal_distance_ratio * 1.5)
                )
                candidates.append(
                    {
                        "score": score,
                        "support_y": line_y,
                        "x1": left + x1,
                        "y1": top + y1,
                        "x2": left + x2,
                        "y2": top + y2,
                        "angle": angle,
                        "edge_strength": edge_strength,
                        "line_overlap_ratio": float(line_overlap),
                        "edge_coverage_ratio": edge_coverage,
                        "support_coverage_ratio": support_coverage,
                        "horizontal_shift_px": float(horizontal_shift),
                    }
                )

    max_shift = max(2, int(height * 0.12))
    max_horizontal_shift = max(4, int(width * 0.65))
    minimum_candidate_confidence = 0.17
    qualified_candidates = [
        item
        for item in candidates
        if float(item["score"]) * 2.0 >= minimum_candidate_confidence
    ]

    if current_support_coverage >= 0.20:
        span_left, span_right = contact_span or (x, x + width - 1)
        confidence = _clamp(
            current_support_coverage * (0.5 + 0.5 * current_edge_strength / 255.0),
            0.0,
            1.0,
        )
        return {
            "placement_mode": "supported",
            "support_y": initial_contact_y,
            "confidence": round(float(confidence), 3),
            "source": "local_edge_support",
            "horizontal_shift_px": 0,
            "requested_horizontal_shift_px": 0,
            "maximum_horizontal_shift_px": max_horizontal_shift,
            "vertical_shift_px": 0,
            "requested_shift_px": 0,
            "maximum_shift_px": max_shift,
            "layout_retry": False,
            "line": [span_left, initial_contact_y, span_right, initial_contact_y],
            "candidate_count": len(candidates),
            "qualified_candidate_count": len(qualified_candidates),
            "minimum_candidate_confidence": minimum_candidate_confidence,
            "line_overlap_ratio": round(current_support_coverage, 4),
            "edge_coverage_ratio": round(current_support_coverage, 4),
            "horizontal_overlap_ratio": round(current_support_coverage, 4),
        }

    near_candidates = [
        item
        for item in qualified_candidates
        if abs(float(item["support_y"]) - initial_contact_y) <= max_shift
        and abs(float(item["horizontal_shift_px"])) <= max_horizontal_shift
    ]
    if near_candidates:
        selected = max(near_candidates, key=lambda item: item["score"])
        support_y = int(round(selected["support_y"]))
        shift = support_y - initial_contact_y
        return {
            "placement_mode": "supported",
            "support_y": support_y,
            "confidence": round(float(_clamp(selected["score"] * 2.0, 0.0, 1.0)), 3),
            "source": "sobel_hough",
            "horizontal_shift_px": int(round(selected["horizontal_shift_px"])),
            "requested_horizontal_shift_px": int(round(selected["horizontal_shift_px"])),
            "maximum_horizontal_shift_px": max_horizontal_shift,
            "vertical_shift_px": int(shift),
            "requested_shift_px": int(shift),
            "maximum_shift_px": max_shift,
            "layout_retry": False,
            "line": [
                int(selected["x1"]),
                int(selected["y1"]),
                int(selected["x2"]),
                int(selected["y2"]),
            ],
            "candidate_count": len(candidates),
            "qualified_candidate_count": len(qualified_candidates),
            "minimum_candidate_confidence": minimum_candidate_confidence,
            "line_overlap_ratio": round(float(selected["line_overlap_ratio"]), 4),
            "edge_coverage_ratio": round(float(selected["edge_coverage_ratio"]), 4),
            "horizontal_overlap_ratio": round(float(selected["support_coverage_ratio"]), 4),
        }

    if qualified_candidates:
        selected = max(qualified_candidates, key=lambda item: item["score"])
        support_y = int(round(selected["support_y"]))
        shift = support_y - initial_contact_y
        return {
            "placement_mode": "supported",
            "support_y": support_y,
            "confidence": round(float(_clamp(selected["score"] * 2.0, 0.0, 1.0)), 3),
            "source": "distant_sobel_hough",
            "horizontal_shift_px": 0,
            "requested_horizontal_shift_px": int(round(selected["horizontal_shift_px"])),
            "maximum_horizontal_shift_px": max_horizontal_shift,
            "vertical_shift_px": 0,
            "requested_shift_px": int(shift),
            "maximum_shift_px": max_shift,
            "layout_retry": True,
            "line": [
                int(selected["x1"]),
                int(selected["y1"]),
                int(selected["x2"]),
                int(selected["y2"]),
            ],
            "candidate_count": len(candidates),
            "qualified_candidate_count": len(qualified_candidates),
            "minimum_candidate_confidence": minimum_candidate_confidence,
            "line_overlap_ratio": round(float(selected["line_overlap_ratio"]), 4),
            "edge_coverage_ratio": round(float(selected["edge_coverage_ratio"]), 4),
            "horizontal_overlap_ratio": round(float(selected["support_coverage_ratio"]), 4),
        }

    fallback_y = initial_contact_y
    return {
        "placement_mode": "supported",
        "support_y": fallback_y,
        "confidence": 0.0,
        "source": "bbox_fallback",
        "horizontal_shift_px": 0,
        "requested_horizontal_shift_px": 0,
        "maximum_horizontal_shift_px": max_horizontal_shift,
        "vertical_shift_px": 0,
        "requested_shift_px": 0,
        "maximum_shift_px": max_shift,
        "layout_retry": False,
        "line": [x, fallback_y, x + width - 1, fallback_y],
        "candidate_count": len(candidates),
        "qualified_candidate_count": len(qualified_candidates),
        "minimum_candidate_confidence": minimum_candidate_confidence,
        "line_overlap_ratio": 0.0,
        "edge_coverage_ratio": 0.0,
        "horizontal_overlap_ratio": 0.0,
    }


def _trimmed_stats(values: np.ndarray) -> tuple[float, float]:
    values = values.astype(np.float32).reshape(-1)
    if values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(values, [10, 90])
    trimmed = values[(values >= low) & (values <= high)]
    if trimmed.size < 8:
        trimmed = values
    return float(np.mean(trimmed)), max(1.0, float(np.std(trimmed)))


def _harmonize(
    product_rgba: np.ndarray,
    background: np.ndarray,
    global_x: int,
    global_y: int,
    strength: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    height, width = product_rgba.shape[:2]
    alpha = product_rgba[:, :, 3]
    full_alpha = _full_mask((background.shape[1], background.shape[0]), alpha, global_x, global_y)
    binary = (full_alpha >= 128).astype(np.uint8)
    short_side = max(1, min(width, height))
    outer_radius = max(4, int(short_side * 0.12))
    inner_radius = max(2, int(short_side * 0.02))
    outer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_odd(outer_radius * 2 + 1), _odd(outer_radius * 2 + 1))
    )
    inner_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_odd(inner_radius * 2 + 1), _odd(inner_radius * 2 + 1))
    )
    ring = cv2.dilate(binary, outer_kernel) - cv2.dilate(binary, inner_kernel)
    ring_bool = ring > 0
    if int(ring_bool.sum()) < 64:
        ring_bool = np.zeros_like(binary, dtype=bool)
        left = max(0, global_x)
        top = max(0, global_y)
        right = min(background.shape[1], global_x + width)
        bottom = min(background.shape[0], global_y + height)
        ring_bool[top:bottom, left:right] = True
        ring_bool[binary > 0] = False

    product_rgb = product_rgba[:, :, :3]
    fg_lab = cv2.cvtColor(product_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(background, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_mask = alpha >= 128
    bg_values = bg_lab[ring_bool]
    if bg_values.size == 0:
        patch = background[
            max(0, global_y) : min(background.shape[0], global_y + height),
            max(0, global_x) : min(background.shape[1], global_x + width),
        ]
        bg_values = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    adjusted = fg_lab.copy()
    channel_report = []
    for channel, shift_limit in enumerate((20.0, 8.0, 8.0)):
        fg_mean, fg_std = _trimmed_stats(fg_lab[:, :, channel][fg_mask])
        bg_mean, bg_std = _trimmed_stats(bg_values[:, channel])
        scale = float(_clamp(bg_std / max(1.0, fg_std), 0.85, 1.15))
        shift = float(_clamp(bg_mean - fg_mean, -shift_limit, shift_limit))
        target_mean = fg_mean + shift
        adjusted[:, :, channel] = (fg_lab[:, :, channel] - fg_mean) * scale + target_mean
        channel_report.append(
            {
                "channel": "Lab"[channel],
                "foreground_mean": round(fg_mean, 3),
                "background_mean": round(bg_mean, 3),
                "foreground_std": round(fg_std, 3),
                "background_std": round(bg_std, 3),
                "applied_shift": round(shift, 3),
                "applied_scale": round(scale, 4),
            }
        )

    adjusted_rgb = cv2.cvtColor(np.clip(adjusted, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    original_rgb = product_rgb.astype(np.float32)
    hsv = cv2.cvtColor(product_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(product_rgb, cv2.COLOR_RGB2GRAY)
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    detail_threshold = float(np.percentile(gradient[fg_mask], 80)) if np.any(fg_mask) else 255.0
    protected = (hsv[:, :, 1] > 120) | (gradient >= detail_threshold)
    strength_map = np.full((height, width), float(_clamp(strength, 0.0, 0.70)), dtype=np.float32)
    strength_map[protected] = np.minimum(strength_map[protected], 0.20)

    ys, xs = np.nonzero(ring_bool)
    light_field = np.ones((background.shape[0], background.shape[1]), dtype=np.float32)
    plane = {"a": 0.0, "b": 0.0, "c": 1.0, "gradient": [0.0, 0.0]}
    if len(xs) >= 64:
        x_norm = (xs.astype(np.float32) / max(1, background.shape[1] - 1)) * 2.0 - 1.0
        y_norm = (ys.astype(np.float32) / max(1, background.shape[0] - 1)) * 2.0 - 1.0
        targets = bg_lab[ys, xs, 0].astype(np.float32)
        design = np.column_stack([x_norm, y_norm, np.ones_like(x_norm)])
        coefficients, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
        canvas_y, canvas_x = np.mgrid[0 : background.shape[0], 0 : background.shape[1]]
        canvas_x = (canvas_x.astype(np.float32) / max(1, background.shape[1] - 1)) * 2.0 - 1.0
        canvas_y = (canvas_y.astype(np.float32) / max(1, background.shape[0] - 1)) * 2.0 - 1.0
        plane_values = coefficients[0] * canvas_x + coefficients[1] * canvas_y + coefficients[2]
        reference = max(1.0, float(np.mean(targets)))
        light_field = np.clip(plane_values / reference, 0.88, 1.12)
        plane = {
            "a": round(float(coefficients[0]), 5),
            "b": round(float(coefficients[1]), 5),
            "c": round(float(coefficients[2]), 5),
            "gradient": [round(float(coefficients[0]), 5), round(float(coefficients[1]), 5)],
        }

    local_light = light_field[
        global_y : global_y + height,
        global_x : global_x + width,
    ]
    if local_light.shape != (height, width):
        local_light = np.ones((height, width), dtype=np.float32)
    lit_rgb = adjusted_rgb * local_light[:, :, None]
    output_rgb = original_rgb * (1.0 - strength_map[:, :, None]) + lit_rgb * strength_map[:, :, None]
    output_rgb[~fg_mask] = original_rgb[~fg_mask]
    output = np.dstack([np.clip(output_rgb, 0, 255).astype(np.uint8), alpha])
    light_preview = np.clip((light_field - 0.88) / 0.24 * 255.0, 0, 255).astype(np.uint8)
    report = {
        "method": "bounded_lab_transfer_with_directional_light",
        "strength": round(float(strength), 3),
        "protected_strength": 0.20,
        "protected_pixel_ratio": round(float(np.mean(protected[fg_mask])) if np.any(fg_mask) else 0.0, 4),
        "reference_ring_pixels": int(ring_bool.sum()),
        "channels": channel_report,
        "light_plane": plane,
        "light_factor_range": [0.88, 1.12],
    }
    return output, light_preview, report, ring.astype(np.uint8) * 255


def _bottom_contour(alpha_full: np.ndarray) -> list[tuple[int, int]]:
    points = []
    mask = alpha_full >= 128
    for x in np.flatnonzero(np.any(mask, axis=0)):
        ys = np.flatnonzero(mask[:, x])
        if ys.size:
            points.append((int(x), int(ys[-1])))
    return points


def _contact_span(points: list[tuple[int, int]], product_height: int) -> tuple[int, int] | None:
    contact_points = _contact_band_points(points, product_height)
    if not contact_points:
        return None
    contact_x = [point[0] for point in contact_points]
    return min(contact_x), max(contact_x)


def _contact_band_points(
    points: list[tuple[int, int]], product_height: int
) -> list[tuple[int, int]]:
    if not points:
        return []
    lowest_y = max(point[1] for point in points)
    contact_band = max(1, int(product_height * 0.012))
    selected = [point for point in points if point[1] >= lowest_y - contact_band]
    minimum = max(3, int(len(points) * 0.08))
    return selected if len(selected) >= minimum else points


def _support_overlap_ratio(
    points: list[tuple[int, int]],
    support: dict[str, Any],
    product_height: int,
) -> float:
    if support.get("placement_mode") == "floating":
        return 1.0
    if "horizontal_overlap_ratio" in support:
        return float(support.get("horizontal_overlap_ratio", 0.0) or 0.0)
    line = support.get("line")
    if not points or not line:
        return 0.0
    span = _contact_span(points, product_height)
    if span is None:
        return 0.0
    contact_left, contact_right = span
    line_left, line_right = sorted((int(line[0]), int(line[2])))
    overlap = max(0, min(contact_right, line_right) - max(contact_left, line_left) + 1)
    return float(overlap / max(1, contact_right - contact_left + 1))


def _shadows(
    alpha_full: np.ndarray,
    background: np.ndarray,
    product_box: tuple[int, int, int, int],
    support: dict[str, Any],
    light_gradient: list[float],
    retry: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    canvas_h, canvas_w = alpha_full.shape
    x, y, width, height = product_box
    if support.get("placement_mode") == "floating":
        empty = np.zeros_like(alpha_full)
        return empty, empty, {
            "enabled": False,
            "reason": "floating_placement",
            "contact_coverage": 1.0,
            "direction_consistent": True,
        }

    points = _bottom_contour(alpha_full)
    if not points:
        empty = np.zeros_like(alpha_full)
        return empty, empty, {
            "enabled": False,
            "reason": "empty_alpha",
            "contact_coverage": 0.0,
            "direction_consistent": False,
        }
    points = _contact_band_points(points, height)

    local_background = background[
        max(0, y) : min(canvas_h, y + height),
        max(0, x) : min(canvas_w, x + width),
    ]
    luminance = float(ImageStat.Stat(Image.fromarray(local_background).convert("L")).mean[0]) if local_background.size else 128.0
    contact_opacity = int(_clamp((0.25 + luminance / 255.0 * 0.30) * 255.0, 64, 140))
    thickness = max(1, int(height * (0.012 if retry else 0.009)))
    contact = np.zeros_like(alpha_full)
    overlap = max(1, min(3, int(round(height * 0.006))))
    for point_x, point_y in points:
        top = max(0, point_y - overlap)
        bottom = min(canvas_h, point_y + thickness + 1)
        contact[top:bottom, point_x] = contact_opacity
    horizontal_radius = max(2, int(width * (0.04 if retry else 0.03)))
    contact_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_odd(horizontal_radius * 2 + 1), _odd(max(3, thickness * 2 + 1)))
    )
    contact = cv2.dilate(contact, contact_kernel)
    contact_blur = _odd(max(3, int(width * (0.014 if retry else 0.010))))
    contact = cv2.GaussianBlur(contact, (contact_blur, contact_blur), 0)

    cast = np.zeros_like(alpha_full)
    confidence = float(support.get("confidence", 0.0) or 0.0)
    gradient_x = float(light_gradient[0]) if light_gradient else 0.0
    gradient_y = float(light_gradient[1]) if len(light_gradient) > 1 else 0.0
    gradient_norm = max(1e-6, float(np.hypot(gradient_x, gradient_y)))
    direction_x = -gradient_x / gradient_norm if gradient_norm > 1e-5 else 0.35
    direction_y = max(0.20, -gradient_y / gradient_norm) if gradient_norm > 1e-5 else 0.35
    direction_norm = max(1e-6, float(np.hypot(direction_x, direction_y)))
    direction_x /= direction_norm
    direction_y /= direction_norm
    shadow_length = int(_clamp(height * (0.16 if retry else 0.12), height * 0.06, height * 0.25))
    dx = direction_x * shadow_length
    dy = max(1.0, direction_y * shadow_length)
    contact_y = int(np.median([point[1] for point in points]))
    cast_minimum_confidence = 0.35
    layout_retry = bool(support.get("layout_retry", False))
    cast_enabled = confidence >= cast_minimum_confidence and not layout_retry
    cast_opacity = _clamp(
        0.08 + confidence * 0.08 + (0.02 if retry else 0.0),
        0.08,
        0.16,
    )
    flatten = _clamp(0.12 + confidence * 0.08, 0.12, 0.20)
    if cast_enabled:
        shear = dx / max(1.0, float(height))
        transform = np.array(
            [
                [1.0, -shear, shear * contact_y + dx * 0.25],
                [0.0, -flatten, contact_y * (1.0 + flatten) + dy * 0.25],
            ],
            dtype=np.float32,
        )
        cast_source = np.round(alpha_full.astype(np.float32) * cast_opacity).astype(np.uint8)
        cast_raw = cv2.warpAffine(cast_source, transform, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
        near_blur = _odd(max(3, int(width * 0.012)))
        far_blur = _odd(max(5, int(width * (0.036 if retry else 0.028))))
        cast_near = cv2.GaussianBlur(cast_raw, (near_blur, near_blur), 0)
        cast_far = cv2.GaussianBlur(cast_raw, (far_blur, far_blur), 0)
        grid_y, grid_x = np.mgrid[0:canvas_h, 0:canvas_w]
        center_x = x + width / 2.0
        projection = (
            (grid_x.astype(np.float32) - center_x) * direction_x
            + (grid_y.astype(np.float32) - contact_y) * direction_y
        )
        distance_weight = np.clip(projection / max(1.0, float(shadow_length)), 0.0, 1.0)
        cast = np.round(
            cast_near.astype(np.float32) * (1.0 - distance_weight)
            + cast_far.astype(np.float32) * distance_weight
        ).astype(np.uint8)

    point_array = np.array(points, dtype=np.int32)
    point_values = contact[point_array[:, 1], point_array[:, 0]]
    contact_coverage = float(np.mean(point_values > 8)) if len(point_values) else 0.0
    direction_consistent = (
        (dx * -gradient_x + dy * -gradient_y) >= -1e-5 if gradient_norm > 1e-5 else True
    )
    if not cast_enabled:
        direction_consistent = True
    cast_disabled_reason = "none"
    if layout_retry:
        cast_disabled_reason = "layout_retry"
    elif confidence < cast_minimum_confidence:
        cast_disabled_reason = "low_support_confidence"
    return contact, cast, {
        "enabled": True,
        "method": "bottom_contour_contact_and_silhouette_cast",
        "background_luminance": round(luminance, 3),
        "contact_opacity": contact_opacity,
        "contact_thickness_px": thickness,
        "contact_horizontal_radius_px": horizontal_radius,
        "contact_blur_kernel": contact_blur,
        "contact_coverage": round(contact_coverage, 4),
        "cast_enabled": cast_enabled,
        "cast_disabled_reason": cast_disabled_reason,
        "cast_minimum_support_confidence": cast_minimum_confidence,
        "cast_opacity": round(float(cast_opacity), 4) if cast_enabled else 0.0,
        "cast_flatten_ratio": round(float(flatten), 4) if cast_enabled else 0.0,
        "cast_direction": [round(float(dx), 3), round(float(dy), 3)],
        "cast_length_px": shadow_length,
        "cast_blur_near_px": near_blur if cast_enabled else 0,
        "cast_blur_far_px": far_blur if cast_enabled else 0,
        "direction_consistent": bool(direction_consistent),
        "support_confidence": round(confidence, 3),
    }


def _shadow_rgba(alpha: np.ndarray) -> Image.Image:
    image = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    image[:, :, 3] = alpha
    return _pil_rgba(image)


def _place_rgba(size: tuple[int, int], rgba: np.ndarray, x: int, y: int) -> Image.Image:
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.alpha_composite(_pil_rgba(rgba), (x, y))
    return canvas


def _composite(background: Image.Image, contact: np.ndarray, cast: np.ndarray, product_layer: Image.Image) -> Image.Image:
    canvas = background.convert("RGBA")
    canvas = Image.alpha_composite(canvas, _shadow_rgba(cast))
    canvas = Image.alpha_composite(canvas, _shadow_rgba(contact))
    canvas = Image.alpha_composite(canvas, product_layer)
    return canvas.convert("RGB")


def harmonize_product(
    background: Image.Image,
    layout: SceneLayout,
    product_image: str | None,
    *,
    options: FusionOptions | None = None,
) -> FusionResult:
    """Build an identity-safe deterministic composite and inspectable artifacts."""

    options = options or FusionOptions()
    if not product_image or not Path(product_image).exists():
        raise FileNotFoundError(f"product image does not exist: {product_image}")

    background_rgb = background.convert("RGB")
    background_array = np.asarray(background_rgb, dtype=np.uint8)
    x, y, box_w, box_h = [int(value) for value in layout.product.bbox]
    product_rgba, mask_report, local_masks = _prepare_product(product_image, layout.product.bbox, options)
    product_h, product_w = product_rgba.shape[:2]
    initial_x = x + (box_w - product_w) // 2
    initial_y = y + max(0, box_h - product_h - max(4, box_h // 40))
    local_contact_points = _bottom_contour(local_masks["binary"])
    local_span = _contact_span(local_contact_points, product_h) or (0, product_w - 1)
    contact_span = (initial_x + local_span[0], initial_x + local_span[1])
    support = _support_line(
        background_array,
        (initial_x, initial_y, product_w, product_h),
        layout.product.placement_mode,
        options.support_retry,
        contact_span,
        (x, x + box_w - 1),
    )
    global_x = int(
        _clamp(
            initial_x + int(support.get("horizontal_shift_px", 0) or 0),
            0,
            background.width - product_w,
        )
    )
    global_y = int(_clamp(initial_y + int(support["vertical_shift_px"]), 0, background.height - product_h))

    decontaminated = product_rgba.copy()
    harmonized, light_preview, harmonization_report, reference_ring = _harmonize(
        decontaminated,
        background_array,
        global_x,
        global_y,
        options.harmonization_strength,
    )
    alpha_full = _full_mask(background.size, harmonized[:, :, 3], global_x, global_y)
    light_gradient = harmonization_report["light_plane"]["gradient"]
    contact, cast, shadow_report = _shadows(
        alpha_full,
        background_array,
        (global_x, global_y, product_w, product_h),
        support,
        light_gradient,
        options.shadow_retry,
    )
    product_layer = _place_rgba(background.size, harmonized, global_x, global_y)
    final = _composite(background_rgb, contact, cast, product_layer)

    raw_full = _full_mask(background.size, local_masks["raw"], global_x, global_y)
    clean_full = alpha_full
    inner_full = _full_mask(background.size, local_masks["inner"], global_x, global_y)
    edge_full = _full_mask(background.size, local_masks["edge"], global_x, global_y)
    ring_full = reference_ring
    contact_points = _bottom_contour(alpha_full)
    contact_band_points = _contact_band_points(contact_points, product_h)
    contact_y = (
        int(np.median([point[1] for point in contact_band_points]))
        if contact_band_points
        else None
    )
    support_overlap = _support_overlap_ratio(contact_points, support, product_h)

    support_overlay = background_rgb.copy()
    draw = ImageDraw.Draw(support_overlay)
    if support.get("line"):
        draw.line(tuple(support["line"]), fill=(12, 180, 70), width=4)
    if contact_y is not None:
        draw.line((global_x, contact_y, global_x + product_w, contact_y), fill=(230, 50, 45), width=3)
    draw.rectangle(
        (initial_x, initial_y, initial_x + product_w, initial_y + product_h),
        outline=(235, 145, 30),
        width=2,
    )
    draw.rectangle(
        (global_x, global_y, global_x + product_w, global_y + product_h),
        outline=(25, 120, 240),
        width=3,
    )

    original_layer = _place_rgba(background.size, decontaminated, global_x, global_y)
    harmonized_layer = product_layer
    report = {
        "backend": "harmonize",
        "identity_policy": "opaque_core_locked",
        "product_path": str(product_image),
        "product_bbox": list(layout.product.bbox),
        "placement": {
            "initial_global_bbox": [initial_x, initial_y, product_w, product_h],
            "final_global_bbox": [global_x, global_y, product_w, product_h],
            "contact_y": contact_y,
            "horizontal_overlap_ratio": round(support_overlap, 4),
            **support,
        },
        "mask": mask_report,
        "harmonization": harmonization_report,
        "shadow": shadow_report,
        "retry_options": {
            "extra_erode_px": options.extra_erode_px,
            "extra_feather_px": options.extra_feather_px,
            "support_retry": options.support_retry,
            "shadow_retry": options.shadow_retry,
        },
        "fill_refine": {
            "enabled": False,
            "status": "not_requested",
        },
    }
    artifacts = {
        "mask_raw.png": _pil_l(raw_full),
        "mask_clean.png": _pil_l(clean_full),
        "mask_inner_ring.png": _pil_l(inner_full),
        "mask_edge_band.png": _pil_l(edge_full),
        "reference_ring.png": _pil_l(ring_full),
        "product_decontaminated.png": original_layer,
        "mask_clean_composite.png": Image.alpha_composite(
            background_rgb.convert("RGBA"), original_layer
        ).convert("RGB"),
        "product_color_matched.png": harmonized_layer,
        "light_field.png": _pil_l(light_preview),
        "product_harmonized.png": harmonized_layer,
        "harmonize_only_composite.png": Image.alpha_composite(
            background_rgb.convert("RGBA"), harmonized_layer
        ).convert("RGB"),
        "support_overlay.png": support_overlay,
        "contact_shadow.png": _shadow_rgba(contact),
        "cast_shadow.png": _shadow_rgba(cast),
        "composite_v2.png": final,
    }
    masks = {
        "raw": _pil_l(raw_full),
        "clean": _pil_l(clean_full),
        "inner": _pil_l(inner_full),
        "edge": _pil_l(edge_full),
        "reference_ring": _pil_l(ring_full),
        "contact_shadow": _pil_l(contact),
        "cast_shadow": _pil_l(cast),
    }
    geometry = {
        "global_bbox": [global_x, global_y, product_w, product_h],
        "support": support,
        "contact_y": contact_y,
        "light_gradient": light_gradient,
    }
    return FusionResult(image=final, report=report, artifacts=artifacts, masks=masks, geometry=geometry)


def powerpaint_edit_mask(result: FusionResult) -> Image.Image:
    """Return the full-canvas edge/contact mask allowed for generative refinement."""

    edge = np.asarray(result.masks["edge"].convert("L"), dtype=np.uint8)
    contact = np.asarray(result.masks["contact_shadow"].convert("L"), dtype=np.uint8)
    cast = np.asarray(result.masks["cast_shadow"].convert("L"), dtype=np.uint8)
    editable = np.maximum(edge, np.maximum(contact, cast))
    editable = cv2.dilate(
        (editable > 4).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    return _pil_l(editable)


def core_mask(result: FusionResult, erosion_px: int = 8) -> Image.Image:
    clean = np.asarray(result.masks["clean"].convert("L"), dtype=np.uint8)
    radius = max(1, int(erosion_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    core = cv2.erode((clean >= 242).astype(np.uint8) * 255, kernel)
    return _pil_l(core)
