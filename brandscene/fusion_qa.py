"""Fusion-specific QA and deterministic retry routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .fusion_v2 import FusionOptions, FusionResult


THRESHOLD_KEYS = {
    "edge_halo": "edge_halo_max",
    "boundary_sharpness_mismatch": "boundary_sharpness_mismatch_max",
    "lighting_delta_l": "lighting_delta_l_max",
    "lighting_delta_ab": "lighting_delta_ab_max",
    "lighting_gradient_mismatch": "lighting_gradient_mismatch_max",
    "contact_gap_px": "contact_gap_px_max",
    "support_confidence": "support_confidence_min",
    "support_overlap": "support_overlap_min",
    "contact_coverage": "contact_coverage_min",
    "core_lock_ratio": "core_lock_ratio_min",
}

CHECK_KINDS = {
    "edge_halo": "diagnostic_feature",
    "boundary_sharpness_mismatch": "diagnostic_feature",
    "lighting_mismatch": "diagnostic_feature",
    "support_alignment": "diagnostic_feature",
    "shadow_alignment": "diagnostic_feature",
    "identity_protection": "hard_invariant",
}


def load_fusion_thresholds(path: str | Path | None) -> dict[str, float] | None:
    if path is None:
        return None
    threshold_path = Path(path)
    if not threshold_path.exists():
        return None
    payload = json.loads(threshold_path.read_text(encoding="utf-8"))
    raw = payload.get("thresholds", payload)
    thresholds = {}
    for key in THRESHOLD_KEYS.values():
        if key in raw:
            thresholds[key] = float(raw[key])
    return thresholds if thresholds else None


def _gradient_energy(image: np.ndarray, mask: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    magnitude = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    selected = magnitude[mask]
    return float(np.mean(selected)) if selected.size else 0.0


def _masked_lab_stats(image: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    values = lab[mask]
    if values.size == 0:
        return 0.0, 128.0, 128.0
    return tuple(float(value) for value in np.mean(values, axis=0))


def _raw_metrics(
    result: FusionResult,
    background: Image.Image,
    *,
    core_lock_ratio: float,
) -> dict[str, Any]:
    background_rgb = np.asarray(background.convert("RGB"), dtype=np.uint8)
    final_rgb = np.asarray(result.image.convert("RGB"), dtype=np.uint8)
    clean = np.asarray(result.masks["clean"].convert("L"), dtype=np.uint8)
    edge = np.asarray(result.masks["edge"].convert("L"), dtype=np.uint8)
    inner = np.asarray(result.masks["inner"].convert("L"), dtype=np.uint8)
    ring = np.asarray(result.masks["reference_ring"].convert("L"), dtype=np.uint8)
    harmonized_rgba = np.asarray(result.artifacts["product_harmonized.png"].convert("RGBA"), dtype=np.uint8)
    original_rgba = np.asarray(
        result.artifacts["product_decontaminated.png"].convert("RGBA"), dtype=np.uint8
    )

    alpha = harmonized_rgba[:, :, 3].astype(np.float32) / 255.0
    # Evaluate the full inside/outside edge band, excluding intentionally
    # synthesized contact/cast shadows at the product base.
    contact_shadow = np.asarray(result.masks["contact_shadow"].convert("L"), dtype=np.uint8)
    cast_shadow = np.asarray(result.masks["cast_shadow"].convert("L"), dtype=np.uint8)
    shadow_region = cv2.dilate(
        ((contact_shadow > 4) | (cast_shadow > 4)).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ) > 0
    transition = (edge > 0) & ~shadow_region
    if not np.any(transition):
        transition = edge > 0
    expected = (
        harmonized_rgba[:, :, :3].astype(np.float32) * alpha[:, :, None]
        + background_rgb.astype(np.float32) * (1.0 - alpha[:, :, None])
    )
    residual = np.mean(np.abs(final_rgb.astype(np.float32) - expected), axis=2) / 255.0
    residual_score = float(np.mean(residual[transition])) if np.any(transition) else 0.0
    decontamination_delta = float(
        (result.report.get("mask", {}) or {}).get("edge_decontamination_mean_delta", 0.0) or 0.0
    )
    edge_halo_score = float(min(1.0, residual_score * 4.0))

    edge_energy = _gradient_energy(final_rgb, transition)
    ring_energy = _gradient_energy(background_rgb, ring > 0)
    sharpness_score = float(
        min(1.0, abs(np.log((edge_energy + 1.0) / (ring_energy + 1.0))) / 4.0)
    )

    foreground_mask = inner >= 250
    background_mask = ring > 0
    fg_l, fg_a, fg_b = _masked_lab_stats(harmonized_rgba[:, :, :3], foreground_mask)
    original_l, original_a, original_b = _masked_lab_stats(
        original_rgba[:, :, :3], foreground_mask
    )
    bg_l, bg_a, bg_b = _masked_lab_stats(background_rgb, background_mask)
    harmonization = result.report.get("harmonization", {}) or {}
    channel_adjustments = {
        str(item.get("channel")): float(item.get("applied_shift", 0.0) or 0.0)
        for item in harmonization.get("channels", [])
        if isinstance(item, dict)
    }
    strength = float(harmonization.get("strength", 0.0) or 0.0)
    protected_strength = float(harmonization.get("protected_strength", strength) or strength)
    protected_ratio = float(harmonization.get("protected_pixel_ratio", 0.0) or 0.0)
    effective_strength = strength * (1.0 - protected_ratio) + protected_strength * protected_ratio
    actual_adjustment = [fg_l - original_l, fg_a - original_a, fg_b - original_b]
    planned_adjustment = [
        channel_adjustments.get("L", 0.0) * effective_strength,
        channel_adjustments.get("a", 0.0) * effective_strength,
        channel_adjustments.get("b", 0.0) * effective_strength,
    ]
    delta_l = abs(actual_adjustment[0] - planned_adjustment[0])
    delta_ab = float(
        np.hypot(
            actual_adjustment[1] - planned_adjustment[1],
            actual_adjustment[2] - planned_adjustment[2],
        )
    )

    original_lab = cv2.cvtColor(original_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    harmonized_lab = cv2.cvtColor(harmonized_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    applied_l = harmonized_lab[:, :, 0] - original_lab[:, :, 0]
    ys, xs = np.nonzero(foreground_mask)
    applied_gradient = np.array([0.0, 0.0], dtype=np.float32)
    if len(xs) >= 16:
        x_norm = (xs.astype(np.float32) / max(1, applied_l.shape[1] - 1)) * 2.0 - 1.0
        y_norm = (ys.astype(np.float32) / max(1, applied_l.shape[0] - 1)) * 2.0 - 1.0
        design = np.column_stack([x_norm, y_norm, np.ones_like(x_norm)])
        coefficients, _, _, _ = np.linalg.lstsq(design, applied_l[ys, xs], rcond=None)
        applied_gradient = coefficients[:2].astype(np.float32)
    background_gradient = np.asarray(
        (harmonization.get("light_plane", {}) or {}).get("gradient", [0.0, 0.0]),
        dtype=np.float32,
    )
    applied_norm = float(np.linalg.norm(applied_gradient))
    background_norm = float(np.linalg.norm(background_gradient))
    if applied_norm < 0.05 or background_norm < 0.05:
        gradient_mismatch = 0.0
    else:
        cosine = float(
            np.clip(
                np.dot(applied_gradient, background_gradient)
                / (applied_norm * background_norm),
                -1.0,
                1.0,
            )
        )
        gradient_mismatch = (1.0 - cosine) / 2.0

    placement = result.report.get("placement", {}) or {}
    support_y = placement.get("support_y")
    contact_y = placement.get("contact_y")
    placement_mode = placement.get("placement_mode", "supported")
    if placement_mode == "floating":
        contact_gap = 0
        support_confidence = 1.0
        support_overlap = 1.0
    else:
        contact_gap = abs(int(contact_y) - int(support_y)) if contact_y is not None and support_y is not None else 999
        support_confidence = float(placement.get("confidence", 0.0) or 0.0)
        support_overlap = float(placement.get("horizontal_overlap_ratio", 0.0) or 0.0)

    shadow = result.report.get("shadow", {}) or {}
    contact_coverage = float(shadow.get("contact_coverage", 0.0) or 0.0)
    cast_enabled = bool(shadow.get("cast_enabled", False))
    direction_consistent = bool(shadow.get("direction_consistent", False)) or not cast_enabled
    if placement_mode == "floating":
        contact_coverage = 1.0
        direction_consistent = True

    return {
        "edge_halo": {
            "score": round(edge_halo_score, 4),
            "blend_residual": round(residual_score, 4),
            "decontamination_delta": round(decontamination_delta, 3),
            "source_contamination_diagnostic": round(
                min(1.0, decontamination_delta / 30.0), 4
            ),
        },
        "boundary_sharpness_mismatch": {
            "score": round(sharpness_score, 4),
            "edge_energy": round(edge_energy, 3),
            "background_ring_energy": round(ring_energy, 3),
        },
        "lighting_mismatch": {
            "delta_l": round(delta_l, 3),
            "delta_ab": round(delta_ab, 3),
            "gradient_mismatch": round(gradient_mismatch, 4),
            "applied_gradient": [round(float(value), 4) for value in applied_gradient],
            "background_gradient": [round(float(value), 4) for value in background_gradient],
            "actual_adjustment_lab": [round(float(value), 3) for value in actual_adjustment],
            "planned_adjustment_lab": [round(float(value), 3) for value in planned_adjustment],
            "material_contrast_delta_l": round(abs(fg_l - bg_l), 3),
            "material_contrast_delta_ab": round(
                float(np.hypot(fg_a - bg_a, fg_b - bg_b)), 3
            ),
            "foreground_lab_mean": [round(fg_l, 3), round(fg_a, 3), round(fg_b, 3)],
            "background_lab_mean": [round(bg_l, 3), round(bg_a, 3), round(bg_b, 3)],
        },
        "support_alignment": {
            "contact_gap_px": int(contact_gap),
            "support_confidence": round(support_confidence, 4),
            "horizontal_overlap_ratio": round(support_overlap, 4),
            "horizontal_shift_px": int(placement.get("horizontal_shift_px", 0) or 0),
            "requested_horizontal_shift_px": int(
                placement.get("requested_horizontal_shift_px", 0) or 0
            ),
            "maximum_horizontal_shift_px": int(
                placement.get("maximum_horizontal_shift_px", 0) or 0
            ),
            "placement_mode": placement_mode,
            "support_source": placement.get("source"),
            "layout_retry": bool(placement.get("layout_retry", False)),
        },
        "shadow_alignment": {
            "contact_coverage": round(contact_coverage, 4),
            "direction_consistent": direction_consistent,
            "cast_enabled": cast_enabled,
        },
        "identity_protection": {
            "core_lock_ratio": round(float(core_lock_ratio), 4),
        },
    }


def _apply_thresholds(checks: dict[str, Any], thresholds: dict[str, float]) -> None:
    edge_limit = thresholds.get("edge_halo_max")
    sharp_limit = thresholds.get("boundary_sharpness_mismatch_max")
    delta_l_limit = thresholds.get("lighting_delta_l_max")
    delta_ab_limit = thresholds.get("lighting_delta_ab_max")
    gradient_limit = thresholds.get("lighting_gradient_mismatch_max")
    gap_limit = thresholds.get("contact_gap_px_max")
    confidence_min = thresholds.get("support_confidence_min")
    overlap_min = thresholds.get("support_overlap_min")
    coverage_min = thresholds.get("contact_coverage_min")
    core_min = thresholds.get("core_lock_ratio_min", 0.95)

    checks["edge_halo"]["pass"] = (
        None if edge_limit is None else checks["edge_halo"]["score"] <= edge_limit
    )
    checks["boundary_sharpness_mismatch"]["pass"] = (
        None
        if sharp_limit is None
        else checks["boundary_sharpness_mismatch"]["score"] <= sharp_limit
    )
    lighting_limits_available = any(
        value is not None for value in (delta_l_limit, delta_ab_limit, gradient_limit)
    )
    checks["lighting_mismatch"]["pass"] = None if not lighting_limits_available else (
        (delta_l_limit is None or checks["lighting_mismatch"]["delta_l"] <= delta_l_limit)
        and (delta_ab_limit is None or checks["lighting_mismatch"]["delta_ab"] <= delta_ab_limit)
        and (gradient_limit is None or checks["lighting_mismatch"]["gradient_mismatch"] <= gradient_limit)
    )
    support = checks["support_alignment"]
    support_limits_available = any(
        value is not None for value in (gap_limit, confidence_min, overlap_min)
    )
    support["pass"] = None if not support_limits_available else (
        support["placement_mode"] == "floating"
        or (
            (gap_limit is None or support["contact_gap_px"] <= gap_limit)
            and (confidence_min is None or support["support_confidence"] >= confidence_min)
            and (overlap_min is None or support["horizontal_overlap_ratio"] >= overlap_min)
            and not support["layout_retry"]
        )
    )
    shadow = checks["shadow_alignment"]
    shadow["pass"] = None if coverage_min is None else (
        shadow["contact_coverage"] >= coverage_min and shadow["direction_consistent"]
    )
    checks["identity_protection"]["pass"] = checks["identity_protection"]["core_lock_ratio"] >= core_min


def _route(checks: dict[str, Any]) -> tuple[str, str]:
    if checks["identity_protection"].get("pass") is False:
        return "identity_protection", "product_core_changed"
    if checks["support_alignment"].get("pass") is False:
        return "support_alignment", "product_is_not_aligned_to_support_surface"
    if checks["edge_halo"].get("pass") is False:
        return "edge_halo", "product_boundary_has_residual_halo"
    if checks["boundary_sharpness_mismatch"].get("pass") is False:
        return "boundary_sharpness_mismatch", "product_boundary_sharpness_mismatches_background"
    if checks["lighting_mismatch"].get("pass") is False:
        return "lighting_mismatch", "foreground_and_background_photometric_statistics_mismatch"
    if checks["shadow_alignment"].get("pass") is False:
        return "shadow_alignment", "contact_or_cast_shadow_is_inconsistent"
    return "none", "all_calibrated_fusion_checks_passed"


def build_fusion_qa_report(
    *,
    result: FusionResult,
    background: Image.Image,
    thresholds_path: str | Path | None,
    core_lock_ratio: float = 1.0,
    thresholds_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    checks = _raw_metrics(result, background, core_lock_ratio=core_lock_ratio)
    for name, check in checks.items():
        check["kind"] = CHECK_KINDS[name]
    thresholds = thresholds_override or load_fusion_thresholds(thresholds_path)
    if not thresholds:
        for name, check in checks.items():
            check["pass"] = (
                check["core_lock_ratio"] >= 0.95
                if name == "identity_protection"
                else None
            )
        identity_failed = checks["identity_protection"]["pass"] is False
        return {
            "status": "fail" if identity_failed else "warn",
            "mode": "report_only",
            "calibrated": False,
            "thresholds_path": str(thresholds_path) if thresholds_path else None,
            "checks": checks,
            "retry_target": "identity_protection" if identity_failed else "none",
            "reason": "product_core_changed" if identity_failed else "fusion_thresholds_unavailable_report_only",
            "warnings": (
                ["product_core_changed"]
                if identity_failed
                else ["fusion_qa_requires_human_calibration_before_automatic_routing"]
            ),
            "interpretation": {
                "hard_invariants": ["identity_protection"],
                "diagnostic_features": [name for name in checks if name != "identity_protection"],
                "perceptual_quality": "requires_human_labels_or_optional_vlm",
            },
        }

    _apply_thresholds(checks, thresholds)
    retry_target, reason = _route(checks)
    failures = [name for name, check in checks.items() if check.get("pass") is False]
    unresolved = [name for name, check in checks.items() if check.get("pass") is None]
    return {
        "status": "fail" if failures else ("warn" if unresolved else "pass"),
        "mode": "calibrated_partial" if unresolved else "calibrated",
        "calibrated": True,
        "thresholds_path": str(thresholds_path) if thresholds_path else "override",
        "thresholds": thresholds,
        "checks": checks,
        "retry_target": retry_target,
        "reason": reason,
        "warnings": failures + [f"unresolved:{name}" for name in unresolved],
        "interpretation": {
            "hard_invariants": ["identity_protection"],
            "diagnostic_features": [name for name in checks if name != "identity_protection"],
            "perceptual_quality": "thresholds_are_calibrated_proxies_not_direct_naturalness_scores",
        },
    }


def retry_options(report: dict[str, Any], previous: FusionOptions) -> FusionOptions:
    target = str(report.get("retry_target", "none"))
    if target == "edge_halo":
        return FusionOptions(
            harmonization_strength=previous.harmonization_strength,
            extra_erode_px=previous.extra_erode_px + 2,
            extra_feather_px=previous.extra_feather_px + 2,
            support_retry=previous.support_retry,
            shadow_retry=previous.shadow_retry,
        )
    if target == "boundary_sharpness_mismatch":
        return FusionOptions(
            harmonization_strength=previous.harmonization_strength,
            extra_erode_px=previous.extra_erode_px,
            extra_feather_px=previous.extra_feather_px + 2,
            support_retry=previous.support_retry,
            shadow_retry=previous.shadow_retry,
        )
    if target == "lighting_mismatch":
        return FusionOptions(
            harmonization_strength=min(0.70, previous.harmonization_strength + 0.15),
            extra_erode_px=previous.extra_erode_px,
            extra_feather_px=previous.extra_feather_px,
            support_retry=previous.support_retry,
            shadow_retry=previous.shadow_retry,
        )
    if target == "support_alignment":
        return FusionOptions(
            harmonization_strength=previous.harmonization_strength,
            extra_erode_px=previous.extra_erode_px,
            extra_feather_px=previous.extra_feather_px,
            support_retry=True,
            shadow_retry=previous.shadow_retry,
        )
    if target == "shadow_alignment":
        return FusionOptions(
            harmonization_strength=previous.harmonization_strength,
            extra_erode_px=previous.extra_erode_px,
            extra_feather_px=previous.extra_feather_px,
            support_retry=previous.support_retry,
            shadow_retry=True,
        )
    return previous


def report_penalty(report: dict[str, Any]) -> float:
    checks = report.get("checks", {}) or {}
    penalty = 0.0
    penalty += float((checks.get("edge_halo", {}) or {}).get("score", 0.0))
    penalty += float((checks.get("boundary_sharpness_mismatch", {}) or {}).get("score", 0.0))
    penalty += min(1.0, float((checks.get("lighting_mismatch", {}) or {}).get("delta_l", 0.0)) / 40.0)
    penalty += min(1.0, float((checks.get("lighting_mismatch", {}) or {}).get("delta_ab", 0.0)) / 30.0)
    penalty += float(
        (checks.get("lighting_mismatch", {}) or {}).get("gradient_mismatch", 0.0)
    )
    support = checks.get("support_alignment", {}) or {}
    if support.get("placement_mode") != "floating":
        penalty += min(1.0, float(support.get("contact_gap_px", 0.0)) / 12.0)
        penalty += max(0.0, 1.0 - float(support.get("support_confidence", 0.0))) * 0.5
        penalty += max(0.0, 1.0 - float(support.get("horizontal_overlap_ratio", 0.0)))
        if support.get("layout_retry"):
            penalty += 1.0
    penalty += max(0.0, 1.0 - float((checks.get("shadow_alignment", {}) or {}).get("contact_coverage", 1.0)))
    penalty += max(0.0, 1.0 - float((checks.get("identity_protection", {}) or {}).get("core_lock_ratio", 1.0))) * 4.0
    return round(penalty, 6)


def evaluate_refine_acceptance(
    *,
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    backend_status: str,
    core_lock_ratio: float,
) -> dict[str, Any]:
    base_edge_residual = float(
        ((baseline_report.get("checks", {}) or {}).get("edge_halo", {}) or {}).get(
            "blend_residual", 0.0
        )
    )
    candidate_edge_residual = float(
        ((candidate_report.get("checks", {}) or {}).get("edge_halo", {}) or {}).get(
            "blend_residual", 0.0
        )
    )
    edge_residual_safe = candidate_edge_residual <= max(
        base_edge_residual + 0.01, base_edge_residual * 2.0
    )
    calibrated = bool(baseline_report.get("calibrated")) and bool(
        candidate_report.get("calibrated")
    )
    candidate_not_worse = report_penalty(candidate_report) < report_penalty(baseline_report)
    blockers = []
    if backend_status != "completed":
        blockers.append("backend_not_completed")
    if core_lock_ratio < 0.95:
        blockers.append("core_lock_ratio_below_0_95")
    if not calibrated:
        blockers.append("fusion_qa_thresholds_not_calibrated")
    if not edge_residual_safe:
        blockers.append("edge_residual_worsened")
    if not candidate_not_worse:
        blockers.append("fusion_qa_penalty_not_strictly_improved")
    return {
        "accepted": not blockers,
        "blockers": blockers,
        "edge_residual_safe": edge_residual_safe,
        "base_edge_residual": round(base_edge_residual, 4),
        "candidate_edge_residual": round(candidate_edge_residual, 4),
        "baseline_penalty": report_penalty(baseline_report),
        "candidate_penalty": report_penalty(candidate_report),
    }
