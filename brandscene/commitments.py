"""SCOPE/EPIC-inspired commitments over existing BrandScene QA artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any, Literal

from .schemas import PipelineInput, SceneLayout, to_jsonable
from .skills import selected_domain_skills


CommitmentStatus = Literal["pass", "fail", "uncertain"]


def _commitment(
    commitment_id: str,
    category: str,
    owner: str,
    severity: str,
    verifier: str,
    status: CommitmentStatus,
    retry_target: str,
    reason: str,
    evidence: list[str],
) -> dict[str, Any]:
    return {
        "id": commitment_id,
        "category": category,
        "owner": owner,
        "severity": severity,
        "verifier": verifier,
        "status": status,
        "evidence": evidence,
        "retry_target": retry_target,
        "reason": reason,
    }


def _bool_status(value: Any) -> CommitmentStatus:
    if value is True:
        return "pass"
    if value is False:
        return "fail"
    return "uncertain"


def _warning_types(report: dict[str, Any]) -> set[str]:
    return {
        str(item.get("type", ""))
        for item in report.get("warnings", []) or []
        if isinstance(item, dict)
    }


def build_generation_spec(request: PipelineInput, layout: SceneLayout) -> dict[str, Any]:
    """Build the fixed visual program; retries must not silently change it."""

    return {
        "schema_version": 1,
        "scene_id": layout.scene_id,
        "input": to_jsonable(request),
        "entities": [
            {
                "id": "product_001",
                "name": layout.product.name,
                "description": layout.product.description,
                "requires_reference": layout.product.requires_reference,
                "placement_mode": layout.product.placement_mode,
            }
        ],
        "constraints": [
            {"id": "entity.product_present", "category": "entity", "owner": "fusion", "severity": "hard"},
            {"id": "identity.product_locked", "category": "identity", "owner": "fusion", "severity": "hard"},
            {"id": "layout.bbox_valid", "category": "layout", "owner": "layout", "severity": "hard"},
            {"id": "layout.text_separated", "category": "layout", "owner": "layout", "severity": "high"},
            {"id": "relation.product_grounded", "category": "relation", "owner": "fusion", "severity": "high"},
            {"id": "lighting.local_coherence", "category": "lighting", "owner": "fusion", "severity": "high"},
            {"id": "text.copy_exact", "category": "text", "owner": "text", "severity": "hard"},
            {"id": "text.copy_readable", "category": "text", "owner": "text", "severity": "high"},
            {"id": "background.reserved_area_clean", "category": "background", "owner": "background", "severity": "high"},
            {"id": "ad_quality.poster_like", "category": "ad_quality", "owner": "final_qa", "severity": "soft"},
        ],
        "layout": to_jsonable(layout),
        "skills": selected_domain_skills(),
        "policy": {
            "fixed_during_retry": True,
            "entity_gated": True,
            "max_targeted_candidates_per_failure": 2,
        },
    }


def build_commitment_report(
    *,
    request: PipelineInput,
    layout: SceneLayout,
    layout_quality: dict[str, Any],
    fusion_report: dict[str, Any],
    fusion_qa_report: dict[str, Any] | None,
    quality_report: dict[str, Any],
    visual_qa_report: dict[str, Any],
    aesthetic_report: dict[str, Any],
    vlm_qa_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map disconnected QA reports to owned, evidence-bearing commitments."""

    quality_checks = quality_report.get("checks", {}) or {}
    visual_checks = visual_qa_report.get("checks", {}) or {}
    fusion_checks = (fusion_qa_report or {}).get("checks", {}) or {}
    warnings = _warning_types(quality_report)
    errors = quality_report.get("errors", []) or []

    product_available = (quality_checks.get("product_image", {}) or {}).get("available")
    entity_status: CommitmentStatus = "fail" if errors else _bool_status(product_available)

    backend = str(fusion_report.get("backend", "unknown"))
    identity_check = fusion_checks.get("identity_protection", {}) or {}
    if identity_check.get("pass") is False:
        identity_status: CommitmentStatus = "fail"
    elif backend in {"composite", "harmonize", "dry_run"} and identity_check.get("core_lock_ratio", 1.0) >= 0.95:
        identity_status = "pass"
    else:
        identity_status = "uncertain"

    x, y, width, height = [int(value) for value in layout.product.bbox]
    bbox_valid = x >= 0 and y >= 0 and width > 0 and height > 0
    bbox_status: CommitmentStatus = "pass" if bbox_valid and layout_quality.get("status") != "error" else "fail"

    overlap = visual_checks.get("text_overlap", {}) or {}
    overlap_status = _bool_status(overlap.get("pass"))

    support = fusion_checks.get("support_alignment", {}) or {}
    support_status = _bool_status(support.get("pass"))
    if support_status == "uncertain" and support.get("layout_retry") is True:
        support_status = "fail"

    lighting = fusion_checks.get("lighting_mismatch", {}) or {}
    lighting_status = _bool_status(lighting.get("pass"))

    if not layout.texts:
        text_exact_status: CommitmentStatus = "pass"
    else:
        ocr = quality_checks.get("ocr") or {}
        if any(item == "ocr_text_mismatch" for item in warnings):
            text_exact_status = "fail"
        elif ocr.get("available") is True and all(item.get("pass") for item in ocr.get("items", [])):
            text_exact_status = "pass"
        else:
            text_exact_status = "uncertain"

    text_readability_failures = {"text_low_contrast", "text_does_not_fit", "text_font_too_small"}
    text_readable_status: CommitmentStatus = "fail" if warnings & text_readability_failures else "pass"

    background_names = (
        "background_reserved_area",
        "background_product_surrounding",
        "background_busyness",
    )
    background_values = [
        (visual_checks.get(name, {}) or {}).get("pass")
        for name in background_names
        if visual_checks.get(name) is not None
    ]
    if any(value is False for value in background_values):
        background_status: CommitmentStatus = "fail"
    elif background_values and all(value is True for value in background_values):
        background_status = "pass"
    else:
        background_status = "uncertain"

    aesthetic_status: CommitmentStatus
    if aesthetic_report.get("status") == "pass":
        aesthetic_status = "pass"
    elif aesthetic_report.get("status") == "fail":
        aesthetic_status = "fail"
    else:
        aesthetic_status = "uncertain"

    commitments = [
        _commitment("entity.product_present", "entity", "fusion", "hard", "deterministic", entity_status, "fusion", "reference_product_is_available_and_composited" if entity_status == "pass" else "product_presence_not_verified", ["quality_report.json", "product_composite.png"]),
        _commitment("identity.product_locked", "identity", "fusion", "hard", "deterministic", identity_status, "fusion", "product_geometry_and_core_are_locked" if identity_status == "pass" else "product_identity_lock_failed_or_unverified", ["fusion_report.json", "fusion_qa.json"]),
        _commitment("layout.bbox_valid", "layout", "layout", "hard", "deterministic", bbox_status, "layout", "bbox_is_inside_the_validated_canvas" if bbox_status == "pass" else "bbox_or_layout_is_invalid", ["layout.json", "layout_quality.json", "bbox_overlay.png"]),
        _commitment("layout.text_separated", "layout", "layout", "high", "heuristic", overlap_status, "layout", "text_and_product_regions_are_separated" if overlap_status == "pass" else "text_product_overlap_failed_or_unverified", ["bbox_overlay.png", "visual_qa.json"]),
        _commitment("relation.product_grounded", "relation", "fusion", "high", "diagnostic", support_status, "support_estimation", "support_alignment_check", ["fusion/support_overlay.png", "fusion_qa.json"]),
        _commitment("lighting.local_coherence", "lighting", "fusion", "high", "diagnostic", lighting_status, "lighting_harmonization", "lighting_diagnostic_requires_calibration_or_vlm", ["fusion/light_field.png", "fusion_qa.json"]),
        _commitment("text.copy_exact", "text", "text", "hard", "ocr", text_exact_status, "text", "ocr_matches_requested_copy" if text_exact_status == "pass" else "ocr_failed_or_unavailable", ["poster_text.json", "quality_report.json"]),
        _commitment("text.copy_readable", "text", "text", "high", "deterministic", text_readable_status, "text", "text_fit_and_contrast_checks", ["poster_text.json", "quality_report.json"]),
        _commitment("background.reserved_area_clean", "background", "background", "high", "heuristic", background_status, "background", "reserved_product_and_copy_regions_are_clean" if background_status == "pass" else "background_cleanliness_failed_or_unverified", ["background.png", "visual_qa.json"]),
        _commitment("ad_quality.poster_like", "ad_quality", "final_qa", "soft", "aesthetic", aesthetic_status, "review", "aesthetic_qa_result", ["final_poster.png", "aesthetic_qa.json"]),
    ]

    if vlm_qa_report:
        for item in commitments:
            item["vlm_supplement"] = {
                "available": True,
                "retry_target": vlm_qa_report.get("retry_target", "none"),
                "reason": vlm_qa_report.get("reason", ""),
            }

    counts = Counter(item["status"] for item in commitments)
    hard_failures = [item["id"] for item in commitments if item["severity"] == "hard" and item["status"] == "fail"]
    hard_uncertain = [item["id"] for item in commitments if item["severity"] == "hard" and item["status"] == "uncertain"]
    high_failures = [item["id"] for item in commitments if item["severity"] == "high" and item["status"] == "fail"]
    unresolved = [item["id"] for item in commitments if item["status"] == "uncertain"]
    if hard_failures:
        overall_status = "fail"
    elif hard_uncertain or high_failures or unresolved:
        overall_status = "manual_review"
    else:
        overall_status = "pass"
    first_failure = next((item for item in commitments if item["status"] == "fail"), None)
    first_uncertain = next((item for item in commitments if item["status"] == "uncertain"), None)
    return {
        "schema_version": 1,
        "scene_id": layout.scene_id,
        "overall_status": overall_status,
        "entity_gate_passed": not hard_failures and not hard_uncertain,
        "commitments": commitments,
        "summary": {
            "counts": dict(counts),
            "hard_failures": hard_failures,
            "hard_uncertain": hard_uncertain,
            "high_failures": high_failures,
            "unresolved": unresolved,
            "retry_target": first_failure["retry_target"] if first_failure else ("review" if first_uncertain else "none"),
            "reason": first_failure["reason"] if first_failure else (
                f"unresolved_commitment:{first_uncertain['id']}" if first_uncertain else "all_commitments_passed"
            ),
        },
    }
