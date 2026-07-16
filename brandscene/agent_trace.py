"""Agentic workflow tracing and retry routing for BrandScene Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class AgentTrace:
    mode: str = "linear"
    steps: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)

    def step(self, name: str, status: str = "done", **payload: Any) -> None:
        self.steps.append(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "name": name,
                "status": status,
                "payload": payload,
            }
        )

    def decision(self, *, scene_id: str, retry_target: str, reason: str, **payload: Any) -> None:
        self.decisions.append(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "scene_id": scene_id,
                "retry_target": retry_target,
                "reason": reason,
                "payload": payload,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "steps": self.steps,
            "decisions": self.decisions,
            "summary": {
                "step_count": len(self.steps),
                "decision_count": len(self.decisions),
                "retry_targets": [item["retry_target"] for item in self.decisions],
            },
        }


def route_retry_target(
    *,
    quality_report: dict[str, Any],
    visual_qa_report: dict[str, Any],
    aesthetic_report: dict[str, Any],
    vlm_qa_report: dict[str, Any] | None = None,
    fusion_qa_report: dict[str, Any] | None = None,
    commitment_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a deterministic retry route from available QA reports."""

    if commitment_report:
        summary = commitment_report.get("summary", {}) or {}
        target = str(summary.get("retry_target", "none"))
        if target not in {"none", ""}:
            return {
                "retry_target": target,
                "reason": str(summary.get("reason", "commitment_requires_action")),
                "commitment_driven": True,
            }

    warnings = quality_report.get("warnings", []) or []
    warning_types = {str(item.get("type", "")) for item in warnings if isinstance(item, dict)}
    visual_checks = visual_qa_report.get("checks", {}) if visual_qa_report else {}
    findings = aesthetic_report.get("findings", []) or []
    finding_types = {str(item.get("type", "")) for item in findings if isinstance(item, dict)}

    fusion_identity_failed = (
        (((fusion_qa_report or {}).get("checks", {}) or {}).get("identity_protection", {}) or {}).get("pass")
        is False
    )
    if fusion_qa_report and fusion_qa_report.get("status") == "fail" and (
        fusion_qa_report.get("calibrated") or fusion_identity_failed
    ):
        return {
            "retry_target": "fusion",
            "reason": str(fusion_qa_report.get("reason", "fusion_quality_failed")),
        }

    if "ocr_text_mismatch" in warning_types or "text_low_contrast" in warning_types or "text_does_not_fit" in warning_types:
        return {"retry_target": "text", "reason": "text_or_ocr_quality_failed"}

    if "layout_warning" in warning_types or visual_checks.get("text_overlap", {}).get("pass") is False:
        return {"retry_target": "layout", "reason": "layout_or_text_overlap_failed"}

    background_checks = [
        visual_checks.get("background_reserved_area", {}),
        visual_checks.get("background_product_surrounding", {}),
        visual_checks.get("background_busyness", {}),
    ]
    if any(check and not check.get("pass", True) for check in background_checks):
        return {"retry_target": "background", "reason": "background_interferes_with_product_or_copy"}

    if "product_grounding_weak" in finding_types or "product_too_small" in finding_types:
        return {"retry_target": "fusion", "reason": "product_fusion_or_grounding_weak"}

    if vlm_qa_report:
        target = str(vlm_qa_report.get("retry_target", "none"))
        if target not in {"none", ""}:
            return {"retry_target": target, "reason": str(vlm_qa_report.get("reason", "vlm_requested_retry"))}

    if quality_report.get("status") == "pass" and visual_qa_report.get("status") == "pass":
        return {"retry_target": "none", "reason": "all_heuristic_checks_passed"}

    return {"retry_target": "review", "reason": "qa_warn_requires_manual_or_vlm_review"}
