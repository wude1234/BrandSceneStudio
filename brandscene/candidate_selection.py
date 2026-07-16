"""Lexicographic best-so-far selection with hard-gate rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _warning_types(report: dict[str, Any]) -> set[str]:
    return {
        str(item.get("type", ""))
        for item in report.get("warnings", []) or []
        if isinstance(item, dict)
    }


def assess_candidate(
    *,
    candidate_id: str,
    stage: str,
    quality_report: dict[str, Any],
    visual_qa_report: dict[str, Any],
    aesthetic_report: dict[str, Any],
    fusion_qa_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    warnings = _warning_types(quality_report)
    hard_failures = [str(item.get("type", "quality_error")) for item in quality_report.get("errors", []) or []]
    if "ocr_text_mismatch" in warnings:
        hard_failures.append("ocr_text_mismatch")
    identity = (((fusion_qa_report or {}).get("checks", {}) or {}).get("identity_protection", {}) or {}).get("pass")
    if identity is False:
        hard_failures.append("identity_protection")

    high_failures = [
        name
        for name, check in (visual_qa_report.get("checks", {}) or {}).items()
        if isinstance(check, dict) and check.get("pass") is False
    ]
    for name, check in ((fusion_qa_report or {}).get("checks", {}) or {}).items():
        if name != "identity_protection" and isinstance(check, dict) and check.get("pass") is False:
            high_failures.append(f"fusion:{name}")
    high_failures.extend(
        sorted(warnings & {"text_low_contrast", "text_does_not_fit", "layout_warning"})
    )
    aesthetic_score = float(aesthetic_report.get("score", 0.0) or 0.0)
    rank = [len(hard_failures), len(set(high_failures)), -aesthetic_score]
    return {
        "candidate_id": candidate_id,
        "stage": stage,
        "hard_failures": sorted(set(hard_failures)),
        "high_failures": sorted(set(high_failures)),
        "aesthetic_score": round(aesthetic_score, 6),
        "rank": rank,
    }


def is_strict_improvement(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """Reject ties so repeated retries cannot silently replace best-so-far."""

    return tuple(candidate["rank"]) < tuple(baseline["rank"])


@dataclass
class BestCandidateTracker:
    best: dict[str, Any]
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.attempts:
            self.attempts.append({**self.best, "accepted": True, "reason": "initial_candidate"})

    def consider(self, candidate: dict[str, Any], *, reason: str) -> bool:
        accepted = is_strict_improvement(candidate, self.best)
        self.attempts.append({**candidate, "accepted": accepted, "reason": reason})
        if accepted:
            self.best = candidate
        return accepted

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": "hard_gates_then_high_failures_then_aesthetic_strict_improvement",
            "best_candidate_id": self.best["candidate_id"],
            "best_rank": self.best["rank"],
            "attempts": self.attempts,
            "stopped_on_no_improvement": bool(self.attempts and not self.attempts[-1]["accepted"]),
        }
