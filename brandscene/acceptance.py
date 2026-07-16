"""Evidence-based acceptance gates for Fusion v2 rollout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def evaluate_fusion_acceptance(eval_root: str | Path) -> dict[str, Any]:
    root = Path(eval_root)
    oof = _load(root / "evaluation_oof_metrics.json")
    automated = _load(root / "evaluation_automated_metrics.json")
    labels = _load(root / "human_labels.json")
    summary = _load(root / "summary.json")
    rows = labels.get("labels", [])
    case_count = int(summary.get("case_count", len(summary.get("cases", []))) or 0)
    completed = sum(row.get("preference") in {"v1", "v2", "tie"} for row in rows)
    human = oof.get("human_evaluation", {}) or {}
    preference = human.get("preference", {}) or {}
    activated = oof.get("activated_metrics", {}) or {}
    ocr = automated.get("ocr", {}) or {}
    v1_ocr = ocr.get("v1", {}) or {}
    v2_ocr = ocr.get("v2", {}) or {}

    checks = {
        "fifty_cases_frozen": {"value": case_count, "required": 50, "pass": case_count == 50},
        "human_review_complete": {"value": completed, "required": case_count, "pass": case_count > 0 and completed == case_count},
        "v2_win_rate_non_ties": {
            "value": preference.get("v2_win_rate_non_ties"),
            "required_min": 0.70,
            "pass": float(preference.get("v2_win_rate_non_ties", 0.0) or 0.0) >= 0.70,
        },
        "tie_adjusted_v2_score": {
            "value": preference.get("tie_adjusted_v2_score"),
            "required_min": 0.60,
            "pass": float(preference.get("tie_adjusted_v2_score", 0.0) or 0.0) >= 0.60,
        },
        "human_identity_preservation": {
            "value": human.get("identity_preservation_rate"),
            "required": 1.0,
            "pass": float(human.get("identity_preservation_rate", 0.0) or 0.0) >= 1.0,
        },
        "identity_hard_invariants": {
            "value": automated.get("identity_hard_pass_count"),
            "required": case_count,
            "pass": case_count > 0 and automated.get("identity_hard_pass_count") == case_count,
        },
        "ocr_non_regression_cases": {
            "v1": v1_ocr.get("all_text_pass_case_count"),
            "v2": v2_ocr.get("all_text_pass_case_count"),
            "pass": (
                v1_ocr.get("all_text_pass_case_count") is not None
                and v2_ocr.get("all_text_pass_case_count") is not None
                and int(v2_ocr["all_text_pass_case_count"]) >= int(v1_ocr["all_text_pass_case_count"])
            ),
        },
        "diagnostic_proxy_oof": {
            "activated_count": len(activated),
            "required_min": 1,
            "pass": bool(activated),
        },
        "deterministic_p95_seconds": {
            "value": (automated.get("deterministic_seconds", {}) or {}).get("p95"),
            "required_max": 1.0,
            "pass": float((automated.get("deterministic_seconds", {}) or {}).get("p95", 999.0) or 999.0) <= 1.0,
        },
    }
    failures = [name for name, check in checks.items() if not check["pass"]]
    return {
        "schema_version": 1,
        "eval_root": str(root.resolve()),
        "status": "pass" if not failures else "blocked",
        "checks": checks,
        "failures": failures,
        "next_stage": "powerpaint_on_fail" if not failures else "finish_or_fix_acceptance_evidence",
    }
