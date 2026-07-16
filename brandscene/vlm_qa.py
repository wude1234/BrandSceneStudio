"""Optional VLM-style QA interface.

The default implementation is a local heuristic stub that emits the same JSON
shape expected from a future VLM backend. This keeps the pipeline offline and
config-gated while making the agent workflow interview-ready.
"""

from __future__ import annotations

from typing import Any

from .schemas import PipelineInput, SceneLayout


def build_vlm_qa_report(
    *,
    request: PipelineInput,
    layout: SceneLayout,
    quality_report: dict[str, Any],
    visual_qa_report: dict[str, Any],
    aesthetic_report: dict[str, Any],
    model_or_api: str,
) -> dict[str, Any]:
    visual_checks = visual_qa_report.get("checks", {}) if visual_qa_report else {}
    ocr_items = (((quality_report.get("checks", {}) or {}).get("ocr", {}) or {}).get("items", []) or [])
    ocr_ok = all(bool(item.get("pass")) for item in ocr_items) if ocr_items else True
    text_contrast = visual_checks.get("text_contrast", {})
    text_contrast_ok = text_contrast.get("pass", True) if isinstance(text_contrast, dict) else True
    reserved_ok = visual_checks.get("background_reserved_area", {}).get("pass", True)
    surrounding_ok = visual_checks.get("background_product_surrounding", {}).get("pass", True)
    background_ok = visual_checks.get("background_busyness", {}).get("pass", True)
    product_ok = visual_checks.get("product_grounding", {}).get("pass", True)
    aesthetic_score = float(aesthetic_report.get("score", 0.0) or 0.0)

    fusion_issue = "none"
    if not product_ok:
        fusion_issue = "grounding_or_scale_issue"
    elif aesthetic_score < 0.64:
        fusion_issue = "possible_pasted_or_weak_composition"

    background_issue = "none"
    if not reserved_ok:
        background_issue = "reserved_product_area_busy"
    elif not surrounding_ok:
        background_issue = "product_surrounding_busy"
    elif not background_ok:
        background_issue = "background_too_busy"

    layout_issue = "none"
    if visual_checks.get("text_overlap", {}).get("pass") is False:
        layout_issue = "text_product_overlap"

    retry_target = "none"
    reason = "heuristic_vlm_stub_pass"
    if not ocr_ok or not text_contrast_ok:
        retry_target = "text"
        reason = "copy_is_not_reliably_readable"
    elif layout_issue != "none":
        retry_target = "layout"
        reason = layout_issue
    elif background_issue != "none":
        retry_target = "background"
        reason = background_issue
    elif fusion_issue != "none":
        retry_target = "fusion"
        reason = fusion_issue

    commitment_answers = [
        {
            "commitment_id": "entity.product_present",
            "question": f"Is exactly one clear {request.product_name} visibly present?",
            "answer": "yes" if product_ok else "no",
            "retry_target": "fusion",
        },
        {
            "commitment_id": "relation.product_grounded",
            "question": "Does the product make physically plausible contact with its support surface?",
            "answer": "yes" if product_ok else "uncertain",
            "retry_target": "fusion",
        },
        {
            "commitment_id": "text.copy_exact",
            "question": "Is the requested advertising copy readable and exact?",
            "answer": "yes" if ocr_ok and text_contrast_ok else "no",
            "retry_target": "text",
        },
        {
            "commitment_id": "background.reserved_area_clean",
            "question": "Is the area around the product and copy free of distracting objects?",
            "answer": "yes" if background_issue == "none" else "no",
            "retry_target": "background",
        },
        {
            "commitment_id": "ad_quality.poster_like",
            "question": "Does the result look like a coherent commercial product advertisement?",
            "answer": "yes" if aesthetic_score >= 0.64 and background_issue == "none" else "uncertain",
            "retry_target": "review",
        },
    ]

    return {
        "available": model_or_api not in {"", "none", "disabled"},
        "backend": "heuristic_vlm_stub",
        "model_or_api": model_or_api,
        "is_product_clear": bool(product_ok),
        "is_text_readable": bool(ocr_ok and text_contrast_ok),
        "looks_like_ad": bool(aesthetic_score >= 0.64 and background_issue == "none"),
        "fusion_issue": fusion_issue,
        "background_issue": background_issue,
        "layout_issue": layout_issue,
        "retry_target": retry_target,
        "reason": reason,
        "commitment_answers": commitment_answers,
        "inputs": {
            "product_name": request.product_name,
            "campaign_prompt": request.campaign_prompt,
            "scene_id": layout.scene_id,
            "target_texts": [item.content for item in layout.texts],
            "product_bbox": layout.product.bbox,
            "text_safe_area": layout.text_safe_area,
        },
        "notes": [
            "This offline stub mirrors the future VLM JSON contract.",
            "Use qa_backend=vlm or hybrid to save this report; replace backend later without changing pipeline artifacts.",
        ],
    }
