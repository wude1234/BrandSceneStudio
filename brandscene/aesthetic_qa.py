"""Offline poster scoring hooks with an interface that can later call a VLM judge."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageStat

from .schemas import PipelineInput, SceneLayout


@dataclass
class PosterJudgeResult:
    status: str
    score: float
    dimensions: dict[str, float]
    findings: list[dict[str, object]]
    judge_backend: str = "offline_heuristic"


def _intersection(a: list[int], b: list[int]) -> int:
    ax, ay, aw, ah = [int(value) for value in a]
    bx, by, bw, bh = [int(value) for value in b]
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    return max(0, right - left) * max(0, bottom - top)


def _area(bbox: list[int]) -> int:
    return max(0, int(bbox[2])) * max(0, int(bbox[3]))


def _crop_stats(image: Image.Image, bbox: list[int]) -> tuple[float, float]:
    x, y, w, h = [int(value) for value in bbox]
    crop = image.crop((x, y, x + w, y + h)).convert("L")
    stat = ImageStat.Stat(crop)
    mean = float(stat.mean[0])
    stddev = float(stat.stddev[0])
    return mean, stddev


def _round(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 3)


def build_aesthetic_qa_report(
    *,
    request: PipelineInput,
    layout: SceneLayout,
    final: Image.Image,
    quality_report: dict[str, object],
    visual_qa_report: dict[str, object],
) -> dict[str, object]:
    """Score poster usefulness with cheap local signals.

    The output shape is intentionally similar to what a future VLM judge can emit:
    numeric dimensions, human-readable findings, and an overall pass/warn status.
    """

    width, height = final.size
    product_bbox = layout.product.bbox
    product_area_ratio = _area(product_bbox) / max(1, width * height)
    # Hero products in the current 1024 poster layout occupy about 10-14% of
    # canvas area. Treat that as healthy instead of requiring oversized packshots.
    product_score = _round((product_area_ratio - 0.04) / 0.08)

    product_bottom = (product_bbox[1] + product_bbox[3]) / max(1, height)
    grounding_score = 1.0 - min(abs(product_bottom - 0.76) / 0.24, 1.0)

    text_overlap_penalty = 0.0
    for item in layout.texts:
        text_overlap_penalty = max(
            text_overlap_penalty,
            _intersection(product_bbox, item.bbox) / max(1, _area(item.bbox)),
        )
    text_overlap_score = 1.0 - min(text_overlap_penalty * 8.0, 1.0)

    text_fit_items = quality_report.get("checks", {}).get("text_render", []) if quality_report else []
    text_fit_score = 1.0
    if text_fit_items:
        text_fit_score = sum(1.0 for item in text_fit_items if item.get("fits", False)) / len(text_fit_items)

    ocr_items = quality_report.get("checks", {}).get("ocr", {}).get("items", []) if quality_report else []
    ocr_score = 1.0
    if ocr_items:
        ocr_score = sum(1.0 for item in ocr_items if item.get("pass", False)) / len(ocr_items)

    visual_checks = visual_qa_report.get("checks", {}) if visual_qa_report else {}
    prompt_has_empty_terms = visual_checks.get("background_empty_prompt", {}).get("pass", False)
    reserved_area_clean = visual_checks.get("background_reserved_area", {}).get("pass", True)
    surrounding_area_clean = visual_checks.get("background_product_surrounding", {}).get("pass", True)
    background_calm = visual_checks.get("background_busyness", {}).get("pass", True)
    background_clean_score = 1.0
    if not prompt_has_empty_terms:
        background_clean_score = min(background_clean_score, 0.55)
    if not reserved_area_clean:
        background_clean_score = min(background_clean_score, 0.62)
    if not surrounding_area_clean:
        background_clean_score = min(background_clean_score, 0.68)
    if not background_calm:
        background_clean_score = min(background_clean_score, 0.66)

    safe_area_mean, safe_area_stddev = _crop_stats(final, layout.text_safe_area)
    readability_score = _round(0.45 + min(safe_area_stddev / 75.0, 0.35) + (0.2 if 45 < safe_area_mean < 245 else 0.0))
    text_contrast_check = visual_checks.get("text_contrast", {})
    if text_contrast_check and not text_contrast_check.get("pass", True):
        readability_score = min(readability_score, 0.58)
    contrast_items = text_contrast_check.get("items", []) if isinstance(text_contrast_check, dict) else []
    if contrast_items:
        avg_span = sum(float(item.get("contrast_span", 0.0)) for item in contrast_items) / len(contrast_items)
        readability_score = _round(min(readability_score, 0.42 + avg_span * 1.7))

    dimensions = {
        "product_presence": product_score,
        "product_grounding": _round(grounding_score),
        "text_overlap": _round(text_overlap_score),
        "text_fit": _round(text_fit_score),
        "ocr_accuracy": _round(ocr_score),
        "background_cleanliness": _round(background_clean_score),
        "copy_readability": readability_score,
    }
    weights = {
        "product_presence": 0.16,
        "product_grounding": 0.17,
        "text_overlap": 0.14,
        "text_fit": 0.13,
        "ocr_accuracy": 0.18,
        "background_cleanliness": 0.12,
        "copy_readability": 0.10,
    }
    score = round(sum(dimensions[key] * weight for key, weight in weights.items()), 3)

    findings: list[dict[str, object]] = []
    if dimensions["product_presence"] < 0.55:
        findings.append({"type": "product_too_small", "score": dimensions["product_presence"]})
    if dimensions["product_grounding"] < 0.58:
        findings.append({"type": "product_grounding_weak", "score": dimensions["product_grounding"]})
    if dimensions["text_overlap"] < 0.8:
        findings.append({"type": "text_product_overlap", "score": dimensions["text_overlap"]})
    if dimensions["ocr_accuracy"] < 1.0:
        findings.append({"type": "ocr_mismatch", "score": dimensions["ocr_accuracy"]})
    if dimensions["background_cleanliness"] < 0.7:
        finding_type = "background_reserved_area_busy"
        if not surrounding_area_clean:
            finding_type = "background_product_surrounding_busy"
        elif not background_calm:
            finding_type = "background_visually_busy"
        findings.append({"type": finding_type, "score": dimensions["background_cleanliness"]})
    if dimensions["copy_readability"] < 0.55:
        findings.append({"type": "copy_readability_weak", "score": dimensions["copy_readability"]})
    elif text_contrast_check and not text_contrast_check.get("pass", True):
        findings.append({"type": "text_contrast_weak", "score": dimensions["copy_readability"]})

    if score >= 0.78 and not findings:
        status = "pass"
    elif score >= 0.64:
        status = "warn"
    else:
        status = "fail"

    return {
        "status": status,
        "score": score,
        "dimensions": dimensions,
        "findings": findings,
        "judge_backend": "offline_heuristic",
        "notes": [
            "This is a lightweight local judge, not a substitute for human or VLM preference evaluation.",
            f"Product: {request.product_name}",
        ],
    }
