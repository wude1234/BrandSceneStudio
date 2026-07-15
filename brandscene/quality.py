"""Scene quality reporting for BrandScene Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .schemas import PipelineInput, SceneLayout


FORBIDDEN_BACKGROUND_TERMS = [
    "readable text",
    "letters",
    "typography",
    "logo",
    "watermark",
]


def _bbox_area(bbox: list[int]) -> int:
    return max(0, int(bbox[2])) * max(0, int(bbox[3]))


def _mask_stats(mask: Image.Image) -> dict[str, object]:
    gray = mask.convert("L")
    hist = gray.histogram()
    white = sum(hist[128:])
    total = gray.width * gray.height
    return {
        "white_pixels": white,
        "total_pixels": total,
        "white_ratio": round(white / max(1, total), 4),
    }


def _product_alpha_stats(product_image: str | None) -> dict[str, object]:
    if not product_image:
        return {"available": False, "reason": "no_product_image"}
    path = Path(product_image)
    if not path.exists():
        return {"available": False, "reason": "missing_product_image", "path": str(path)}
    image = Image.open(path).convert("RGBA")
    bbox = image.getchannel("A").getbbox()
    if bbox is None:
        return {"available": False, "reason": "empty_alpha", "path": str(path), "size": image.size}
    x1, y1, x2, y2 = bbox
    area = (x2 - x1) * (y2 - y1)
    total = image.width * image.height
    return {
        "available": True,
        "path": str(path),
        "size": image.size,
        "alpha_bbox": [x1, y1, x2, y2],
        "alpha_bbox_ratio": round(area / max(1, total), 4),
    }


def _background_prompt_checks(layout: SceneLayout, request: PipelineInput) -> list[dict[str, object]]:
    warnings = []
    prompt = layout.background_prompt.lower()
    product_name = request.product_name.strip().lower()
    if product_name and product_name in prompt:
        warnings.append({"type": "background_mentions_product", "term": request.product_name})
    for text in layout.texts:
        content = text.content.strip().lower()
        if content and content in prompt:
            warnings.append({"type": "background_mentions_poster_text", "term": text.content})
    return warnings


def _text_render_checks(text_report: list[dict[str, object]]) -> list[dict[str, object]]:
    warnings = []
    for item in text_report:
        if not item.get("fits", True):
            warnings.append({"type": "text_does_not_fit", "content": item.get("content")})
        if not item.get("contrast_pass", True):
            warnings.append(
                {
                    "type": "text_low_contrast",
                    "content": item.get("content"),
                    "role": item.get("role"),
                    "effective_contrast_ratio": item.get("effective_contrast_ratio"),
                    "contrast_threshold": item.get("contrast_threshold"),
                }
            )
        font_size = item.get("font_size")
        if isinstance(font_size, int) and font_size <= 10:
            warnings.append(
                {
                    "type": "text_font_too_small",
                    "content": item.get("content"),
                    "font_size": font_size,
                }
            )
        if len(item.get("lines", [])) > 2:
            warnings.append(
                {
                    "type": "text_wrapped_many_lines",
                    "content": item.get("content"),
                    "lines": item.get("lines"),
                }
            )
    return warnings


def build_scene_quality_report(
    *,
    request: PipelineInput,
    layout: SceneLayout,
    layout_quality: dict[str, Any],
    mask: Image.Image,
    text_report: list[dict[str, object]],
    ocr_report: dict[str, object] | None = None,
) -> dict[str, object]:
    warnings: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for warning in layout_quality.get("warnings", []):
        warnings.append({"type": "layout_warning", "detail": warning})
    warnings.extend(_background_prompt_checks(layout, request))
    warnings.extend(_text_render_checks(text_report))
    if ocr_report is not None:
        if not ocr_report.get("available", False):
            warnings.append({"type": "ocr_unavailable", "detail": ocr_report.get("error")})
        for item in ocr_report.get("items", []):
            if not item.get("pass", False):
                warnings.append(
                    {
                        "type": "ocr_text_mismatch",
                        "content": item.get("content"),
                        "recognized": item.get("recognized"),
                        "similarity": item.get("similarity"),
                    }
                )

    mask_report = _mask_stats(mask)
    if mask_report["white_ratio"] < 0.04:
        warnings.append({"type": "product_mask_small", "white_ratio": mask_report["white_ratio"]})
    if mask_report["white_ratio"] > 0.35:
        warnings.append({"type": "product_mask_large", "white_ratio": mask_report["white_ratio"]})

    canvas_area = mask.width * mask.height
    product_alpha = _product_alpha_stats(request.product_image)
    if product_alpha.get("available") is False and request.product_image:
        errors.append({"type": "product_image_unusable", "detail": product_alpha})

    status = "pass" if not errors and not warnings else ("error" if errors else "warn")
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "layout_repairs": layout_quality.get("repairs", []),
        "checks": {
            "background_prompt": {
                "mentions_product_or_text": any(
                    item["type"].startswith("background_mentions") for item in warnings
                ),
            },
            "product_bbox": {
                "bbox": layout.product.bbox,
                "area": _bbox_area(layout.product.bbox),
                "canvas_area_ratio": round(_bbox_area(layout.product.bbox) / max(1, canvas_area), 4),
            },
            "mask": mask_report,
            "product_image": product_alpha,
            "text_render": text_report,
            "ocr": ocr_report,
        },
    }
