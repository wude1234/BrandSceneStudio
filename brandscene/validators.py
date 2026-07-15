"""Lightweight layout validation and repair helpers."""

from __future__ import annotations

from dataclasses import replace

from .schemas import PosterText, SceneLayout, ensure_bbox_inside


def _area(bbox: list[int]) -> int:
    return max(0, int(bbox[2])) * max(0, int(bbox[3]))


def _intersection(a: list[int], b: list[int]) -> int:
    ax, ay, aw, ah = [int(value) for value in a]
    bx, by, bw, bh = [int(value) for value in b]
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    return max(0, right - left) * max(0, bottom - top)


def validate_and_repair_layout(layout: SceneLayout, canvas_size: tuple[int, int]) -> tuple[SceneLayout, dict[str, object]]:
    canvas_w, canvas_h = canvas_size
    report: dict[str, object] = {"repairs": [], "warnings": []}
    product_bbox = ensure_bbox_inside(layout.product.bbox, canvas_size)
    min_product_area = int(canvas_w * canvas_h * 0.08)
    if _area(product_bbox) < min_product_area:
        size = int((min_product_area) ** 0.5)
        product_bbox = ensure_bbox_inside([product_bbox[0], product_bbox[1], size, size], canvas_size)
        report["repairs"].append("expanded_product_bbox")

    margin = int(min(canvas_w, canvas_h) * 0.06)
    x, y, w, h = product_bbox
    if x < margin or y < margin or x + w > canvas_w - margin or y + h > canvas_h - margin:
        x = min(max(x, margin), max(margin, canvas_w - w - margin))
        y = min(max(y, margin), max(margin, canvas_h - h - margin))
        product_bbox = ensure_bbox_inside([x, y, w, h], canvas_size)
        report["repairs"].append("nudged_product_bbox_from_edges")

    repaired_texts: list[PosterText] = []
    for text in layout.texts:
        text_bbox = ensure_bbox_inside(text.bbox, canvas_size)
        overlap = _intersection(product_bbox, text_bbox)
        if overlap and overlap / max(1, _area(text_bbox)) > 0.12:
            report["warnings"].append(
                {
                    "type": "text_product_overlap",
                    "text": text.content,
                    "overlap_ratio": round(overlap / max(1, _area(text_bbox)), 3),
                }
            )
        repaired_texts.append(replace(text, bbox=text_bbox))

    layout.product.bbox = product_bbox
    layout.text_safe_area = ensure_bbox_inside(layout.text_safe_area, canvas_size)
    layout.texts = repaired_texts
    return layout, report
