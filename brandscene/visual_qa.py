"""Lightweight visual QA heuristics for generated poster scenes."""

from __future__ import annotations

from PIL import Image, ImageChops, ImageFilter, ImageStat

from .schemas import PipelineInput, SceneLayout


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


def _safe_crop(image: Image.Image, bbox: list[int]) -> Image.Image | None:
    x, y, w, h = [int(value) for value in bbox]
    left = max(0, min(image.width, x))
    top = max(0, min(image.height, y))
    right = max(0, min(image.width, x + w))
    bottom = max(0, min(image.height, y + h))
    if right <= left or bottom <= top:
        return None
    return image.crop((left, top, right, bottom))


def _expand_bbox(bbox: list[int], size: tuple[int, int], scale: float) -> list[int]:
    x, y, w, h = [int(value) for value in bbox]
    center_x = x + w / 2
    center_y = y + h / 2
    new_w = min(size[0], max(1, int(w * scale)))
    new_h = min(size[1], max(1, int(h * scale)))
    new_x = max(0, min(size[0] - new_w, int(center_x - new_w / 2)))
    new_y = max(0, min(size[1] - new_h, int(center_y - new_h / 2)))
    return [new_x, new_y, new_w, new_h]


def _mask_bbox_area(image: Image.Image, bbox: list[int], fill: int = 0) -> Image.Image:
    mask = Image.new("L", image.size, 255)
    x, y, w, h = [int(value) for value in bbox]
    from PIL import ImageDraw

    draw = ImageDraw.Draw(mask)
    draw.rectangle((x, y, x + w, y + h), fill=fill)
    return mask


def _edge_ratio(image: Image.Image, threshold: int = 42) -> float:
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    hist = edges.histogram()
    strong = sum(hist[threshold:])
    total = max(1, edges.width * edges.height)
    return strong / total


def _masked_edge_ratio(image: Image.Image, mask: Image.Image, threshold: int = 42) -> float:
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    edge_hist = edges.histogram(mask)
    mask_hist = mask.histogram()
    strong = sum(edge_hist[threshold:])
    total = max(1, sum(mask_hist[1:]))
    return strong / total


def _dense_cell_report(image: Image.Image, mask: Image.Image, grid: int = 6, threshold: int = 34) -> dict[str, object]:
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    cell_w = max(1, image.width // grid)
    cell_h = max(1, image.height // grid)
    cells = []
    max_ratio = 0.0
    dense = 0
    for row in range(grid):
        for col in range(grid):
            left = col * cell_w
            top = row * cell_h
            right = image.width if col == grid - 1 else min(image.width, left + cell_w)
            bottom = image.height if row == grid - 1 else min(image.height, top + cell_h)
            edge_crop = edges.crop((left, top, right, bottom))
            mask_crop = mask.crop((left, top, right, bottom))
            hist = edge_crop.histogram(mask_crop)
            mask_hist = mask_crop.histogram()
            total = sum(mask_hist[1:])
            if total <= max(16, (right - left) * (bottom - top) * 0.18):
                continue
            ratio = sum(hist[threshold:]) / max(1, total)
            max_ratio = max(max_ratio, ratio)
            if ratio > 0.13:
                dense += 1
                cells.append({"row": row, "col": col, "edge_ratio": round(ratio, 4)})
    return {
        "grid": grid,
        "dense_cell_count": dense,
        "max_cell_edge_ratio": round(max_ratio, 4),
        "dense_cells": cells[:8],
    }


def _percentile_from_hist(hist: list[int], percentile: float) -> int:
    target = sum(hist) * percentile
    running = 0
    for index, count in enumerate(hist):
        running += count
        if running >= target:
            return index
    return 255


def _luma_contrast_span(image: Image.Image) -> float:
    hist = image.convert("L").histogram()
    low = _percentile_from_hist(hist, 0.08)
    high = _percentile_from_hist(hist, 0.92)
    return (high - low) / 255.0


def _background_busyness_check(background: Image.Image | None) -> dict[str, object]:
    if background is None:
        return {"available": False, "pass": True, "warnings": [], "reason": "background_not_provided"}
    small = background.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    gray = small.convert("L")
    hsv = small.convert("HSV")
    edges = _edge_ratio(small, threshold=34)
    luma_stddev = float(ImageStat.Stat(gray).stddev[0])
    saturation_mean = float(ImageStat.Stat(hsv.getchannel("S")).mean[0]) / 255.0

    blurred = small.filter(ImageFilter.GaussianBlur(radius=10))
    texture = ImageChops.difference(small, blurred).convert("L")
    texture_stddev = float(ImageStat.Stat(texture).stddev[0])

    hue = hsv.getchannel("H")
    sat_mask = hsv.getchannel("S").point(lambda value: 255 if value > 38 else 0)
    hue_hist = hue.histogram(sat_mask)
    active_hue_bins = sum(1 for value in hue_hist if value > 48)

    warnings = []
    if luma_stddev > 44 and edges > 0.012:
        warnings.append("background_has_high_light_shadow_variation")
    if texture_stddev > 12.5 and edges > 0.012:
        warnings.append("background_has_busy_texture_or_surface_pattern")
    if saturation_mean > 0.16 and active_hue_bins > 46:
        warnings.append("background_palette_has_too_many_color_regions")
    return {
        "available": True,
        "edge_ratio": round(edges, 4),
        "luma_stddev": round(luma_stddev, 2),
        "saturation_mean": round(saturation_mean, 3),
        "texture_stddev": round(texture_stddev, 2),
        "active_hue_bins": active_hue_bins,
        "warnings": warnings,
        "pass": not warnings,
    }


def _product_grounding_check(layout: SceneLayout, size: tuple[int, int]) -> dict[str, object]:
    canvas_w, canvas_h = size
    x, y, w, h = [int(value) for value in layout.product.bbox]
    bottom_ratio = round((y + h) / max(1, canvas_h), 3)
    center_x_ratio = round((x + w / 2) / max(1, canvas_w), 3)
    warnings = []
    if bottom_ratio > 0.82:
        warnings.append("product_bbox_bottom_too_low_for_tabletop_composition")
    if bottom_ratio < 0.58:
        warnings.append("product_bbox_may_float_high_in_scene")
    if center_x_ratio < 0.18 or center_x_ratio > 0.86:
        warnings.append("product_center_near_horizontal_edge")
    return {
        "bottom_ratio": bottom_ratio,
        "center_x_ratio": center_x_ratio,
        "warnings": warnings,
        "pass": not warnings,
    }


def _text_overlap_check(layout: SceneLayout) -> dict[str, object]:
    warnings = []
    product_bbox = layout.product.bbox
    for text in layout.texts:
        overlap = _intersection(product_bbox, text.bbox)
        ratio = round(overlap / max(1, _area(text.bbox)), 3)
        if ratio > 0.02:
            warnings.append({"content": text.content, "overlap_ratio": ratio})
    return {"warnings": warnings, "pass": not warnings}


def _background_empty_check(layout: SceneLayout) -> dict[str, object]:
    prompt = layout.background_prompt.lower()
    required_terms = ["no product", "no package", "no logo", "no readable text"]
    missing = [term for term in required_terms if term not in prompt]
    return {"missing_terms": missing, "pass": not missing}


def _reserved_area_cleanliness_check(layout: SceneLayout, background: Image.Image | None) -> dict[str, object]:
    if background is None:
        return {
            "available": False,
            "pass": True,
            "warnings": [],
            "reason": "background_not_provided",
        }
    crop = _safe_crop(background, layout.product.bbox)
    if crop is None:
        return {"available": False, "pass": False, "warnings": ["invalid_product_bbox"]}
    lower = crop.crop((0, int(crop.height * 0.55), crop.width, crop.height))
    middle = crop.crop((0, int(crop.height * 0.18), crop.width, int(crop.height * 0.82)))
    full_edges = round(_edge_ratio(crop), 4)
    lower_edges = round(_edge_ratio(lower), 4)
    middle_edges = round(_edge_ratio(middle), 4)
    luma_stddev = round(float(ImageStat.Stat(crop.convert("L")).stddev[0]), 2)
    warnings = []
    if lower_edges > 0.165 and luma_stddev > 38:
        warnings.append("possible_extra_pedestal_or_foreground_object_in_product_bbox")
    if middle_edges > 0.135 and full_edges > 0.115:
        warnings.append("reserved_product_area_has_busy_structure")
    return {
        "available": True,
        "edge_ratio": full_edges,
        "lower_edge_ratio": lower_edges,
        "middle_edge_ratio": middle_edges,
        "luma_stddev": luma_stddev,
        "warnings": warnings,
        "pass": not warnings,
    }


def _product_surrounding_cleanliness_check(layout: SceneLayout, background: Image.Image | None) -> dict[str, object]:
    if background is None:
        return {
            "available": False,
            "pass": True,
            "warnings": [],
            "reason": "background_not_provided",
        }
    product_bbox = layout.product.bbox
    expanded = _expand_bbox(product_bbox, background.size, 1.62)
    crop = _safe_crop(background, expanded)
    if crop is None:
        return {"available": False, "pass": False, "warnings": ["invalid_surrounding_bbox"]}
    local_product = [
        int(product_bbox[0] - expanded[0]),
        int(product_bbox[1] - expanded[1]),
        int(product_bbox[2]),
        int(product_bbox[3]),
    ]
    mask = _mask_bbox_area(crop, local_product, fill=0)
    full_edges = round(_masked_edge_ratio(crop, mask), 4)
    luma_stddev = round(float(ImageStat.Stat(crop.convert("L"), mask).stddev[0]), 2)
    lower_band = crop.crop((0, int(crop.height * 0.55), crop.width, crop.height))
    lower_mask = mask.crop((0, int(crop.height * 0.55), crop.width, crop.height))
    lower_edges = round(_masked_edge_ratio(lower_band, lower_mask), 4)
    dense_cells = _dense_cell_report(crop, mask)
    warnings = []
    # This is intentionally a warning-tier heuristic: lifestyle scenes may have
    # useful props, while product ads usually need the area around the hero item
    # to remain calmer than a regular tabletop photo.
    if full_edges > 0.085 and luma_stddev > 36:
        warnings.append("product_surrounding_area_has_busy_props_or_objects")
    if lower_edges > 0.115 and luma_stddev > 32:
        warnings.append("possible_tabletop_props_near_product_base")
    if int(dense_cells["dense_cell_count"]) >= 2 and luma_stddev > 38:
        warnings.append("localized_surrounding_objects_near_product")
    if float(dense_cells["max_cell_edge_ratio"]) > 0.22 and luma_stddev > 34:
        warnings.append("strong_local_edge_cluster_near_product")
    return {
        "available": True,
        "expanded_bbox": expanded,
        "masked_product_bbox": local_product,
        "edge_ratio": full_edges,
        "lower_edge_ratio": lower_edges,
        "luma_stddev": luma_stddev,
        "dense_cells": dense_cells,
        "warnings": warnings,
        "pass": not warnings,
    }


def _text_contrast_check(final: Image.Image, layout: SceneLayout) -> dict[str, object]:
    items = []
    warnings = []
    for text in layout.texts:
        crop = _safe_crop(final, text.bbox)
        if crop is None:
            warnings.append({"content": text.content, "reason": "invalid_text_bbox"})
            continue
        mean = float(ImageStat.Stat(crop.convert("L")).mean[0])
        stddev = float(ImageStat.Stat(crop.convert("L")).stddev[0])
        span = _luma_contrast_span(crop)
        threshold = 0.18 if text.role in {"headline", "call_to_action"} else 0.22
        item = {
            "content": text.content,
            "role": text.role,
            "mean_luma": round(mean, 2),
            "stddev_luma": round(stddev, 2),
            "contrast_span": round(span, 3),
            "threshold": threshold,
            "pass": span >= threshold or stddev >= 28.0,
        }
        if not item["pass"]:
            warnings.append(item)
        items.append(item)
    return {
        "items": items,
        "warnings": warnings,
        "pass": not warnings,
    }


def build_visual_qa_report(
    *,
    request: PipelineInput,
    layout: SceneLayout,
    final: Image.Image,
    background: Image.Image | None = None,
) -> dict[str, object]:
    grounding = _product_grounding_check(layout, final.size)
    text_overlap = _text_overlap_check(layout)
    background_empty = _background_empty_check(layout)
    reserved_area = _reserved_area_cleanliness_check(layout, background)
    surrounding_area = _product_surrounding_cleanliness_check(layout, background)
    background_busyness = _background_busyness_check(background)
    text_contrast = _text_contrast_check(final, layout)
    checks = {
        "product_grounding": grounding,
        "text_overlap": text_overlap,
        "background_empty_prompt": background_empty,
        "background_reserved_area": reserved_area,
        "background_product_surrounding": surrounding_area,
        "background_busyness": background_busyness,
        "text_contrast": text_contrast,
        "poster_usefulness": {
            "has_product_reference": bool(request.product_image),
            "has_rendered_copy": bool(layout.texts),
            "pass": bool(request.product_image) and bool(layout.texts),
        },
    }
    warnings = []
    for name, check in checks.items():
        if not check.get("pass", False):
            warnings.append({"type": name, "detail": check})
    return {
        "status": "pass" if not warnings else "warn",
        "warnings": warnings,
        "checks": checks,
    }
