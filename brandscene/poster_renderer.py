"""Deterministic poster text rendering inspired by PosterMaker layouts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageStat

from .schemas import PosterText, SceneLayout


ROLE_COLORS = {
    "headline": (28, 31, 36),
    "selling_point": (36, 39, 44),
    "call_to_action": (255, 255, 255),
    "body": (45, 48, 54),
}

UNDERLAY_STYLES = {"poster", "panel", "minimal", "none"}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _linear_channel(value: int) -> float:
    normalized = value / 255.0
    if normalized <= 0.04045:
        return normalized / 12.92
    return ((normalized + 0.055) / 1.055) ** 2.4


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    red, green, blue = [_linear_channel(int(channel)) for channel in rgb]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast_ratio(foreground: tuple[int, int, int], background: tuple[int, int, int]) -> float:
    fg_luma = _relative_luminance(foreground)
    bg_luma = _relative_luminance(background)
    lighter = max(fg_luma, bg_luma)
    darker = min(fg_luma, bg_luma)
    return (lighter + 0.05) / (darker + 0.05)


def _crop_mean_rgb(image: Image.Image, bbox: list[int]) -> tuple[int, int, int]:
    x, y, w, h = [int(value) for value in bbox]
    left = max(0, min(image.width, x))
    top = max(0, min(image.height, y))
    right = max(0, min(image.width, x + w))
    bottom = max(0, min(image.height, y + h))
    if right <= left or bottom <= top:
        return (232, 232, 228)
    crop = image.crop((left, top, right, bottom)).convert("RGB")
    mean = ImageStat.Stat(crop).mean[:3]
    return tuple(int(_clamp(channel, 0, 255)) for channel in mean)


def _blend_rgb(foreground: tuple[int, int, int], alpha: int, background: tuple[int, int, int]) -> tuple[int, int, int]:
    ratio = _clamp(alpha / 255.0, 0.0, 1.0)
    return tuple(int(foreground[index] * ratio + background[index] * (1.0 - ratio)) for index in range(3))


def _adaptive_palette(image: Image.Image, layout: SceneLayout, style: str) -> dict[str, object]:
    safe_rgb = _crop_mean_rgb(image, layout.text_safe_area)
    dark_text = (28, 31, 36)
    light_text = (248, 247, 240)
    dark_contrast = _contrast_ratio(dark_text, safe_rgb)
    light_contrast = _contrast_ratio(light_text, safe_rgb)
    use_light_text = light_contrast > dark_contrast
    text_rgb = light_text if use_light_text else dark_text
    muted_rgb = (226, 226, 216) if use_light_text else (48, 51, 58)
    panel_base = (0, 0, 0) if use_light_text else (255, 255, 255)
    panel_alpha = 132 if style in {"poster", "panel"} else 96
    if min(dark_contrast, light_contrast) >= 4.5 and max(dark_contrast, light_contrast) >= 7.0:
        panel_alpha = 84
    panel_rgb = _blend_rgb(panel_base, panel_alpha, safe_rgb)
    cta_fill = (248, 247, 240) if use_light_text else (31, 34, 38)
    cta_text = (26, 28, 32) if use_light_text else (255, 255, 255)
    return {
        "safe_background_rgb": safe_rgb,
        "text_rgb": text_rgb,
        "headline_rgb": text_rgb,
        "selling_point_rgb": muted_rgb,
        "body_rgb": muted_rgb,
        "cta_fill_rgb": cta_fill,
        "cta_text_rgb": cta_text,
        "panel_fill_rgba": (*panel_base, panel_alpha),
        "panel_rgb": panel_rgb,
        "accent_rgba": (*text_rgb, 178),
        "rule_rgba": (*text_rgb, 92),
        "panel_active": style != "none",
        "light_text": use_light_text,
        "dark_contrast": round(dark_contrast, 2),
        "light_contrast": round(light_contrast, 2),
    }


def _load_font(font_path: Path, size: int) -> ImageFont.ImageFont:
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _wrap_text_by_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
) -> list[str]:
    if draw.textlength(text, font=font) <= max_width:
        return [text]

    if " " in text:
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = word if not current else f"{current} {word}"
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                if draw.textlength(word, font=font) <= max_width:
                    current = word
                else:
                    lines.extend(_wrap_text_by_width(draw, word, font, max_width))
                    current = ""
        if current:
            lines.append(current)
        return lines or [text]

    lines = []
    current = ""
    for char in text:
        candidate = current + char
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines or [text]


def _fit_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path: Path,
    *,
    margin: float = 0.88,
) -> tuple[ImageFont.ImageFont, list[str], int, dict[str, object]]:
    text = text.strip()
    if not text:
        text = " "
    max_size = max(8, int(box_h * 0.72))
    min_size = 8
    for size in range(max_size, min_size - 1, -1):
        font = _load_font(font_path, size)
        lines = _wrap_text_by_width(draw, text, font, box_w * margin)
        line_gap = max(2, int(size * 0.18))
        line_h = max(_text_size(draw, line, font)[1] for line in lines) + line_gap
        total_h = line_h * len(lines) - line_gap
        widest = max(draw.textlength(line, font=font) for line in lines)
        if widest <= box_w * margin and total_h <= box_h * margin:
            return font, lines, line_h, {
                "fits": True,
                "text_width": int(widest),
                "text_height": int(total_h),
                "box_width": int(box_w),
                "box_height": int(box_h),
                "margin": margin,
            }
    font = _load_font(font_path, min_size)
    lines = _wrap_text_by_width(draw, text, font, box_w * margin)
    line_h = min_size + 2
    widest = max(draw.textlength(line, font=font) for line in lines)
    total_h = line_h * len(lines)
    return font, lines, line_h, {
        "fits": widest <= box_w * margin and total_h <= box_h * margin,
        "text_width": int(widest),
        "text_height": int(total_h),
        "box_width": int(box_w),
        "box_height": int(box_h),
        "margin": margin,
    }


def _draw_text_box(
    draw: ImageDraw.ImageDraw,
    item: PosterText,
    font_path: Path,
    *,
    draw_boxes: bool,
    underlay: bool,
    source_image: Image.Image,
    palette: dict[str, object],
) -> dict[str, object]:
    x, y, w, h = [int(value) for value in item.bbox]
    box = (x, y, x + w, y + h)
    role = item.role or "body"
    if underlay and role == "call_to_action":
        draw.rounded_rectangle(
            box,
            radius=max(4, h // 8),
            fill=(*palette["cta_fill_rgb"], 238),
        )
    if draw_boxes:
        draw.rectangle(box, outline=(40, 110, 230), width=3)
    font, lines, line_h, fit_report = _fit_lines(draw, item.content, w, h, font_path)
    total_h = line_h * len(lines)
    start_y = y + max(0, (h - total_h) // 2)
    fill = ROLE_COLORS.get(role, ROLE_COLORS["body"])
    if role == "call_to_action":
        fill = palette["cta_text_rgb"]
    elif role == "headline":
        fill = palette["headline_rgb"]
    elif role == "selling_point":
        fill = palette["selling_point_rgb"]
    elif role == "body":
        fill = palette["body_rgb"]
    for line_index, line in enumerate(lines):
        line_w = draw.textlength(line, font=font)
        start_x = x + max(0, int((w - line_w) // 2))
        draw.text((start_x, start_y + line_index * line_h), line, fill=fill, font=font)
    background_rgb = _crop_mean_rgb(source_image, [x, y, w, h])
    contrast = _contrast_ratio(fill, background_rgb)
    if underlay and role == "call_to_action":
        effective_panel_rgb = palette["cta_fill_rgb"]
    else:
        effective_panel_rgb = palette["panel_rgb"] if underlay else background_rgb
    effective_contrast = _contrast_ratio(fill, effective_panel_rgb)
    threshold = 3.0 if role in {"headline", "call_to_action"} else 4.5
    return {
        "content": item.content,
        "role": role,
        "bbox": item.bbox,
        "lines": lines,
        "font_size": getattr(font, "size", None),
        "text_rgb": list(fill),
        "background_rgb": list(background_rgb),
        "raw_contrast_ratio": round(contrast, 2),
        "effective_contrast_ratio": round(effective_contrast, 2),
        "contrast_threshold": threshold,
        "contrast_pass": effective_contrast >= threshold,
        "adaptive_light_text": bool(palette["light_text"]),
        **fit_report,
    }


def _draw_copy_underlay(
    draw: ImageDraw.ImageDraw,
    layout: SceneLayout,
    style: str,
    palette: dict[str, object],
) -> None:
    if style == "none":
        return
    x, y, w, h = [int(value) for value in layout.text_safe_area]
    pad_x = max(14, int(w * 0.04))
    pad_y = max(12, int(h * 0.07))
    panel_box = (x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y)
    if style == "panel":
        draw.rounded_rectangle(panel_box, radius=6, fill=palette["panel_fill_rgba"])
        draw.line(
            (x, y + h + max(8, pad_y // 2), x + min(w, 180), y + h + max(8, pad_y // 2)),
            fill=palette["rule_rgba"],
            width=2,
        )
        return

    if style == "minimal":
        draw.rounded_rectangle(panel_box, radius=6, fill=palette["panel_fill_rgba"])
        draw.rectangle((x, y + h + 4, x + min(w, 132), y + h + 8), fill=palette["rule_rgba"])
        return

    accent_w = max(5, int(w * 0.014))
    draw.rounded_rectangle(panel_box, radius=6, fill=palette["panel_fill_rgba"])
    draw.rectangle((x - 18, y + 6, x - 18 + accent_w, y + max(80, int(h * 0.62))), fill=palette["accent_rgba"])
    draw.rectangle((x - 4, y - 8, x + min(w, 282), y - 4), fill=palette["rule_rgba"])
    draw.rectangle((x - 4, y + h + 7, x + min(w, 172), y + h + 10), fill=palette["rule_rgba"])


def render_poster_text(
    image: Image.Image,
    layout: SceneLayout,
    font_path: Path,
    *,
    draw_boxes: bool = False,
    underlay: bool = True,
    underlay_style: str = "poster",
) -> tuple[Image.Image, list[dict[str, object]]]:
    canvas = image.convert("RGBA")
    text_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer, "RGBA")
    report = []
    style = underlay_style if underlay_style in UNDERLAY_STYLES else "poster"
    palette = _adaptive_palette(image, layout, style)
    if underlay and layout.texts:
        _draw_copy_underlay(draw, layout, style, palette)
    for item in layout.texts:
        report.append(
            _draw_text_box(
                draw,
                item,
                font_path,
                draw_boxes=draw_boxes,
                underlay=underlay,
                source_image=image,
                palette=palette,
            )
        )
    canvas.alpha_composite(text_layer)
    return canvas.convert("RGB"), report


def text_items_to_postermaker(layout: SceneLayout) -> list[dict[str, object]]:
    """Return PosterMaker-compatible text payload: content plus x1/y1/x2/y2."""

    payload = []
    for item in layout.texts:
        x, y, w, h = [int(value) for value in item.bbox]
        payload.append({"content": item.content, "pos": [x, y, x + w, y + h]})
    return payload
