"""Layout generation backends."""

from __future__ import annotations

import json
import os
from dataclasses import asdict

from .background_variants import select_background_variant
from .schemas import PipelineInput, PosterText, ProductPlacement, SceneLayout, ensure_bbox_inside


SCENE_TEMPLATES = {
    "premium": [
        ("quiet matte studio", "empty premium matte studio with seamless soft gradient backdrop and one plain surface"),
        ("soft shadow studio", "empty premium studio set with plain wall, soft controlled shadow, and no decorative objects"),
        ("neutral paper set", "empty neutral paper backdrop with simple floor curve, clean product zone, and restrained light"),
        ("gallery set", "empty minimal gallery product set with plain architectural lighting and one simple flat surface"),
    ],
    "lifestyle": [
        (
            "coffee desk",
            "cozy wooden desk near a window with morning light, lifestyle props, and a clear front tabletop surface",
        ),
        ("home kitchen", "bright modern kitchen counter with natural details and inviting atmosphere"),
        ("reading nook", "warm reading nook with books, fabric textures, and soft depth of field"),
        ("gift table", "festive gift table with clean composition and room for campaign copy"),
    ],
    "minimal": [
        ("white studio", "clean white studio background with subtle shadow and generous whitespace"),
        ("neutral tabletop", "neutral matte tabletop with simple geometric composition"),
        ("soft gray set", "soft gray product set with controlled studio lighting"),
        ("paper backdrop", "curved paper backdrop with minimal props and crisp product focus"),
    ],
    "outdoor": [
        ("camping table", "outdoor camping table at golden hour with natural greenery"),
        ("urban street", "stylish city street scene with shallow depth of field"),
        ("mountain trail", "sunlit mountain trail rest area with scenic background"),
        ("garden brunch", "garden brunch table with plants, linen, and relaxed sunlight"),
    ],
}


def _clip_text(value: str, limit: int = 16) -> str:
    normalized = " ".join(str(value).strip().split())
    return normalized[:limit] if normalized else "Brand Story"


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def _headline_for(request: PipelineInput, index: int) -> str:
    if _contains_cjk(request.product_name):
        return _clip_text(request.product_name, 16)
    headlines = {
        "premium": ["臻选好物", "高级质感", "光感之选", "焕新礼遇"],
        "lifestyle": ["温暖日常", "生活灵感", "清晨好物", "自在时刻"],
        "minimal": ["少即是美", "简净之选", "纯粹质感", "留白美学"],
        "outdoor": ["自在出发", "户外灵感", "轻装上路", "自然相伴"],
    }
    return headlines.get(request.style, headlines["lifestyle"])[index % 4]


def _selling_point_for(request: PipelineInput, index: int) -> str:
    campaign = _clip_text(request.campaign_prompt, 16)
    if campaign and campaign.lower() != request.product_name.lower():
        return campaign
    selling_points = {
        "premium": ["细节闪耀", "精致呈现", "质感升级", "礼赠优选"],
        "lifestyle": ["每日灵感", "自然质感", "轻松出彩", "温柔陪伴"],
        "minimal": ["干净构图", "克制表达", "清爽视觉", "专注本真"],
        "outdoor": ["自然光影", "轻盈可靠", "随行好物", "舒展体验"],
    }
    return selling_points.get(request.style, selling_points["lifestyle"])[index % 4]


def _poster_texts(
    request: PipelineInput,
    safe_area: list[int],
    canvas_size: tuple[int, int],
    index: int,
) -> list[PosterText]:
    x, y, w, h = safe_area
    gap = max(10, int(h * 0.06))
    headline_h = max(48, int(h * 0.38))
    subline_h = max(34, int(h * 0.25))
    cta_h = max(30, h - headline_h - subline_h - gap * 2)
    ctas = [
        "立即探索",
        "限时上新",
        "为你精选",
        "开启美好",
    ]
    return [
        PosterText(
            content=_headline_for(request, index),
            bbox=ensure_bbox_inside([x, y, w, headline_h], canvas_size),
            role="headline",
        ),
        PosterText(
            content=_selling_point_for(request, index),
            bbox=ensure_bbox_inside([x, y + headline_h + gap, w, subline_h], canvas_size),
            role="selling_point",
        ),
        PosterText(
            content=ctas[index % len(ctas)],
            bbox=ensure_bbox_inside([x, y + headline_h + subline_h + gap * 2, w, cta_h], canvas_size),
            role="call_to_action",
        ),
    ]


def _background_prompt(scene_description: str, bbox: list[int], *, variant_id: str = "") -> str:
    variant_note = f"Background variant id: {variant_id}. " if variant_id else ""
    return (
        f"{variant_note}{scene_description}. Empty advertising set with clear open foreground space "
        f"around pixel area {bbox} and clean negative space for copy. Use a restrained color palette, "
        "low texture density, soft low-contrast shadows, plain wall, and one unpatterned surface. "
        "No marble, no stone veins, no wood grain, no plants, no flowers, no leaves, no vase, no cup, "
        "no mug, no plate, no saucer, no tray, no bowl, no box, no wrapper, no ornament, no candle, "
        "no bottle, no product-like object, no package, no logo, no readable text, no letters, "
        "no poster typography."
    )


def _scene_description_with_hint(scene_description: str, request: PipelineInput) -> str:
    hint = (request.scene_hint or "").strip()
    if not hint:
        return scene_description
    return f"{scene_description}, {hint}"


def heuristic_layout(request: PipelineInput, canvas_size: tuple[int, int]) -> list[SceneLayout]:
    templates = SCENE_TEMPLATES.get(request.style, SCENE_TEMPLATES["lifestyle"])
    layouts: list[SceneLayout] = []
    canvas_w, canvas_h = canvas_size
    base_w = int(canvas_w * 0.42)
    base_h = int(canvas_h * 0.42)
    positions = [
        [int(canvas_w * 0.48), int(canvas_h * 0.39), base_w, base_h],
        [int(canvas_w * 0.18), int(canvas_h * 0.44), base_w, base_h],
        [int(canvas_w * 0.48), int(canvas_h * 0.30), base_w, base_h],
        [int(canvas_w * 0.31), int(canvas_h * 0.44), base_w, base_h],
    ]
    safe_areas = [
        [64, 80, 360, 180],
        [canvas_w - 430, 80, 360, 180],
        [64, canvas_h - 260, 380, 180],
        [canvas_w - 460, canvas_h - 280, 390, 190],
    ]

    for index in range(max(1, request.num_scenes)):
        label, fallback_scene = templates[index % len(templates)]
        category, variant, variant_index = select_background_variant(request, index)
        scene_description = (
            f"{variant.description}, palette: {variant.palette}, lighting: {variant.lighting}, "
            f"surface: {variant.surface}"
        )
        scene_description = _scene_description_with_hint(scene_description, request)
        label = f"{category}:{variant.variant_id}"
        bbox = ensure_bbox_inside(positions[index % len(positions)], canvas_size)
        text_safe_area = ensure_bbox_inside(safe_areas[index % len(safe_areas)], canvas_size)
        scene_id = f"scene_{index + 1:03d}"
        product = ProductPlacement(
            name=request.product_name,
            description=(
                f"{request.product_name}, hero product for an advertising visual, "
                f"matching the campaign: {request.campaign_prompt}"
            ),
            bbox=bbox,
            scale="hero",
            placement_reason=f"Placed as the primary focal object in the {label} composition.",
            lighting_hint="Match the scene key light and preserve product material details.",
            requires_reference=bool(request.product_image),
            placement_mode=request.placement_mode,
        )
        layouts.append(
            SceneLayout(
                scene_id=scene_id,
                background_prompt=_background_prompt(
                    scene_description,
                    bbox,
                    variant_id=f"{category}/{variant.variant_id}/{variant_index}",
                ),
                style=request.style,
                camera_view="three-quarter product advertising view, realistic perspective, 50mm lens feel",
                product=product,
                text_safe_area=text_safe_area,
                texts=_poster_texts(request, text_safe_area, canvas_size, index),
            )
        )
    return layouts


def openai_layout(request: PipelineInput, canvas_size: tuple[int, int], model: str) -> list[SceneLayout]:
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for layout_backend=openai")

    client = OpenAI()
    schema_hint = {
        "scene_id": "scene_001",
        "background_prompt": "...",
        "style": request.style,
        "camera_view": "...",
        "product": {
            "name": request.product_name,
            "description": "...",
            "bbox": [320, 430, 260, 260],
            "scale": "hero",
            "placement_reason": "...",
            "lighting_hint": "...",
            "requires_reference": bool(request.product_image),
        },
        "text_safe_area": [40, 80, 360, 160],
        "texts": [
            {"content": "新品推荐", "bbox": [40, 80, 360, 80], "role": "headline"},
            {"content": "品质生活", "bbox": [40, 180, 320, 60], "role": "selling_point"},
        ],
    }
    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Return strict JSON with key scenes:array. Create product advertising layouts. "
                    "Bboxes are [x,y,width,height] and must fit inside the canvas. "
                    "background_prompt must describe only an empty set: do not include product names, "
                    "brand names, slogans, readable text, letters, packages, or logos. Put poster copy "
                    "only in texts."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "request": asdict(request),
                        "canvas_size": canvas_size,
                        "num_scenes": request.num_scenes,
                        "schema_example": schema_hint,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    )
    data = json.loads(response.choices[0].message.content or "{}")
    scenes = data.get("scenes", [])
    layouts = []
    for index, item in enumerate(scenes[: request.num_scenes], start=1):
        product_payload = item.get("product", {})
        product_payload["bbox"] = ensure_bbox_inside(product_payload.get("bbox", [320, 430, 260, 260]), canvas_size)
        product = ProductPlacement(
            name=str(product_payload.get("name", request.product_name)),
            description=str(product_payload.get("description", request.product_name)),
            bbox=product_payload["bbox"],
            scale=product_payload.get("scale", "hero") if product_payload.get("scale") in {"hero", "medium", "small"} else "hero",
            placement_reason=str(product_payload.get("placement_reason", "")),
            lighting_hint=str(product_payload.get("lighting_hint", "")),
            requires_reference=bool(product_payload.get("requires_reference", bool(request.product_image))),
            placement_mode=(
                product_payload.get("placement_mode", request.placement_mode)
                if product_payload.get("placement_mode", request.placement_mode) in {"supported", "floating"}
                else "supported"
            ),
        )
        raw_texts = item.get("texts") or []
        text_safe_area = ensure_bbox_inside(item.get("text_safe_area", [64, 80, 360, 180]), canvas_size)
        texts = []
        for raw_text in raw_texts[:7]:
            content = _clip_text(str(raw_text.get("content", "")), 16)
            if not content:
                continue
            texts.append(
                PosterText(
                    content=content,
                    bbox=ensure_bbox_inside(raw_text.get("bbox", text_safe_area), canvas_size),
                    role=str(raw_text.get("role", "body")),
                )
            )
        if not texts:
            texts = _poster_texts(request, text_safe_area, canvas_size, index - 1)
        layouts.append(
            SceneLayout(
                scene_id=str(item.get("scene_id", f"scene_{index:03d}")),
                background_prompt=str(item.get("background_prompt", request.campaign_prompt)),
                style=str(item.get("style", request.style)),
                camera_view=str(item.get("camera_view", "product advertising view")),
                product=product,
                text_safe_area=text_safe_area,
                texts=texts,
            )
        )
    return layouts or heuristic_layout(request, canvas_size)
