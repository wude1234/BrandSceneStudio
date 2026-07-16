"""Typed data structures for BrandScene Studio."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys
from typing import Any, Literal


StyleName = Literal["premium", "lifestyle", "minimal", "outdoor"]
ScaleName = Literal["hero", "medium", "small"]
PlacementMode = Literal["supported", "floating"]


@dataclass
class ProductPlacement:
    name: str
    description: str
    bbox: list[int]
    scale: ScaleName
    placement_reason: str
    lighting_hint: str
    requires_reference: bool = True
    placement_mode: PlacementMode = "supported"


@dataclass
class PosterText:
    content: str
    bbox: list[int]
    role: str = "body"


@dataclass
class SceneLayout:
    scene_id: str
    background_prompt: str
    style: str
    camera_view: str
    product: ProductPlacement
    text_safe_area: list[int]
    texts: list[PosterText] = field(default_factory=list)


@dataclass
class PipelineInput:
    product_name: str
    campaign_prompt: str
    product_image: str | None = None
    num_scenes: int = 4
    style: StyleName = "lifestyle"
    scene_hint: str | None = None
    placement_mode: PlacementMode = "supported"
    product_category: str = "unknown"


@dataclass
class PipelineOutput:
    run_id: str
    final_images: list[str]
    layouts: list[str]
    artifacts_dir: str


@dataclass
class BrandSceneConfig:
    output_root: Path = Path(os.environ.get("BRANDSCENE_OUTPUT_ROOT", "outputs"))
    canvas_size: tuple[int, int] = (1024, 1024)
    gpu_id: int = 0
    layout_backend: str = "heuristic"
    agent_mode: str = "linear"
    qa_backend: str = "heuristic"
    background_backend: str = "mock"
    fusion_backend: str = "composite"
    fusion_refine_backend: str = "none"
    fusion_refine_policy: str = "never"
    enable_fusion_qa: bool = False
    fusion_retry_max_attempts: int = 2
    fusion_qa_thresholds_path: Path = Path("configs/fusion_qa_thresholds.json")
    max_retry_per_stage: int = 1
    enable_experience_memory: bool = False
    experience_memory_path: Path = Path("outputs/experience_memory.json")
    vlm_model_or_api: str = "heuristic_vlm_stub"
    openai_model: str = "gpt-5.5"
    openai_image_model: str = "gpt-image-2"
    local_flux_repo: Path = Path(os.environ.get("FLUX_REPO", "../flux"))
    local_flux_python: Path = Path(os.environ.get("FLUX_PYTHON", sys.executable))
    hf_hub_cache: Path = Path(
        os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")
    ).expanduser()
    offline_hf: bool = True
    flux_width: int = 1024
    flux_height: int = 1024
    flux_steps: int = 20
    flux_guidance: float = 2.5
    flux_offload: bool = True
    flux_execution_mode: str = "subprocess"
    dry_run: bool = False
    render_poster_text: bool = True
    enable_ocr_check: bool = True
    enable_light_retry: bool = True
    enable_background_retry: bool = True
    background_retry_max_attempts: int = 1
    poster_font_path: Path = Path(
        os.environ.get(
            "BRANDSCENE_FONT_PATH",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
    )
    powerpaint_python: Path = Path(os.environ.get("POWERPAINT_PYTHON", sys.executable))
    powerpaint_repo: Path = Path(
        os.environ.get("POWERPAINT_REPO", "third_party/PowerPaint")
    )
    powerpaint_checkpoint: Path = Path(
        os.environ.get("POWERPAINT_CHECKPOINT", "models/powerpaint")
    )
    powerpaint_steps: int = 30
    powerpaint_guidance: float = 7.5
    powerpaint_roi_size: int = 640
    powerpaint_timeout_seconds: int = 900


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def ensure_bbox_inside(bbox: list[int], size: tuple[int, int]) -> list[int]:
    x, y, width, height = [int(v) for v in bbox]
    canvas_w, canvas_h = size
    width = max(1, min(width, canvas_w))
    height = max(1, min(height, canvas_h))
    x = max(0, min(x, canvas_w - width))
    y = max(0, min(y, canvas_h - height))
    return [x, y, width, height]


def coerce_style(value: str) -> StyleName:
    normalized = value.strip().lower()
    if normalized in {"premium", "lifestyle", "minimal", "outdoor"}:
        return normalized  # type: ignore[return-value]
    return "lifestyle"


def scene_layout_from_dict(payload: dict[str, Any]) -> SceneLayout:
    product_payload = payload.get("product", {}) or {}
    placement_mode = product_payload.get("placement_mode", "supported")
    if placement_mode not in {"supported", "floating"}:
        placement_mode = "supported"
    product = ProductPlacement(
        name=str(product_payload.get("name", "Product")),
        description=str(product_payload.get("description", "")),
        bbox=[int(value) for value in product_payload.get("bbox", [0, 0, 1, 1])],
        scale=product_payload.get("scale", "hero") if product_payload.get("scale") in {"hero", "medium", "small"} else "hero",
        placement_reason=str(product_payload.get("placement_reason", "")),
        lighting_hint=str(product_payload.get("lighting_hint", "")),
        requires_reference=bool(product_payload.get("requires_reference", True)),
        placement_mode=placement_mode,
    )
    texts = [
        PosterText(
            content=str(item.get("content", "")),
            bbox=[int(value) for value in item.get("bbox", [0, 0, 1, 1])],
            role=str(item.get("role", "body")),
        )
        for item in payload.get("texts", [])
        if isinstance(item, dict)
    ]
    return SceneLayout(
        scene_id=str(payload.get("scene_id", "scene_001")),
        background_prompt=str(payload.get("background_prompt", "")),
        style=str(payload.get("style", "lifestyle")),
        camera_view=str(payload.get("camera_view", "product advertising view")),
        product=product,
        text_safe_area=[int(value) for value in payload.get("text_safe_area", [0, 0, 1, 1])],
        texts=texts,
    )
