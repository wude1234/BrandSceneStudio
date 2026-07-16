"""Configuration loading for BrandScene Studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .schemas import BrandSceneConfig


def _path(value: Any, default: Path) -> Path:
    if value is None:
        return default
    return Path(str(value)).expanduser()


def _environment_path(name: str, current: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else current


def load_config(path: str | Path | None = None) -> BrandSceneConfig:
    config = BrandSceneConfig()
    if path is None:
        default_path = Path(__file__).resolve().parents[1] / "configs" / "brandscene.yaml"
        path = default_path if default_path.exists() else None
    if path is None:
        return config

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    model = payload.get("models", {})
    runtime = payload.get("runtime", {})
    generation = payload.get("generation", {})

    config.output_root = _path(runtime.get("output_root"), config.output_root)
    config.gpu_id = int(runtime.get("gpu_id", config.gpu_id))
    config.layout_backend = str(runtime.get("layout_backend", config.layout_backend))
    config.agent_mode = str(runtime.get("agent_mode", config.agent_mode))
    config.qa_backend = str(runtime.get("qa_backend", config.qa_backend))
    config.background_backend = str(runtime.get("background_backend", config.background_backend))
    config.fusion_backend = str(runtime.get("fusion_backend", config.fusion_backend))
    config.fusion_refine_backend = str(
        runtime.get("fusion_refine_backend", config.fusion_refine_backend)
    )
    config.fusion_refine_policy = str(
        runtime.get("fusion_refine_policy", config.fusion_refine_policy)
    )
    config.enable_fusion_qa = bool(runtime.get("enable_fusion_qa", config.enable_fusion_qa))
    config.fusion_retry_max_attempts = int(
        runtime.get("fusion_retry_max_attempts", config.fusion_retry_max_attempts)
    )
    config.fusion_qa_thresholds_path = _path(
        runtime.get("fusion_qa_thresholds_path"), config.fusion_qa_thresholds_path
    )
    config.max_retry_per_stage = int(runtime.get("max_retry_per_stage", config.max_retry_per_stage))
    config.enable_experience_memory = bool(
        runtime.get("enable_experience_memory", config.enable_experience_memory)
    )
    config.experience_memory_path = _path(
        runtime.get("experience_memory_path"), config.experience_memory_path
    )
    config.dry_run = bool(runtime.get("dry_run", config.dry_run))
    config.render_poster_text = bool(runtime.get("render_poster_text", config.render_poster_text))
    config.enable_ocr_check = bool(runtime.get("enable_ocr_check", config.enable_ocr_check))
    config.enable_light_retry = bool(runtime.get("enable_light_retry", config.enable_light_retry))
    config.enable_background_retry = bool(runtime.get("enable_background_retry", config.enable_background_retry))
    config.background_retry_max_attempts = int(
        runtime.get("background_retry_max_attempts", config.background_retry_max_attempts)
    )

    config.openai_model = str(model.get("openai_model", config.openai_model))
    config.openai_image_model = str(model.get("openai_image_model", config.openai_image_model))
    config.vlm_model_or_api = str(model.get("vlm_model_or_api", config.vlm_model_or_api))
    config.local_flux_repo = _path(model.get("local_flux_repo"), config.local_flux_repo)
    config.local_flux_python = _path(model.get("local_flux_python"), config.local_flux_python)
    config.hf_hub_cache = _path(model.get("hf_hub_cache"), config.hf_hub_cache)
    config.offline_hf = bool(model.get("offline_hf", config.offline_hf))
    config.poster_font_path = _path(model.get("poster_font_path"), config.poster_font_path)

    powerpaint = payload.get("powerpaint", {})
    config.powerpaint_python = _path(powerpaint.get("python"), config.powerpaint_python)
    config.powerpaint_repo = _path(powerpaint.get("repo"), config.powerpaint_repo)
    config.powerpaint_checkpoint = _path(
        powerpaint.get("checkpoint"), config.powerpaint_checkpoint
    )
    config.powerpaint_steps = int(powerpaint.get("steps", config.powerpaint_steps))
    config.powerpaint_guidance = float(
        powerpaint.get("guidance", config.powerpaint_guidance)
    )
    config.powerpaint_roi_size = int(powerpaint.get("roi_size", config.powerpaint_roi_size))
    config.powerpaint_timeout_seconds = int(
        powerpaint.get("timeout_seconds", config.powerpaint_timeout_seconds)
    )

    canvas_size = generation.get("canvas_size", list(config.canvas_size))
    config.canvas_size = (int(canvas_size[0]), int(canvas_size[1]))
    config.flux_width = int(generation.get("flux_width", config.canvas_size[0]))
    config.flux_height = int(generation.get("flux_height", config.canvas_size[1]))
    config.flux_steps = int(generation.get("flux_steps", config.flux_steps))
    config.flux_guidance = float(generation.get("flux_guidance", config.flux_guidance))
    config.flux_offload = bool(generation.get("flux_offload", config.flux_offload))
    config.flux_execution_mode = str(generation.get("flux_execution_mode", config.flux_execution_mode))

    config.output_root = _environment_path("BRANDSCENE_OUTPUT_ROOT", config.output_root)
    config.local_flux_repo = _environment_path("FLUX_REPO", config.local_flux_repo)
    config.local_flux_python = _environment_path("FLUX_PYTHON", config.local_flux_python)
    config.hf_hub_cache = _environment_path("HF_HUB_CACHE", config.hf_hub_cache)
    config.poster_font_path = _environment_path("BRANDSCENE_FONT_PATH", config.poster_font_path)
    config.powerpaint_python = _environment_path("POWERPAINT_PYTHON", config.powerpaint_python)
    config.powerpaint_repo = _environment_path("POWERPAINT_REPO", config.powerpaint_repo)
    config.powerpaint_checkpoint = _environment_path(
        "POWERPAINT_CHECKPOINT", config.powerpaint_checkpoint
    )
    config.experience_memory_path = _environment_path(
        "BRANDSCENE_EXPERIENCE_MEMORY", config.experience_memory_path
    )

    return config
