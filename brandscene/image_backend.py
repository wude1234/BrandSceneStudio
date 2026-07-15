"""Image generation and product fusion backends."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageStat

from .schemas import BrandSceneConfig, SceneLayout


FLUX_BASE_SEED = 42


def make_mock_background(layout: SceneLayout, size: tuple[int, int]) -> Image.Image:
    width, height = size
    base = Image.new("RGB", size, (232, 229, 222))
    draw = ImageDraw.Draw(base)
    if "clean ecommerce studio" in layout.background_prompt.lower():
        top = (246, 247, 246)
        bottom = (214, 218, 216)
        for y in range(height):
            ratio = y / max(1, height - 1)
            color = tuple(int(top[i] * (1 - ratio) + bottom[i] * ratio) for i in range(3))
            draw.line((0, y, width, y), fill=color)
        draw.rectangle((0, int(height * 0.66), width, height), fill=(224, 224, 220))
        return base.filter(ImageFilter.GaussianBlur(radius=0.2))
    palette = {
        "premium": ((38, 38, 42), (218, 208, 190)),
        "lifestyle": ((210, 223, 218), (178, 137, 91)),
        "minimal": ((244, 244, 242), (185, 188, 190)),
        "outdoor": ((190, 216, 180), (108, 138, 96)),
    }
    top, bottom = palette.get(layout.style, palette["lifestyle"])
    for y in range(height):
        ratio = y / max(1, height - 1)
        color = tuple(int(top[i] * (1 - ratio) + bottom[i] * ratio) for i in range(3))
        draw.line((0, y, width, y), fill=color)
    draw.rectangle((0, int(height * 0.62), width, height), fill=(185, 164, 140))
    if layout.style in {"lifestyle", "outdoor"}:
        x, y, w, h = [int(value) for value in layout.product.bbox]
        prop_y = min(height - 32, y + int(h * 0.54))
        left_x = max(0, x - 118)
        right_x = min(width - 1, x + w + 22)
        draw.ellipse((left_x, prop_y - 42, left_x + 82, prop_y + 48), fill=(58, 42, 30), outline=(232, 218, 166), width=5)
        draw.rectangle((right_x, prop_y - 96, min(width, right_x + 72), prop_y + 42), fill=(72, 48, 34), outline=(230, 210, 160), width=5)
        for offset in range(0, 86, 12):
            draw.line((right_x, prop_y - 90 + offset, min(width, right_x + 72), prop_y - 58 + offset), fill=(238, 225, 180), width=3)
        draw.line((max(0, x - 140), prop_y + 58, min(width, x + w + 132), prop_y + 58), fill=(46, 38, 30), width=8)
    draw.text((32, 32), layout.scene_id, fill=(40, 40, 40))
    return base.filter(ImageFilter.GaussianBlur(radius=0.2))


def draw_overlay(image: Image.Image, layout: SceneLayout) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    x, y, w, h = layout.product.bbox
    tx, ty, tw, th = layout.text_safe_area
    draw.rectangle((x, y, x + w, y + h), outline=(235, 48, 48), width=5)
    draw.text((x + 8, y + 8), layout.product.name, fill=(235, 48, 48))
    draw.rectangle((tx, ty, tx + tw, ty + th), outline=(40, 110, 230), width=4)
    draw.text((tx + 8, ty + 8), "text safe area", fill=(40, 110, 230))
    for text in layout.texts:
        bx, by, bw, bh = text.bbox
        draw.rectangle((bx, by, bx + bw, by + bh), outline=(24, 140, 255), width=3)
        draw.text((bx + 6, by + 6), f"{text.role}: {text.content}", fill=(24, 140, 255))
    return overlay


def make_mask(size: tuple[int, int], bbox: list[int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    x, y, w, h = bbox
    draw.rectangle((x, y, x + w - 1, y + h - 1), fill=255)
    return mask


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _mean_luminance(image: Image.Image) -> float:
    stat = ImageStat.Stat(image.convert("RGB"))
    red, green, blue = stat.mean[:3]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _safe_crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image | None:
    left = max(0, min(image.width, int(box[0])))
    top = max(0, min(image.height, int(box[1])))
    right = max(0, min(image.width, int(box[2])))
    bottom = max(0, min(image.height, int(box[3])))
    if right <= left or bottom <= top:
        return None
    return image.crop((left, top, right, bottom))


def _match_product_to_background(product: Image.Image, background_patch: Image.Image) -> Image.Image:
    """Lightweight foreground harmonization.

    This follows the practical part of classic color-transfer methods: gently
    align foreground channel means/variance with the local background while
    preserving the product's brand colors.
    """

    alpha = product.getchannel("A")
    if alpha.getbbox() is None or background_patch.width < 2 or background_patch.height < 2:
        return product

    foreground = product.convert("RGB")
    background = background_patch.convert("RGB").resize(product.size, Image.Resampling.BILINEAR)
    fg_stat = ImageStat.Stat(foreground, alpha)
    bg_stat = ImageStat.Stat(background)
    channels = foreground.split()
    adjusted_channels = []
    for index, channel in enumerate(channels):
        fg_mean = float(fg_stat.mean[index])
        bg_mean = float(bg_stat.mean[index])
        fg_std = max(1.0, float(fg_stat.stddev[index]))
        bg_std = max(1.0, float(bg_stat.stddev[index]))
        scale = _clamp((bg_std / fg_std) ** 0.35, 0.82, 1.14)
        target_mean = fg_mean + _clamp((bg_mean - fg_mean) * 0.22, -20.0, 20.0)
        lookup = [
            int(_clamp((value - fg_mean) * scale + target_mean, 0, 255))
            for value in range(256)
        ]
        adjusted_channels.append(channel.point(lookup))

    adjusted = Image.merge("RGBA", (*adjusted_channels, alpha))
    return Image.blend(product, adjusted, 0.46)


def _shadow_alpha_for_background(background_patch: Image.Image) -> tuple[int, int]:
    luminance = _mean_luminance(background_patch) / 255.0
    broad = int(_clamp(56 + luminance * 58, 50, 116))
    core = int(_clamp(82 + luminance * 64, 72, 146))
    return broad, core


def _flux_prompt(layout: SceneLayout) -> str:
    return (
        f"{layout.background_prompt}\n"
        f"Camera: {layout.camera_view}\n"
        "Strictly empty set: no product, no package, no container, no logo, no sign, "
        "no readable text, no letters, no typography, no watermark."
    )


def _flux_seed(layout: SceneLayout) -> int:
    seed_material = f"{layout.scene_id}|{layout.product.name}|{layout.background_prompt}|{layout.style}"
    digest = hashlib.sha256(seed_material.encode("utf-8")).hexdigest()
    return FLUX_BASE_SEED + int(digest[:8], 16) % 900_000


def _prepare_flux_env(config: BrandSceneConfig, env: dict[str, str] | None = None) -> dict[str, str]:
    prepared = os.environ.copy() if env is None else dict(env)
    flux_src = str(config.local_flux_repo / "src")
    existing_pythonpath = prepared.get("PYTHONPATH", "")
    prepared["PYTHONPATH"] = (
        flux_src if not existing_pythonpath else f"{flux_src}{os.pathsep}{existing_pythonpath}"
    )
    prepared["HF_HUB_CACHE"] = str(config.hf_hub_cache)
    tmp_root = config.output_root.parent / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    prepared["TMPDIR"] = str(tmp_root)
    prepared["TEMP"] = str(tmp_root)
    prepared["TMP"] = str(tmp_root)
    prepared["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
    if config.offline_hf:
        prepared["HF_HUB_OFFLINE"] = "1"
        prepared["TRANSFORMERS_OFFLINE"] = "1"
    return prepared


def _tail_text(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def _base_flux_report(
    *,
    config: BrandSceneConfig,
    prompt: str,
    execution_mode: str,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "execution_mode": execution_mode,
        "prompt": prompt,
        "cwd": str(config.local_flux_repo),
        "physical_gpu_id": config.gpu_id,
        "cuda_visible_devices": str(config.gpu_id),
        "effective_device": "cuda:0",
        "flux_width": config.flux_width,
        "flux_height": config.flux_height,
        "flux_steps": config.flux_steps,
        "flux_guidance": config.flux_guidance,
        "flux_offload": config.flux_offload,
        "hf_hub_cache": str(config.hf_hub_cache),
        "offline_hf": config.offline_hf,
        "output_dir": str(output_dir),
    }


def _write_flux_report(output_dir: Path, command_report: dict[str, Any]) -> None:
    (output_dir / "flux_command.json").write_text(
        json.dumps(command_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _background_cache_root(config: BrandSceneConfig) -> Path:
    return config.output_root.parent / "background_cache"


def _background_cache_key(config: BrandSceneConfig, prompt: str, seed: int) -> str:
    payload = {
        "prompt": prompt,
        "width": config.flux_width,
        "height": config.flux_height,
        "steps": config.flux_steps,
        "guidance": config.flux_guidance,
        "seed": seed,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _background_cache_paths(config: BrandSceneConfig, prompt: str, seed: int) -> tuple[str, Path, Path]:
    cache_key = _background_cache_key(config, prompt, seed)
    cache_root = _background_cache_root(config)
    return cache_key, cache_root / f"{cache_key}.jpg", cache_root / f"{cache_key}.json"


def _average_hash(image_path: Path, size: int = 8) -> str:
    image = Image.open(image_path).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    pixels = list(image.getdata())
    mean = sum(pixels) / max(1, len(pixels))
    bits = ["1" if value >= mean else "0" for value in pixels]
    return "".join(f"{int(''.join(bits[index:index + 4]), 2):x}" for index in range(0, len(bits), 4))


def _hamming_hex(left: str, right: str) -> int:
    if not left or not right or len(left) != len(right):
        return 999
    return sum(bin(int(a, 16) ^ int(b, 16)).count("1") for a, b in zip(left, right))


def _background_registry_path(config: BrandSceneConfig) -> Path:
    return config.output_root.parent / "background_registry.jsonl"


def _record_background_registry(
    config: BrandSceneConfig,
    *,
    prompt: str,
    seed: int,
    image_path: Path,
    command_report: dict[str, Any],
) -> None:
    registry_path = _background_registry_path(config)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    image_hash = _average_hash(image_path)
    nearest = None
    if registry_path.exists():
        try:
            for line in registry_path.read_text(encoding="utf-8").splitlines()[-500:]:
                if not line.strip():
                    continue
                row = json.loads(line)
                distance = _hamming_hex(image_hash, str(row.get("average_hash", "")))
                if nearest is None or distance < nearest["hamming_distance"]:
                    nearest = {
                        "hamming_distance": distance,
                        "image_path": row.get("image_path"),
                        "cache_key": row.get("cache_key"),
                        "seed": row.get("seed"),
                    }
        except Exception:
            nearest = None
    cache_key = _background_cache_key(config, prompt, seed)
    row = {
        "cache_key": cache_key,
        "seed": seed,
        "average_hash": image_hash,
        "image_path": str(image_path),
        "prompt_digest": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        "nearest": nearest,
    }
    with registry_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    command_report["background_registry"] = {
        "path": str(registry_path),
        "average_hash": image_hash,
        "nearest": nearest,
    }


def _background_cache_quality(image_path: Path) -> dict[str, object]:
    image = Image.open(image_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    gray = image.convert("L")
    hsv = image.convert("HSV")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    hist = edges.histogram()
    edge_ratio = sum(hist[34:]) / max(1, image.width * image.height)
    luma_stddev = float(ImageStat.Stat(gray).stddev[0])
    saturation_mean = float(ImageStat.Stat(hsv.getchannel("S")).mean[0]) / 255.0
    blurred = image.filter(ImageFilter.GaussianBlur(radius=10))
    texture = ImageChops.difference(image, blurred).convert("L")
    texture_stddev = float(ImageStat.Stat(texture).stddev[0])
    warnings = []
    if luma_stddev > 44 and edge_ratio > 0.012:
        warnings.append("background_has_high_light_shadow_variation")
    if texture_stddev > 12.5 and edge_ratio > 0.012:
        warnings.append("background_has_busy_texture_or_surface_pattern")
    if saturation_mean > 0.16 and edge_ratio > 0.018:
        warnings.append("background_palette_or_regions_too_busy")
    return {
        "edge_ratio": round(edge_ratio, 4),
        "luma_stddev": round(luma_stddev, 2),
        "saturation_mean": round(saturation_mean, 3),
        "texture_stddev": round(texture_stddev, 2),
        "warnings": warnings,
        "pass": not warnings,
    }


def _load_cached_background(config: BrandSceneConfig, prompt: str, seed: int, output_dir: Path, command_report: dict[str, Any]) -> Image.Image | None:
    cache_key, image_path, meta_path = _background_cache_paths(config, prompt, seed)
    if not image_path.exists() or image_path.stat().st_size <= 0:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    cached_copy = output_dir / "img_0.jpg"
    shutil.copy2(image_path, cached_copy)
    _record_background_registry(config, prompt=prompt, seed=seed, image_path=cached_copy, command_report=command_report)
    command_report.update(
        {
            "returncode": 0,
            "background_cache_hit": True,
            "background_cache_key": cache_key,
            "background_cache_image": str(image_path),
            "background_cache_meta": str(meta_path),
            "cmd": [],
            "request_seconds": 0.0,
        }
    )
    _write_flux_report(output_dir, command_report)
    return Image.open(cached_copy).convert("RGB").resize(config.canvas_size)


def _store_cached_background(config: BrandSceneConfig, prompt: str, seed: int, image_path: Path, command_report: dict[str, Any]) -> None:
    cache_key, cache_image, cache_meta = _background_cache_paths(config, prompt, seed)
    quality = _background_cache_quality(image_path)
    _record_background_registry(config, prompt=prompt, seed=seed, image_path=image_path, command_report=command_report)
    if not quality["pass"]:
        command_report.update(
            {
                "background_cache_hit": False,
                "background_cache_skipped": True,
                "background_cache_skip_reason": "background_quality_gate_failed",
                "background_cache_quality": quality,
                "background_cache_key": cache_key,
            }
        )
        return
    cache_image.parent.mkdir(parents=True, exist_ok=True)
    if not cache_image.exists():
        shutil.copy2(image_path, cache_image)
    meta = {
        "background_cache_key": cache_key,
        "prompt": prompt,
        "flux_width": config.flux_width,
        "flux_height": config.flux_height,
        "flux_steps": config.flux_steps,
        "flux_guidance": config.flux_guidance,
        "seed": seed,
        "source_image": str(image_path),
        "quality": quality,
    }
    cache_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    command_report.update(
        {
            "background_cache_hit": False,
            "background_cache_key": cache_key,
            "background_cache_image": str(cache_image),
            "background_cache_meta": str(cache_meta),
            "background_cache_quality": quality,
        }
    )


class LocalFluxPersistentBackend:
    """In-process FLUX worker that keeps model weights loaded across prompts."""

    def __init__(self, config: BrandSceneConfig, *, model_name: str = "flux-dev") -> None:
        self.config = config
        self.model_name = model_name
        self._loaded = False
        self._load_seconds: float | None = None
        self._generation_count = 0
        self._torch: Any = None
        self._denoise: Any = None
        self._get_noise: Any = None
        self._get_schedule: Any = None
        self._prepare: Any = None
        self._unpack: Any = None
        self._save_image: Any = None
        self._t5: Any = None
        self._clip: Any = None
        self._model: Any = None
        self._ae: Any = None
        self._nsfw_classifier: Any = None
        self._torch_device: Any = None

    def _ensure_env(self) -> None:
        env = _prepare_flux_env(self.config)
        os.environ.update(env)
        flux_src = str(self.config.local_flux_repo / "src")
        if flux_src not in sys.path:
            sys.path.insert(0, flux_src)

    def _load(self) -> None:
        if self._loaded:
            return
        self._ensure_env()
        cwd = Path.cwd()
        start = time.perf_counter()
        try:
            os.chdir(self.config.local_flux_repo)
            import torch
            from transformers import pipeline

            from flux.sampling import denoise, get_noise, get_schedule, prepare, unpack
            from flux.util import configs, load_ae, load_clip, load_flow_model, load_t5, save_image

            if self.model_name not in configs:
                available = ", ".join(configs.keys())
                raise ValueError(f"unknown FLUX model name '{self.model_name}', choose from {available}")

            device_label = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._torch = torch
            self._denoise = denoise
            self._get_noise = get_noise
            self._get_schedule = get_schedule
            self._prepare = prepare
            self._unpack = unpack
            self._save_image = save_image
            self._torch_device = torch.device(device_label)

            nsfw_device = "cpu" if self.config.flux_offload else device_label
            self._nsfw_classifier = pipeline(
                "image-classification",
                model="Falconsai/nsfw_image_detection",
                device=nsfw_device,
            )
            self._t5 = load_t5(
                self._torch_device,
                max_length=256 if self.model_name == "flux-schnell" else 512,
            )
            self._clip = load_clip(self._torch_device)
            self._model = load_flow_model(
                self.model_name,
                device="cpu" if self.config.flux_offload else self._torch_device,
            )
            self._ae = load_ae(
                self.model_name,
                device="cpu" if self.config.flux_offload else self._torch_device,
            )
            self._loaded = True
            self._load_seconds = time.perf_counter() - start
        finally:
            os.chdir(cwd)

    def generate(self, layout: SceneLayout, output_dir: Path) -> Image.Image:
        output_dir.mkdir(parents=True, exist_ok=True)
        prompt = _flux_prompt(layout)
        seed = _flux_seed(layout)
        command_report = _base_flux_report(
            config=self.config,
            prompt=prompt,
            execution_mode="persistent",
            output_dir=output_dir,
        )
        command_report.update(
            {
                "model_name": self.model_name,
                "seed": seed,
                "worker_loaded_before_request": self._loaded,
                "worker_generation_index": self._generation_count,
            }
        )
        _write_flux_report(output_dir, command_report)
        cached = _load_cached_background(self.config, prompt, seed, output_dir, command_report)
        if cached is not None:
            return cached

        stdout_path = output_dir / "flux_stdout.log"
        stderr_path = output_dir / "flux_stderr.log"
        start = time.perf_counter()
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    print("persistent FLUX worker request started")
                    print(f"worker_loaded_before_request={command_report['worker_loaded_before_request']}")
                    self._load()
                    height = 16 * (int(self.config.flux_height) // 16)
                    width = 16 * (int(self.config.flux_width) // 16)
                    output_name = str(output_dir / "img_{idx}.jpg")
                    torch = self._torch
                    with torch.inference_mode():
                        x = self._get_noise(
                            1,
                            height,
                            width,
                            device=self._torch_device,
                            dtype=torch.bfloat16,
                            seed=seed,
                        )
                        if self.config.flux_offload:
                            self._ae = self._ae.cpu()
                            torch.cuda.empty_cache()
                            self._t5 = self._t5.to(self._torch_device)
                            self._clip = self._clip.to(self._torch_device)
                        inp = self._prepare(self._t5, self._clip, x, prompt=prompt)
                        timesteps = self._get_schedule(
                            int(self.config.flux_steps),
                            inp["img"].shape[1],
                            shift=(self.model_name != "flux-schnell"),
                        )

                        if self.config.flux_offload:
                            self._t5 = self._t5.cpu()
                            self._clip = self._clip.cpu()
                            torch.cuda.empty_cache()
                            self._model = self._model.to(self._torch_device)

                        x = self._denoise(
                            self._model,
                            **inp,
                            timesteps=timesteps,
                            guidance=float(self.config.flux_guidance),
                        )

                        if self.config.flux_offload:
                            self._model = self._model.cpu()
                            torch.cuda.empty_cache()
                            self._ae.decoder.to(x.device)

                        x = self._unpack(x.float(), height, width)
                        with torch.autocast(device_type=self._torch_device.type, dtype=torch.bfloat16):
                            x = self._ae.decode(x)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        idx_after = self._save_image(
                            self._nsfw_classifier,
                            self.model_name,
                            output_name,
                            0,
                            x,
                            True,
                            prompt,
                            track_usage=False,
                        )
            self._generation_count += 1
            elapsed = time.perf_counter() - start
            created = sorted(output_dir.glob("img_*.jpg"), key=lambda path: path.stat().st_mtime)
            command_report.update(
                {
                    "returncode": 0,
                    "load_seconds": self._load_seconds,
                    "request_seconds": elapsed,
                    "saved_image_count_after_request": idx_after,
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                }
            )
            if created:
                _store_cached_background(self.config, prompt, seed, created[-1], command_report)
            with stdout_path.open("a", encoding="utf-8") as stdout:
                stdout.write(
                    "\n".join(
                        [
                            "persistent FLUX worker request completed",
                            f"loaded_once={self._loaded}",
                            f"load_seconds={self._load_seconds}",
                            f"request_seconds={elapsed:.3f}",
                            f"generation_count={self._generation_count}",
                        ]
                    )
                    + "\n"
                )
            _write_flux_report(output_dir, command_report)
            if not created:
                raise RuntimeError("persistent FLUX worker completed without writing an image")
            return Image.open(created[-1]).convert("RGB").resize(self.config.canvas_size)
        except Exception as exc:
            command_report.update(
                {
                    "returncode": 1,
                    "error": f"{type(exc).__name__}: {exc}",
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                }
            )
            stderr_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            _write_flux_report(output_dir, command_report)
            raise


def generate_local_flux_background(
    layout: SceneLayout,
    config: BrandSceneConfig,
    output_dir: Path,
    *,
    persistent_backend: LocalFluxPersistentBackend | None = None,
) -> Image.Image:
    if persistent_backend is not None:
        return persistent_backend.generate(layout, output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    before = set(output_dir.glob("img_*.jpg"))
    env = _prepare_flux_env(config)
    prompt = _flux_prompt(layout)
    seed = _flux_seed(layout)
    cmd = [
        str(config.local_flux_python),
        "-m",
        "flux",
        "t2i",
        "--name",
        "flux-dev",
        "--width",
        str(config.flux_width),
        "--height",
        str(config.flux_height),
        "--num_steps",
        str(config.flux_steps),
        "--guidance",
        str(config.flux_guidance),
        "--seed",
        str(seed),
        "--prompt",
        prompt,
        "--device",
        "cuda:0",
        "--output_dir",
        str(output_dir),
    ]
    if config.flux_offload:
        cmd.append("--offload")
    command_report = _base_flux_report(
        config=config,
        prompt=prompt,
        execution_mode="subprocess",
        output_dir=output_dir,
    )
    command_report["cmd"] = cmd
    command_report["seed"] = seed

    _write_flux_report(output_dir, command_report)
    cached = _load_cached_background(config, prompt, seed, output_dir, command_report)
    if cached is not None:
        return cached

    stdout_path = output_dir / "flux_stdout.log"
    stderr_path = output_dir / "flux_stderr.log"
    start = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(
            cmd,
            cwd=str(config.local_flux_repo),
            env=env,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    command_report["returncode"] = completed.returncode
    command_report["stdout_log"] = str(stdout_path)
    command_report["stderr_log"] = str(stderr_path)
    command_report["request_seconds"] = time.perf_counter() - start
    stderr_tail = _tail_text(stderr_path)
    if stderr_tail:
        command_report["stderr_tail"] = stderr_tail
    _write_flux_report(output_dir, command_report)
    if completed.returncode != 0:
        hint = ""
        if completed.returncode == -9:
            hint = (
                " Process was killed by SIGKILL; on this machine that usually means system memory/swap pressure "
                "during FLUX CPU offload or an external kill."
            )
        raise RuntimeError(
            f"local FLUX command failed with returncode {completed.returncode}.{hint}\n"
            f"stderr tail:\n{stderr_tail[-2000:]}\n"
            f"stderr_log={stderr_path}"
        )
    after = set(output_dir.glob("img_*.jpg"))
    created = sorted(after - before, key=lambda path: path.stat().st_mtime)
    if not created:
        created = sorted(after, key=lambda path: path.stat().st_mtime)
    if not created:
        raise RuntimeError("local FLUX command completed without writing an image")
    _store_cached_background(config, prompt, seed, created[-1], command_report)
    _write_flux_report(output_dir, command_report)
    return Image.open(created[-1]).convert("RGB").resize(config.canvas_size)


def composite_product(background: Image.Image, layout: SceneLayout, product_image: str | None) -> Image.Image:
    result = background.convert("RGB").copy()
    x, y, w, h = layout.product.bbox
    if product_image and Path(product_image).exists():
        product = Image.open(product_image).convert("RGBA")
        alpha_bbox = product.getchannel("A").getbbox()
        if alpha_bbox is not None:
            product = product.crop(alpha_bbox)
        product.thumbnail((w, h), Image.Resampling.LANCZOS)
        patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        px = (w - product.width) // 2
        py = max(0, h - product.height - max(4, h // 40))
        local_background = (
            _safe_crop(result, (x, y, x + w, y + h))
            or Image.new("RGB", (w, h), (230, 230, 226))
        )
        product_background = (
            _safe_crop(result, (x + px, y + py, x + px + product.width, y + py + product.height))
            or local_background
        )
        product = _match_product_to_background(product, product_background)
        broad_shadow_alpha, core_shadow_alpha = _shadow_alpha_for_background(local_background)
        shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow)
        cast_alpha = product.getchannel("A").filter(ImageFilter.GaussianBlur(max(5, w // 46)))
        cast_alpha = cast_alpha.point(lambda value: min(max(52, broad_shadow_alpha), int(value * 0.30)))
        cast_shadow = Image.new("RGBA", product.size, (0, 0, 0, 0))
        cast_shadow.putalpha(cast_alpha)
        shadow.alpha_composite(cast_shadow, (px + max(4, w // 38), min(h - 1, py + max(8, h // 32))))
        contact_y = min(h - 1, py + product.height - max(2, product.height // 26))
        shadow_w = max(24, int(product.width * 0.92))
        shadow_h = max(12, int(product.height * 0.10))
        center_x = px + product.width // 2
        shadow_draw.ellipse(
            (
                center_x - shadow_w // 2,
                contact_y - shadow_h // 2,
                center_x + shadow_w // 2,
                contact_y + shadow_h // 2,
            ),
            fill=(0, 0, 0, broad_shadow_alpha),
        )
        shadow_draw.ellipse(
            (
                center_x - max(18, int(shadow_w * 0.38)),
                contact_y - max(4, shadow_h // 5),
                center_x + max(18, int(shadow_w * 0.38)),
                contact_y + max(5, shadow_h // 5),
            ),
            fill=(0, 0, 0, core_shadow_alpha),
        )
        core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        core_draw = ImageDraw.Draw(core)
        core_draw.ellipse(
            (
                center_x - max(16, int(shadow_w * 0.30)),
                contact_y - max(3, int(shadow_h * 0.14)),
                center_x + max(16, int(shadow_w * 0.30)),
                contact_y + max(4, int(shadow_h * 0.12)),
            ),
            fill=(0, 0, 0, min(176, core_shadow_alpha + 34)),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(max(6, w // 34)))
        core = core.filter(ImageFilter.GaussianBlur(max(2, w // 92)))
        shadow.alpha_composite(core)
        patch.alpha_composite(product, (px, py))
        ambient = local_background
        if ambient.size == (w, h):
            color = ambient.resize((1, 1), Image.Resampling.BILINEAR).getpixel((0, 0))
            tint = Image.new("RGBA", (w, h), (*color, 0))
            tint.putalpha(patch.getchannel("A").point(lambda value: int(value * 0.055)))
            patch = Image.alpha_composite(patch, tint)
        result = result.convert("RGBA")
        result.alpha_composite(shadow, (x, y))
        result.alpha_composite(patch, (x, y))
        return result.convert("RGB")

    draw = ImageDraw.Draw(result)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=28, fill=(248, 247, 242), outline=(55, 55, 55), width=3)
    label = layout.product.name[:32]
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    draw.text((x + (w - text_w) // 2, y + (h - text_h) // 2), label, fill=(35, 35, 35), font=font)
    return result


def build_fusion_report(
    background: Image.Image,
    layout: SceneLayout,
    product_image: str | None,
    *,
    backend: str,
) -> dict[str, Any]:
    x, y, w, h = [int(value) for value in layout.product.bbox]
    local_background = _safe_crop(background.convert("RGB"), (x, y, x + w, y + h)) or Image.new("RGB", (w, h), (230, 230, 226))
    broad_shadow_alpha, core_shadow_alpha = _shadow_alpha_for_background(local_background)
    report: dict[str, Any] = {
        "backend": backend,
        "product_bbox": [x, y, w, h],
        "background_patch_size": list(local_background.size),
        "background_luminance": round(_mean_luminance(local_background), 2),
        "color_match": {
            "method": "local_channel_mean_variance_soft_transfer",
            "enabled": bool(product_image and Path(product_image).exists()),
            "blend": 0.46,
            "mean_shift_limit": 20.0,
            "std_scale_range": [0.82, 1.14],
        },
        "shadow": {
            "method": "mask_based_cast_and_contact_shadow",
            "broad_alpha": broad_shadow_alpha,
            "core_alpha": core_shadow_alpha,
            "adaptive_to_background_luminance": True,
        },
        "fill_refine": {
            "enabled": backend == "fill_refine",
            "status": "mock_fallback" if backend == "fill_refine" else "not_requested",
            "note": "No local fill model is invoked by default; composite result is preserved for product identity.",
        },
    }
    if not product_image or not Path(product_image).exists():
        report.update({"product_available": False, "placement": None})
        return report

    product = Image.open(product_image).convert("RGBA")
    alpha_bbox = product.getchannel("A").getbbox()
    crop_size = product.size
    if alpha_bbox is not None:
        crop_size = (alpha_bbox[2] - alpha_bbox[0], alpha_bbox[3] - alpha_bbox[1])
    scale = min(1.0, w / max(1, crop_size[0]), h / max(1, crop_size[1]))
    placed_w = max(1, int(crop_size[0] * scale))
    placed_h = max(1, int(crop_size[1] * scale))
    px = (w - placed_w) // 2
    py = max(0, h - placed_h - max(4, h // 40))
    report.update(
        {
            "product_available": True,
            "product_path": str(product_image),
            "source_size": list(product.size),
            "alpha_bbox": list(alpha_bbox) if alpha_bbox is not None else None,
            "cropped_size": list(crop_size),
            "placement": {
                "scale": round(scale, 4),
                "placed_size": [placed_w, placed_h],
                "local_offset": [px, py],
                "global_bbox_estimate": [x + px, y + py, placed_w, placed_h],
            },
        }
    )
    return report


def fill_refine_product(background: Image.Image, layout: SceneLayout, product_image: str | None) -> Image.Image:
    """Config-gated fill refinement placeholder.

    The v2 interface keeps product identity safe by falling back to the current
    compositing path until a local fill/inpaint backend is explicitly wired.
    """

    return composite_product(background, layout, product_image)


def openai_edit_product(
    background: Image.Image,
    mask: Image.Image,
    layout: SceneLayout,
    product_image: str | None,
    image_model: str,
) -> Image.Image:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for fusion_backend=openai_edit")

    from io import BytesIO

    from openai import OpenAI

    def png_file(image: Image.Image, name: str) -> BytesIO:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        buffer.name = name
        return buffer

    edit_mask = Image.new("RGBA", mask.size, (0, 0, 0, 255))
    alpha = mask.convert("L").point(lambda value: 0 if value > 127 else 255)
    edit_mask.putalpha(alpha)

    images = [png_file(background.convert("RGB"), "background.png")]
    if product_image and Path(product_image).exists():
        images.append(png_file(Image.open(product_image).convert("RGB"), "product.png"))

    client = OpenAI()
    prompt = (
        f"Integrate {layout.product.description} into the transparent mask region. "
        f"Placement reason: {layout.product.placement_reason}. "
        f"Lighting: {layout.product.lighting_hint}. Preserve the background outside the mask."
    )
    response = client.images.edit(
        model=image_model,
        image=images,
        mask=png_file(edit_mask, "mask.png"),
        prompt=prompt,
        size=f"{background.width}x{background.height}",
    )
    import base64

    edited = Image.open(BytesIO(base64.b64decode(response.data[0].b64_json))).convert("RGB")
    return Image.composite(edited, background.convert("RGB"), mask.convert("L"))
