"""Subprocess boundary for the isolated local PowerPaint environment."""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image

from .schemas import BrandSceneConfig


POWERPAINT_PROMPT = (
    "photorealistic product contact with the surface, coherent local lighting, "
    "natural soft contact shadow, seamless edge transition, preserve the existing object"
)
POWERPAINT_NEGATIVE = (
    "changed product, distorted object, changed logo, duplicate object, extra product, "
    "deformed shape, readable text, watermark"
)


def _square_roi(bbox: list[int], size: tuple[int, int], expansion: float = 0.25) -> tuple[int, int, int, int]:
    x, y, width, height = [int(value) for value in bbox]
    side = max(16, int(round(max(width, height) * (1.0 + expansion * 2.0))))
    side = min(side, size[0], size[1])
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    left = max(0, min(size[0] - side, left))
    top = max(0, min(size[1] - side, top))
    return left, top, left + side, top + side


class PowerPaintPersistentBackend:
    def __init__(self, config: BrandSceneConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._stderr_handle = None
        self._log_path: Path | None = None
        atexit.register(self.close)

    def availability(self) -> tuple[bool, str]:
        required = [
            self.config.powerpaint_python,
            self.config.powerpaint_repo,
            self.config.powerpaint_checkpoint / "realisticVisionV60B1_v51VAE" / "model_index.json",
            self.config.powerpaint_checkpoint / "PowerPaint_Brushnet" / "diffusion_pytorch_model.safetensors",
        ]
        missing = [str(path) for path in required if not Path(path).exists()]
        if missing:
            return False, f"missing_powerpaint_assets:{missing}"
        if self.config.background_backend == "local_flux" and self.config.flux_execution_mode == "persistent":
            return False, "deferred_required_to_avoid_flux_powerpaint_colocation"
        return True, "available"

    def _readline(self, timeout: int) -> str:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("PowerPaint worker is not running")
        ready, _, _ = select.select([self._process.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError(f"PowerPaint worker timed out after {timeout}s")
        line = self._process.stdout.readline()
        if not line:
            code = self._process.poll()
            raise RuntimeError(f"PowerPaint worker exited unexpectedly with code {code}")
        return line

    def _start(self, output_dir: Path) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        available, reason = self.availability()
        if not available:
            raise RuntimeError(reason)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = output_dir / "powerpaint_worker.log"
        self._stderr_handle = self._log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        cache_root = Path(
            os.environ.get("HF_HOME", "~/.cache/huggingface")
        ).expanduser()
        env.update(
            {
                "HF_HOME": str(cache_root),
                "HF_HUB_CACHE": str(cache_root / "hub"),
                "HUGGINGFACE_HUB_CACHE": str(cache_root / "hub"),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": str(self.config.gpu_id),
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONPATH": str(self.config.powerpaint_repo),
            }
        )
        worker_script = Path(__file__).resolve().parents[1] / "scripts" / "powerpaint_worker.py"
        cmd = [
            str(self.config.powerpaint_python),
            str(worker_script),
            "--repo",
            str(self.config.powerpaint_repo),
            "--checkpoint",
            str(self.config.powerpaint_checkpoint),
            "--device",
            "cuda",
        ]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            bufsize=1,
            env=env,
            cwd=str(self.config.powerpaint_repo),
        )
        response = json.loads(self._readline(self.config.powerpaint_timeout_seconds))
        if response.get("status") != "ready":
            raise RuntimeError(f"PowerPaint worker failed to start: {response}")

    def close(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                    process.stdin.flush()
                process.wait(timeout=10)
            except Exception:
                process.terminate()
        self._process = None
        if self._stderr_handle is not None:
            self._stderr_handle.close()
            self._stderr_handle = None

    def refine(
        self,
        *,
        deterministic: Image.Image,
        edit_mask: Image.Image,
        core_mask: Image.Image,
        bbox: list[int],
        output_dir: Path,
        seed: int,
    ) -> tuple[Image.Image, dict[str, Any], dict[str, Image.Image]]:
        available, reason = self.availability()
        if not available:
            return deterministic, {
                "enabled": True,
                "status": "skipped_unavailable",
                "reason": reason,
            }, {}

        output_dir.mkdir(parents=True, exist_ok=True)
        roi = _square_roi(bbox, deterministic.size)
        roi_size = max(256, int(self.config.powerpaint_roi_size))
        input_roi = deterministic.convert("RGB").crop(roi)
        mask_roi = edit_mask.convert("L").crop(roi)
        core_roi = core_mask.convert("L").crop(roi)
        input_model = input_roi.resize((roi_size, roi_size), Image.Resampling.LANCZOS)
        mask_model = mask_roi.resize((roi_size, roi_size), Image.Resampling.NEAREST)
        input_path = output_dir / "powerpaint_input.png"
        mask_path = output_dir / "powerpaint_mask.png"
        raw_output_path = output_dir / "powerpaint_output_raw.png"
        input_model.save(input_path)
        mask_model.save(mask_path)

        started = time.perf_counter()
        try:
            self._start(output_dir)
            assert self._process is not None and self._process.stdin is not None
            request = {
                "input_image": str(input_path),
                "mask_image": str(mask_path),
                "output_image": str(raw_output_path),
                "prompt": POWERPAINT_PROMPT,
                "negative_prompt": POWERPAINT_NEGATIVE,
                "steps": self.config.powerpaint_steps,
                "guidance": self.config.powerpaint_guidance,
                "seed": int(seed),
            }
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            response = json.loads(self._readline(self.config.powerpaint_timeout_seconds))
            if response.get("status") != "ok":
                raise RuntimeError(f"PowerPaint request failed: {response}")
            generated = Image.open(raw_output_path).convert("RGB").resize(input_roi.size, Image.Resampling.LANCZOS)
            editable = np.asarray(mask_roi, dtype=np.float32) / 255.0
            original_array = np.asarray(input_roi, dtype=np.float32)
            generated_array = np.asarray(generated, dtype=np.float32)
            blended_array = original_array * (1.0 - editable[:, :, None]) + generated_array * editable[:, :, None]
            blended_roi = Image.fromarray(np.clip(blended_array, 0, 255).astype(np.uint8), mode="RGB")

            final = deterministic.convert("RGB").copy()
            final.paste(blended_roi, (roi[0], roi[1]))
            core_full = core_mask.convert("L")
            final = Image.composite(deterministic.convert("RGB"), final, core_full)
            core_values = np.asarray(core_roi) > 127
            restored = np.asarray(final.crop(roi), dtype=np.uint8)
            baseline = np.asarray(input_roi, dtype=np.uint8)
            if np.any(core_values):
                equality = np.all(restored[core_values] == baseline[core_values], axis=1)
                core_lock_ratio = float(np.mean(equality))
            else:
                core_lock_ratio = 1.0
            elapsed = time.perf_counter() - started
            artifacts = {
                "powerpaint_input.png": input_model,
                "powerpaint_mask.png": mask_model,
                "powerpaint_output.png": generated,
                "powerpaint_blended.png": final,
            }
            return final, {
                "enabled": True,
                "status": "completed",
                "roi": list(roi),
                "roi_model_size": roi_size,
                "steps": self.config.powerpaint_steps,
                "guidance": self.config.powerpaint_guidance,
                "seed": int(seed),
                "seconds": round(elapsed, 3),
                "core_lock_ratio": round(core_lock_ratio, 4),
                "worker_log": str(self._log_path) if self._log_path else None,
            }, artifacts
        except Exception as exc:
            elapsed = time.perf_counter() - started
            return deterministic, {
                "enabled": True,
                "status": "failed_fallback",
                "reason": f"{type(exc).__name__}: {exc}",
                "seconds": round(elapsed, 3),
                "worker_log": str(self._log_path) if self._log_path else None,
            }, {
                "powerpaint_input.png": input_model,
                "powerpaint_mask.png": mask_model,
            }
