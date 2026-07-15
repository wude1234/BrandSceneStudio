#!/usr/bin/env python3
"""Offline JSONL worker for local PowerPaint v2.1 refinement."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent local PowerPaint worker")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class Controller:
    def __init__(self, repo: Path, checkpoint: Path, device: str) -> None:
        sys.path.insert(0, str(repo))
        import torch
        from diffusers import UniPCMultistepScheduler
        from safetensors.torch import load_model
        from transformers import CLIPTextModel

        from powerpaint.models.BrushNet_CA import BrushNetModel
        from powerpaint.models.unet_2d_condition import UNet2DConditionModel
        from powerpaint.pipelines.pipeline_PowerPaint_Brushnet_CA import (
            StableDiffusionPowerPaintBrushNetPipeline,
        )
        from powerpaint.utils.utils import TokenizerWrapper, add_tokens

        self.torch = torch
        self.device = device
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        base = checkpoint / "realisticVisionV60B1_v51VAE"
        brushnet_path = checkpoint / "PowerPaint_Brushnet"
        required = [
            base / "model_index.json",
            brushnet_path / "diffusion_pytorch_model.safetensors",
            brushnet_path / "pytorch_model.bin",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"PowerPaint checkpoint is incomplete: {missing}")

        template_unet = UNet2DConditionModel.from_pretrained(
            str(base),
            subfolder="unet",
            torch_dtype=dtype,
            local_files_only=True,
        )
        text_encoder_brushnet = CLIPTextModel.from_pretrained(
            str(base),
            subfolder="text_encoder",
            torch_dtype=dtype,
            local_files_only=True,
        )
        brushnet = BrushNetModel.from_unet(template_unet)
        pipe = StableDiffusionPowerPaintBrushNetPipeline.from_pretrained(
            str(base),
            brushnet=brushnet,
            text_encoder_brushnet=text_encoder_brushnet,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            safety_checker=None,
            local_files_only=True,
        )
        pipe.unet = UNet2DConditionModel.from_pretrained(
            str(base),
            subfolder="unet",
            torch_dtype=dtype,
            local_files_only=True,
        )
        pipe.tokenizer = TokenizerWrapper(
            from_pretrained=str(base),
            subfolder="tokenizer",
            revision=None,
            torch_type=dtype,
            local_files_only=True,
        )
        add_tokens(
            tokenizer=pipe.tokenizer,
            text_encoder=pipe.text_encoder_brushnet,
            placeholder_tokens=["P_ctxt", "P_shape", "P_obj"],
            initialize_tokens=["a", "a", "a"],
            num_vectors_per_token=10,
        )
        load_model(pipe.brushnet, str(brushnet_path / "diffusion_pytorch_model.safetensors"))
        brushnet_text_state = torch.load(
            brushnet_path / "pytorch_model.bin",
            map_location="cpu",
        )
        pipe.text_encoder_brushnet.load_state_dict(brushnet_text_state, strict=False)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        if device.startswith("cuda"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)
        self.pipe = pipe

    def _seed(self, value: int) -> None:
        torch = self.torch
        torch.manual_seed(value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(value)
        np.random.seed(value)
        random.seed(value)

    def refine(self, payload: dict[str, object]) -> dict[str, object]:
        torch = self.torch
        input_path = Path(str(payload["input_image"]))
        mask_path = Path(str(payload["mask_image"]))
        output_path = Path(str(payload["output_image"]))
        image = Image.open(input_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB").resize(image.size, Image.Resampling.NEAREST)
        prompt = str(payload.get("prompt") or "")
        negative_prompt = str(payload.get("negative_prompt") or "")
        steps = int(payload.get("steps") or 30)
        guidance = float(payload.get("guidance") or 7.5)
        seed = int(payload.get("seed") or 42)
        self._seed(seed)

        # Edge refinement is context completion, not insertion of a new object.
        prompt_a = f"{prompt} P_ctxt"
        prompt_b = f"{prompt} P_ctxt"
        negative_a = f"{negative_prompt} P_obj"
        negative_b = f"{negative_prompt} P_obj"
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(generator_device).manual_seed(seed)
        with torch.inference_mode():
            result = self.pipe(
                promptA=prompt_a,
                promptB=prompt_b,
                promptU=prompt,
                tradoff=1.0,
                tradoff_nag=1.0,
                image=image,
                mask=mask,
                num_inference_steps=steps,
                generator=generator,
                brushnet_conditioning_scale=1.0,
                negative_promptA=negative_a,
                negative_promptB=negative_b,
                negative_promptU=negative_prompt,
                guidance_scale=guidance,
                width=image.width,
                height=image.height,
            ).images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(output_path)
        return {"status": "ok", "output_image": str(output_path), "seed": seed}


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        with redirect_stdout(sys.stderr):
            controller = Controller(args.repo, args.checkpoint, args.device)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "phase": "load",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            ),
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
        return 1

    print(json.dumps({"status": "ready"}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if request.get("command") == "shutdown":
                print(json.dumps({"status": "stopped"}), flush=True)
                break
            with redirect_stdout(sys.stderr):
                response = controller.refine(request)
        except Exception as exc:
            response = {
                "status": "error",
                "phase": "request",
                "error": f"{type(exc).__name__}: {exc}",
            }
            traceback.print_exc(file=sys.stderr)
        print(json.dumps(response), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
