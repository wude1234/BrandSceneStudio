#!/usr/bin/env python3
"""Run the local FLUX.1-dev reproduction smoke command."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local FLUX reproduction smoke test")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument("--prompt", default="a clean product photo of a ceramic mug on a wooden desk, soft morning light")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=2.5)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/flux_smoke")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    gpu_id = config.gpu_id if args.gpu is None else args.gpu
    env = os.environ.copy()
    env["PYTHONPATH"] = str(config.local_flux_repo / "src")
    env["HF_HUB_CACHE"] = str(config.hf_hub_cache)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    cmd = [
        str(config.local_flux_python),
        "-m",
        "flux",
        "t2i",
        "--name",
        "flux-dev",
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--num_steps",
        str(args.steps),
        "--guidance",
        str(args.guidance),
        "--seed",
        "42",
        "--prompt",
        args.prompt,
        "--device",
        f"cuda:{gpu_id}",
        "--offload",
        "True",
        "--output_dir",
        args.output_dir,
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(config.local_flux_repo), env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
