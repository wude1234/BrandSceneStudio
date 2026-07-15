#!/usr/bin/env python3
"""Check local BrandScene/FLUX environment readiness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check BrandScene Studio environment")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = {
        "local_flux_repo": str(config.local_flux_repo),
        "local_flux_python": str(config.local_flux_python),
        "hf_hub_cache": str(config.hf_hub_cache),
        "flux_checkpoint": str(config.local_flux_repo / "checkpoints" / "black-forest-labs_FLUX.1-dev" / "flux1-dev.safetensors"),
        "ae_checkpoint": str(config.local_flux_repo / "checkpoints" / "black-forest-labs_FLUX.1-dev" / "ae.safetensors"),
        "exists": {},
        "torch": {},
    }
    for key in ("local_flux_repo", "local_flux_python", "hf_hub_cache", "flux_checkpoint", "ae_checkpoint"):
        report["exists"][key] = Path(report[key]).exists()

    try:
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "cuda_version": torch.version.cuda,
        }
    except Exception as exc:
        report["torch"] = {"error": str(exc)}

    report["env"] = {
        "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
        "HF_HOME": os.environ.get("HF_HOME"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
