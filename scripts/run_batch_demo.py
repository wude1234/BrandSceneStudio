#!/usr/bin/env python3
"""Run a BrandScene Studio batch demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config
from brandscene.pipeline import BrandScenePipeline
from brandscene.schemas import PipelineInput, coerce_style, to_jsonable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BrandScene Studio batch demo")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument("--product-name", default="ceramic mug")
    parser.add_argument("--product-image", default=None)
    parser.add_argument(
        "--campaign-prompt",
        default="warm morning lifestyle campaign with clean composition and premium product focus",
    )
    parser.add_argument("--num-scenes", type=int, default=4)
    parser.add_argument("--style", default="lifestyle", choices=["premium", "lifestyle", "minimal", "outdoor"])
    parser.add_argument("--dry-run", action="store_true", help="Plan and record artifacts without product fusion")
    parser.add_argument(
        "--background-backend",
        choices=["mock", "local_flux"],
        default=None,
        help="Override configured background backend",
    )
    parser.add_argument(
        "--layout-backend",
        choices=["heuristic", "openai"],
        default=None,
        help="Override configured layout backend",
    )
    parser.add_argument(
        "--fusion-backend",
        choices=["composite", "harmonize", "openai_edit", "fill_refine"],
        default=None,
        help="Override configured fusion backend",
    )
    parser.add_argument("--fusion-refine-backend", choices=["none", "powerpaint"], default=None)
    parser.add_argument("--fusion-refine-policy", choices=["never", "on_fail", "always"], default=None)
    parser.add_argument("--enable-fusion-qa", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fusion-retry-max-attempts", type=int, default=None)
    parser.add_argument("--agent-mode", choices=["linear", "graph"], default=None)
    parser.add_argument("--qa-backend", choices=["heuristic", "vlm", "hybrid"], default=None)
    parser.add_argument("--enable-vlm-qa", action="store_true")
    parser.add_argument("--max-retry-per-stage", type=int, default=None)
    parser.add_argument("--flux-steps", type=int, default=None, help="Override local FLUX inference steps")
    parser.add_argument("--flux-size", type=int, default=None, help="Override local FLUX square size")
    parser.add_argument("--flux-execution-mode", choices=["subprocess", "persistent"], default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.background_backend:
        config.background_backend = args.background_backend
    if args.layout_backend:
        config.layout_backend = args.layout_backend
    if args.agent_mode:
        config.agent_mode = args.agent_mode
    if args.qa_backend:
        config.qa_backend = args.qa_backend
    if args.enable_vlm_qa and config.qa_backend == "heuristic":
        config.qa_backend = "hybrid"
    if args.fusion_backend:
        config.fusion_backend = args.fusion_backend
    if args.fusion_refine_backend:
        config.fusion_refine_backend = args.fusion_refine_backend
    if args.fusion_refine_policy:
        config.fusion_refine_policy = args.fusion_refine_policy
    if args.enable_fusion_qa is not None:
        config.enable_fusion_qa = args.enable_fusion_qa
    if args.fusion_retry_max_attempts is not None:
        config.fusion_retry_max_attempts = args.fusion_retry_max_attempts
    if args.max_retry_per_stage is not None:
        config.max_retry_per_stage = args.max_retry_per_stage
    if args.flux_steps is not None:
        config.flux_steps = args.flux_steps
    if args.flux_size is not None:
        config.flux_width = args.flux_size
        config.flux_height = args.flux_size
    if args.flux_execution_mode is not None:
        config.flux_execution_mode = args.flux_execution_mode
    request = PipelineInput(
        product_name=args.product_name,
        product_image=args.product_image,
        campaign_prompt=args.campaign_prompt,
        num_scenes=args.num_scenes,
        style=coerce_style(args.style),
    )
    output = BrandScenePipeline(config).run(request, dry_run=args.dry_run)
    print(json.dumps(to_jsonable(output), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
