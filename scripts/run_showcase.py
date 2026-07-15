#!/usr/bin/env python3
"""Run fixed BrandScene Studio showcase presets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config
from brandscene.pipeline import BrandScenePipeline
from brandscene.schemas import PipelineInput, to_jsonable
from brandscene.showcase_catalog import POSTERMAKER_PRODUCTS


PRESETS = [
    {
        "id": "skincare_premium",
        "product_name": "贵妇面霜",
        "product_image": POSTERMAKER_PRODUCTS / "571507774301.png",
        "campaign_prompt": "护肤美颜 99.9%纯度玻色因",
        "style": "premium",
    },
    {
        "id": "baby_formula_lifestyle",
        "product_name": "高端奶粉",
        "product_image": POSTERMAKER_PRODUCTS / "652158680541.png",
        "campaign_prompt": "安心营养 温柔守护成长",
        "style": "lifestyle",
    },
    {
        "id": "phone_case_outdoor",
        "product_name": "联名手机壳",
        "product_image": POSTERMAKER_PRODUCTS / "749870344644.png",
        "campaign_prompt": "潮流出街 个性随行",
        "style": "outdoor",
    },
    {
        "id": "luxury_compact_premium",
        "product_name": "高定气垫",
        "product_image": POSTERMAKER_PRODUCTS / "809702153676.png",
        "campaign_prompt": "轻奢妆感 随身补光",
        "style": "premium",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BrandScene Studio showcase presets")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument("--background-backend", choices=["mock", "local_flux"], default="mock")
    parser.add_argument("--layout-backend", choices=["heuristic", "openai"], default=None)
    parser.add_argument("--agent-mode", choices=["linear", "graph"], default=None)
    parser.add_argument("--qa-backend", choices=["heuristic", "vlm", "hybrid"], default=None)
    parser.add_argument("--fusion-backend", choices=["composite", "harmonize", "openai_edit", "fill_refine"], default=None)
    parser.add_argument("--fusion-refine-backend", choices=["none", "powerpaint"], default=None)
    parser.add_argument("--fusion-refine-policy", choices=["never", "on_fail", "always"], default=None)
    parser.add_argument("--enable-fusion-qa", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fusion-retry-max-attempts", type=int, default=None)
    parser.add_argument("--enable-vlm-qa", action="store_true")
    parser.add_argument("--max-retry-per-stage", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None, help="Override configured GPU id")
    parser.add_argument("--num-scenes", type=int, default=1)
    parser.add_argument("--flux-steps", type=int, default=None)
    parser.add_argument("--flux-size", type=int, default=None)
    parser.add_argument("--flux-offload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--flux-execution-mode", choices=["subprocess", "persistent"], default=None)
    parser.add_argument(
        "--preset",
        choices=[item["id"] for item in PRESETS] + ["all"],
        default="all",
        help="Run one preset or all presets",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = PRESETS if args.preset == "all" else [item for item in PRESETS if item["id"] == args.preset]
    outputs = []
    config = load_config(args.config)
    config.background_backend = args.background_backend
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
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
    if args.flux_offload is not None:
        config.flux_offload = args.flux_offload
    if args.flux_execution_mode is not None:
        config.flux_execution_mode = args.flux_execution_mode
    pipeline = BrandScenePipeline(config)
    for preset in selected:
        request = PipelineInput(
            product_name=preset["product_name"],
            product_image=str(preset["product_image"]),
            campaign_prompt=preset["campaign_prompt"],
            num_scenes=args.num_scenes,
            style=preset["style"],
        )
        output = pipeline.run(request)
        outputs.append({"preset": preset["id"], "output": output})
        print(json.dumps({"preset": preset["id"], "output": to_jsonable(output)}, indent=2, ensure_ascii=False))

    summary_path = config.output_root / "showcase_latest.json"
    summary_path.write_text(json.dumps(to_jsonable(outputs), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"showcase_summary": str(summary_path)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
