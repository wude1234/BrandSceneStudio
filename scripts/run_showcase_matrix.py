#!/usr/bin/env python3
"""Run a product x style BrandScene showcase matrix."""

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
from brandscene.showcase_catalog import (
    AD_CATEGORIES,
    STYLES,
    ad_category_ids,
    compose_campaign,
    compose_scene_hint,
    load_products,
    product_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BrandScene product x style showcase matrix")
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
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--flux-steps", type=int, default=None)
    parser.add_argument("--flux-size", type=int, default=None)
    parser.add_argument("--flux-offload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--flux-execution-mode",
        choices=["subprocess", "persistent"],
        default=None,
        help="Use persistent to load FLUX once and reuse it across all selected cases.",
    )
    parser.add_argument("--product-id", default="all", help="Product id from the loaded product pool, or all")
    parser.add_argument(
        "--product-manifest",
        type=Path,
        default=None,
        help="JSON/YAML product manifest. Supports a top-level list or {'products': [...]}",
    )
    parser.add_argument(
        "--product-dir",
        type=Path,
        default=None,
        help="Directory of product images. File stems become product ids/names.",
    )
    parser.add_argument(
        "--custom-product-image",
        type=Path,
        default=None,
        help="Single product image path for one-off runs.",
    )
    parser.add_argument("--custom-product-name", default=None, help="Name for --custom-product-image")
    parser.add_argument(
        "--custom-campaign-prompt",
        default=None,
        help="Selling point used for custom/product-dir entries when no manifest prompt is provided.",
    )
    parser.add_argument(
        "--include-builtin-products",
        action="store_true",
        help="Also include the four built-in PosterMaker smoke-test products when external products are provided.",
    )
    parser.add_argument("--style", choices=STYLES + ["all"], default="all")
    parser.add_argument(
        "--ad-category",
        choices=ad_category_ids() + ["base", "all"],
        default="base",
        help="Advertising category dimension. base keeps the original campaign prompt.",
    )
    parser.add_argument(
        "--ad-categories",
        default=None,
        help="Comma-separated category ids for one persistent run, e.g. clean_studio,daily_lifestyle,gift,social_media.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N selected cases")
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional extra path to save this matrix summary without relying on showcase_matrix_latest.json.",
    )
    return parser.parse_args()


def _load_product_pool(args: argparse.Namespace) -> list[dict[str, object]]:
    external_source_used = bool(args.product_manifest or args.product_dir or args.custom_product_image)
    include_builtin = args.include_builtin_products or not external_source_used
    products = load_products(
        manifest=args.product_manifest,
        product_dir=args.product_dir,
        custom_product_image=args.custom_product_image,
        custom_product_name=args.custom_product_name,
        custom_campaign_prompt=args.custom_campaign_prompt,
        include_builtin=include_builtin,
    )
    if not products:
        raise SystemExit("No products loaded. Provide --product-manifest, --product-dir, or --custom-product-image.")
    return products


def _selected_cases(args: argparse.Namespace) -> list[dict[str, object]]:
    product_pool = _load_product_pool(args)
    if args.product_id == "all":
        products = product_pool
    else:
        products = [item for item in product_pool if item["id"] == args.product_id]
        if not products:
            available = ", ".join(product_ids(product_pool))
            raise SystemExit(f"Unknown --product-id '{args.product_id}'. Available product ids: {available}")
    styles = STYLES if args.style == "all" else [args.style]
    categories: list[dict[str, str] | None]
    if args.ad_categories:
        category_by_id = {item["id"]: item for item in AD_CATEGORIES}
        requested = [item.strip() for item in str(args.ad_categories).split(",") if item.strip()]
        if not requested:
            raise SystemExit("--ad-categories was provided but no category ids were parsed")
        if "all" in requested:
            categories = AD_CATEGORIES
        else:
            categories = []
            for category_id in requested:
                if category_id == "base":
                    categories.append(None)
                elif category_id in category_by_id:
                    categories.append(category_by_id[category_id])
                else:
                    available = ", ".join(["base", *ad_category_ids(), "all"])
                    raise SystemExit(f"Unknown ad category '{category_id}'. Available categories: {available}")
    elif args.ad_category == "base":
        categories = [None]
    elif args.ad_category == "all":
        categories = AD_CATEGORIES
    else:
        categories = [item for item in AD_CATEGORIES if item["id"] == args.ad_category]
    cases = []
    for product in products:
        for category in categories:
            for style in styles:
                category_id = "base" if category is None else category["id"]
                case_id = f"{product['id']}_{category_id}_{style}"
                if category is None:
                    case_id = f"{product['id']}_{style}"
                cases.append({**product, "ad_category": category, "style": style, "case_id": case_id})
    if args.limit is not None:
        return cases[: max(0, args.limit)]
    return cases


def _config_for(args: argparse.Namespace):
    config = load_config(args.config)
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
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
    if args.flux_steps is not None:
        config.flux_steps = args.flux_steps
    if args.flux_size is not None:
        config.flux_width = args.flux_size
        config.flux_height = args.flux_size
    if args.flux_offload is not None:
        config.flux_offload = args.flux_offload
    if args.flux_execution_mode is not None:
        config.flux_execution_mode = args.flux_execution_mode
    return config


def main() -> int:
    args = parse_args()
    cases = _selected_cases(args)
    config = _config_for(args)
    pipeline = BrandScenePipeline(config)
    outputs = []
    for case in cases:
        request = PipelineInput(
            product_name=str(case["product_name"]),
            product_image=str(case["product_image"]) if case.get("product_image") else None,
            campaign_prompt=compose_campaign(str(case["campaign_prompt"]), case.get("ad_category")),
            num_scenes=1,
            style=str(case["style"]),
            scene_hint=compose_scene_hint(case, case.get("ad_category")),
            placement_mode=str(case.get("placement_mode", "supported")),
            product_category=str(case.get("category", "unknown")),
        )
        output = pipeline.run(request)
        row = {
            "case_id": case["case_id"],
            "product_id": case["id"],
            "product_source": case.get("source", "unknown"),
            "style": case["style"],
            "ad_category": (case.get("ad_category") or {}).get("id", "base"),
            "output": output,
        }
        outputs.append(row)
        print(json.dumps(to_jsonable(row), ensure_ascii=False, indent=2))

    summary = {
        "background_backend": args.background_backend,
        "agent_mode": config.agent_mode,
        "qa_backend": config.qa_backend,
        "fusion_backend": config.fusion_backend,
        "fusion_refine_backend": config.fusion_refine_backend,
        "fusion_refine_policy": config.fusion_refine_policy,
        "enable_fusion_qa": config.enable_fusion_qa,
        "flux_execution_mode": config.flux_execution_mode,
        "flux_steps": config.flux_steps,
        "flux_size": [config.flux_width, config.flux_height],
        "flux_offload": config.flux_offload,
        "ad_category": args.ad_category,
        "ad_categories": args.ad_categories,
        "product_source": {
            "manifest": str(args.product_manifest) if args.product_manifest else None,
            "product_dir": str(args.product_dir) if args.product_dir else None,
            "custom_product_image": str(args.custom_product_image) if args.custom_product_image else None,
            "include_builtin_products": args.include_builtin_products,
        },
        "case_count": len(outputs),
        "success_count": len(outputs),
        "failed_count": 0,
        "cases": outputs,
    }
    summary_path = config.output_root / "showcase_matrix_latest.json"
    summary_path.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    if args.summary_output is not None:
        extra_path = args.summary_output if args.summary_output.is_absolute() else ROOT / args.summary_output
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"showcase_matrix_summary": str(summary_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
