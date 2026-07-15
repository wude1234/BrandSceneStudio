#!/usr/bin/env python3
"""Build remaining product manifests from completed BrandScene artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.showcase_catalog import AD_CATEGORIES, load_products


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a manifest of products not completed for an ad category")
    parser.add_argument("--product-manifest", type=Path, required=True, help="Original full product manifest")
    parser.add_argument("--ad-category", required=True, help="Category id, e.g. gift")
    parser.add_argument("--runs-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _category(category_id: str) -> dict[str, str]:
    for item in AD_CATEGORIES:
        if item["id"] == category_id:
            return item
    available = ", ".join(item["id"] for item in AD_CATEGORIES)
    raise SystemExit(f"Unknown ad category '{category_id}'. Available: {available}")


def _completed_product_images(runs_root: Path, expected_suffix: str) -> set[str]:
    completed: set[str] = set()
    for input_path in runs_root.glob("202*/input.json"):
        run_dir = input_path.parent
        scene_dir = run_dir / "scenes" / "scene_001"
        required = [
            scene_dir / "final_poster.png",
            scene_dir / "quality_report.json",
            scene_dir / "flux_raw" / "flux_command.json",
            run_dir / "output.json",
        ]
        if not all(path.exists() and path.stat().st_size > 0 for path in required):
            continue
        try:
            payload = _load_json(input_path)
        except Exception:
            continue
        campaign_prompt = str(payload.get("campaign_prompt") or "")
        if expected_suffix not in campaign_prompt:
            continue
        product_image = payload.get("product_image")
        if product_image:
            completed.add(str(Path(str(product_image)).resolve()))
    return completed


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    args = parse_args()
    category = _category(args.ad_category)
    expected_suffix = category.get("campaign_suffix", "").strip()
    products = load_products(manifest=args.product_manifest, include_builtin=False)
    completed_images = _completed_product_images(args.runs_root, expected_suffix)

    remaining = []
    for product in products:
        image = product.get("product_image")
        image_key = str(Path(str(image)).resolve()) if image else ""
        if image_key and image_key in completed_images:
            continue
        remaining.append(_jsonable(product))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"products": remaining}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ad_category": args.ad_category,
                "total_products": len(products),
                "completed": len(products) - len(remaining),
                "remaining": len(remaining),
                "output": str(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
