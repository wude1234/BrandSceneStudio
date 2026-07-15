#!/usr/bin/env python3
"""Select a balanced subset from a larger BrandScene product manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select a balanced product subset")
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--copy-images-to", type=Path, default=None, help="Optional directory for selected image copies")
    parser.add_argument("--balance-key", default="category")
    parser.add_argument("--include-ids", default="", help="Comma-separated product ids to keep before balanced selection.")
    parser.add_argument("--exclude-ids", default="", help="Comma-separated product ids to drop before balanced selection.")
    return parser.parse_args()


def _load_products(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    products = payload.get("products", payload) if isinstance(payload, dict) else payload
    if not isinstance(products, list):
        raise ValueError(f"manifest does not contain a product list: {path}")
    return [item for item in products if isinstance(item, dict)]


def _balanced_select(products: list[dict[str, Any]], *, count: int, key: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for product in products:
        bucket_key = str(product.get(key) or product.get("category") or "UNKNOWN")
        buckets[bucket_key].append(product)
    ordered_keys = [item_key for item_key, _ in Counter({bucket_key: len(items) for bucket_key, items in buckets.items()}).most_common()]
    selected: list[dict[str, Any]] = []
    while len(selected) < count and ordered_keys:
        next_keys = []
        for item_key in ordered_keys:
            bucket = buckets[item_key]
            if bucket:
                selected.append(bucket.pop(0))
                if len(selected) >= count:
                    break
            if bucket:
                next_keys.append(item_key)
        ordered_keys = next_keys
    return selected


def _parse_ids(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> int:
    args = parse_args()
    products = _load_products(args.input_manifest)
    include_ids = _parse_ids(args.include_ids)
    exclude_ids = _parse_ids(args.exclude_ids)
    if include_ids:
        products = [product for product in products if str(product.get("id") or "") in include_ids]
    if exclude_ids:
        products = [product for product in products if str(product.get("id") or "") not in exclude_ids]
    products = _balanced_select(products, count=max(1, args.count), key=args.balance_key)
    if args.copy_images_to is not None:
        image_dir = args.copy_images_to.expanduser().resolve()
        image_dir.mkdir(parents=True, exist_ok=True)
        for product in products:
            src = Path(str(product.get("product_image", ""))).expanduser()
            if not src.exists():
                continue
            dst = image_dir / src.name
            shutil.copyfile(src, dst)
            product["product_image"] = str(dst)
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps({"products": products}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "input": str(args.input_manifest),
                "output": str(args.output_manifest),
                "selected": len(products),
                "categories": Counter(str(product.get("category") or "UNKNOWN") for product in products),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if products else 1


if __name__ == "__main__":
    raise SystemExit(main())
