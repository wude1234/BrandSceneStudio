"""Reusable product and advertising category presets for showcases.

The built-in PosterMaker products are only smoke-test assets. Real showcase
runs should be able to load arbitrary product images from a manifest, a
directory, or a single custom product image without changing code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


POSTERMAKER_PRODUCTS = Path(
    os.environ.get("POSTERMAKER_PRODUCTS", "examples/products/postermaker")
)


PRODUCTS = [
    {
        "id": "skincare",
        "category": "beauty",
        "product_name": "贵妇面霜",
        "product_image": POSTERMAKER_PRODUCTS / "571507774301.png",
        "campaign_prompt": "护肤美颜 99.9%纯度玻色因",
    },
    {
        "id": "baby_formula",
        "category": "mother_baby",
        "product_name": "高端奶粉",
        "product_image": POSTERMAKER_PRODUCTS / "652158680541.png",
        "campaign_prompt": "安心营养 温柔守护成长",
    },
    {
        "id": "phone_case",
        "category": "electronics",
        "product_name": "联名手机壳",
        "product_image": POSTERMAKER_PRODUCTS / "749870344644.png",
        "campaign_prompt": "潮流出街 个性随行",
    },
    {
        "id": "luxury_compact",
        "category": "beauty",
        "product_name": "高定气垫",
        "product_image": POSTERMAKER_PRODUCTS / "809702153676.png",
        "campaign_prompt": "轻奢妆感 随身补光",
    },
]


AD_CATEGORIES = [
    {
        "id": "brand_launch",
        "name": "新品发布",
        "campaign_suffix": "新品发布 高级首发",
        "scene_hint": "hero launch campaign, clean premium advertising set, strong negative space",
    },
    {
        "id": "gift",
        "name": "礼赠节日",
        "campaign_suffix": "礼赠心意 精致呈现",
        "scene_hint": "gift campaign set, tasteful wrapping details, elegant seasonal atmosphere",
    },
    {
        "id": "daily_lifestyle",
        "name": "日常生活方式",
        "campaign_suffix": "日常灵感 自然融入",
        "scene_hint": "realistic lifestyle advertising scene, warm home details, usable clean foreground",
    },
    {
        "id": "social_media",
        "name": "社媒种草",
        "campaign_suffix": "镜头感出片 一眼种草",
        "scene_hint": "minimal social feed product ad, clean studio composition, plain background, no lifestyle props, no decorative objects",
    },
    {
        "id": "outdoor_travel",
        "name": "户外出行",
        "campaign_suffix": "轻松出行 自在随行",
        "scene_hint": "outdoor travel advertising set, natural light, uncluttered hero product area",
    },
    {
        "id": "clean_studio",
        "name": "电商白底",
        "campaign_suffix": "清爽呈现 重点突出",
        "scene_hint": "clean ecommerce studio setup, minimal plain surface, no props, high product focus",
    },
    {
        "id": "festival",
        "name": "节日促销",
        "campaign_suffix": "限时礼遇 焕新好价",
        "scene_hint": "festival sale campaign set, refined decorative hints, no text, no logos",
    },
    {
        "id": "premium_editorial",
        "name": "高端杂志",
        "campaign_suffix": "质感大片 高级表达",
        "scene_hint": "premium editorial product photography, cinematic soft light, restrained materials, uncluttered set",
    },
]


STYLES = ["premium", "lifestyle", "minimal", "outdoor"]
PRODUCT_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _as_path(value: str | Path, *, base_dir: Path | None = None) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def _product_id(value: str, fallback: str = "product") -> str:
    raw = "_".join(str(value).strip().split()).lower()
    cleaned = "".join(char if (char.isalnum() or char in {"_", "-"}) else "_" for char in raw)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or fallback


def _default_name_from_path(path: Path) -> str:
    return " ".join(path.stem.replace("_", " ").replace("-", " ").split()) or path.stem


def _normalize_product(
    item: dict[str, Any],
    *,
    source: str,
    base_dir: Path | None = None,
    default_campaign_prompt: str | None = None,
) -> dict[str, Any]:
    image_value = item.get("product_image") or item.get("image") or item.get("image_path")
    image_path = _as_path(image_value, base_dir=base_dir) if image_value else None
    if image_path is not None and not image_path.exists():
        raise FileNotFoundError(f"product image does not exist: {image_path}")

    fallback_name = _default_name_from_path(image_path) if image_path is not None else "Product"
    product_name = str(item.get("product_name") or item.get("name") or fallback_name).strip() or fallback_name
    product_id = _product_id(str(item.get("id") or product_name or fallback_name))
    campaign_prompt = str(
        item.get("campaign_prompt")
        or item.get("selling_point")
        or item.get("description")
        or default_campaign_prompt
        or "清晰呈现 重点突出"
    ).strip()
    normalized: dict[str, Any] = {
        "id": product_id,
        "category": str(item.get("category") or "custom"),
        "product_name": product_name,
        "campaign_prompt": campaign_prompt,
        "source": source,
    }
    if image_path is not None:
        normalized["product_image"] = image_path
    if item.get("scene_hint"):
        normalized["scene_hint"] = str(item["scene_hint"]).strip()
    if item.get("placement_mode") in {"supported", "floating"}:
        normalized["placement_mode"] = str(item["placement_mode"])
    return normalized


def _dedupe_ids(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    deduped = []
    for product in products:
        product = dict(product)
        base_id = _product_id(str(product.get("id", "product")))
        counts[base_id] = counts.get(base_id, 0) + 1
        product["id"] = base_id if counts[base_id] == 1 else f"{base_id}_{counts[base_id]}"
        deduped.append(product)
    return deduped


def _load_manifest_products(path: Path) -> list[dict[str, Any]]:
    manifest_path = _as_path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"product manifest does not exist: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(text) or {}
    else:
        payload = json.loads(text)
    raw_products = payload.get("products", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_products, list):
        raise ValueError("product manifest must be a list or an object with a products list")
    return [
        _normalize_product(item, source="manifest", base_dir=manifest_path.parent)
        for item in raw_products
        if isinstance(item, dict)
    ]


def _load_directory_products(path: Path, *, default_campaign_prompt: str | None = None) -> list[dict[str, Any]]:
    product_dir = _as_path(path)
    if not product_dir.exists() or not product_dir.is_dir():
        raise FileNotFoundError(f"product directory does not exist: {product_dir}")
    products = []
    for image_path in sorted(product_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in PRODUCT_IMAGE_EXTENSIONS:
            continue
        name = _default_name_from_path(image_path)
        products.append(
            _normalize_product(
                {
                    "id": image_path.stem,
                    "product_name": name,
                    "product_image": image_path,
                },
                source="directory",
                default_campaign_prompt=default_campaign_prompt,
            )
        )
    if not products:
        raise ValueError(f"no product images found in directory: {product_dir}")
    return products


def load_products(
    *,
    manifest: str | Path | None = None,
    product_dir: str | Path | None = None,
    custom_product_image: str | Path | None = None,
    custom_product_name: str | None = None,
    custom_campaign_prompt: str | None = None,
    include_builtin: bool = True,
) -> list[dict[str, Any]]:
    products: list[dict[str, Any]] = []
    if include_builtin:
        products.extend({**item, "source": "builtin"} for item in PRODUCTS)
    if manifest:
        products.extend(_load_manifest_products(Path(manifest)))
    if product_dir:
        products.extend(_load_directory_products(Path(product_dir), default_campaign_prompt=custom_campaign_prompt))
    if custom_product_image:
        image_path = _as_path(custom_product_image)
        products.append(
            _normalize_product(
                {
                    "id": image_path.stem,
                    "product_name": custom_product_name or _default_name_from_path(image_path),
                    "product_image": image_path,
                    "campaign_prompt": custom_campaign_prompt,
                },
                source="custom",
            )
        )
    return _dedupe_ids(products)


def product_ids(products: list[dict[str, Any]] | None = None) -> list[str]:
    source = PRODUCTS if products is None else products
    return [str(item["id"]) for item in source]


def ad_category_ids() -> list[str]:
    return [item["id"] for item in AD_CATEGORIES]


def compose_campaign(base: str, category: dict[str, str] | None) -> str:
    if not category:
        return base
    suffix = category.get("campaign_suffix", "").strip()
    return f"{base} {suffix}".strip() if suffix else base


def compose_scene_hint(product: dict[str, Any], category: dict[str, str] | None) -> str | None:
    hints = []
    if product.get("scene_hint"):
        hints.append(str(product["scene_hint"]).strip())
    if category and category.get("scene_hint"):
        hints.append(str(category["scene_hint"]).strip())
    return ", ".join(hint for hint in hints if hint) or None
