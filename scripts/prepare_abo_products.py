#!/usr/bin/env python3
"""Prepare ABO product images and transparent cutouts for BrandScene.

The default segmentation backend is a lightweight OpenCV cutout tuned for
catalog/product images on white or light backgrounds. A SAM/SAM2 backend can be
added behind the same output contract when checkpoints are available.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ABO_BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com"
DEFAULT_METADATA_URL = f"{ABO_BASE_URL}/images/metadata/images.csv.gz"
DEFAULT_LISTINGS_URL = f"{ABO_BASE_URL}/listings/metadata/listings_0.json.gz"
DEFAULT_GROUNDED_SAM2_ROOT = Path(
    os.environ.get("GROUNDED_SAM2_ROOT", "third_party/Grounded-SAM-2")
)
DEFAULT_SAM2_CHECKPOINT = DEFAULT_GROUNDED_SAM2_ROOT / "checkpoints" / "sam2.1_hiera_large.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ABO products and build cutout manifest")
    parser.add_argument("--count", type=int, default=50, help="Number of product images to prepare")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "examples" / "products" / "abo_50",
        help="Output root containing raw, cutouts, metadata, and manifest files",
    )
    parser.add_argument("--metadata-url", default=DEFAULT_METADATA_URL)
    parser.add_argument("--metadata-path", type=Path, default=None, help="Use an existing images.csv.gz")
    parser.add_argument("--listings-url", default=DEFAULT_LISTINGS_URL)
    parser.add_argument("--listings-path", type=Path, default=None, help="Use ABO listings_*.json.gz for title/category filtering")
    parser.add_argument(
        "--prefer-ad-products",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer consumer products suitable for ad poster demos, using listings metadata when available.",
    )
    parser.add_argument(
        "--include-phone-cases",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow phone/electronic cases in the ad-product pool. Disabled by default because they dominate ABO.",
    )
    parser.add_argument(
        "--balance-product-types",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Round-robin selected products by product_type after scoring.",
    )
    parser.add_argument(
        "--max-images-per-listing",
        type=int,
        default=1,
        help="Maximum number of images kept from one ABO listing before cutout generation.",
    )
    parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=8,
        help="Select count*N candidates before downloads/cutouts so QA rejection can still fill the manifest.",
    )
    parser.add_argument(
        "--min-listing-score",
        type=int,
        default=8,
        help="Minimum listing score for listing-based ad-product filtering.",
    )
    parser.add_argument(
        "--min-cutout-mask-area",
        type=float,
        default=0.035,
        help="Reject cutouts whose foreground mask covers less than this source-image ratio.",
    )
    parser.add_argument(
        "--max-cutout-mask-area",
        type=float,
        default=0.86,
        help="Reject cutouts whose foreground mask covers more than this source-image ratio.",
    )
    parser.add_argument(
        "--min-cutout-short-side",
        type=int,
        default=64,
        help="Reject cutouts whose shorter cropped side is below this size in pixels.",
    )
    parser.add_argument(
        "--allowed-product-types",
        default="",
        help="Optional comma-separated product_type allowlist, applied after the default ad-product policy.",
    )
    parser.add_argument(
        "--excluded-product-types",
        default="",
        help="Optional comma-separated product_type denylist added to the default weak-product policy.",
    )
    parser.add_argument("--start-index", type=int, default=0, help="Skip the first N metadata rows")
    parser.add_argument("--min-size", type=int, default=320, help="Minimum short side in metadata when available")
    parser.add_argument("--backend", choices=["opencv", "sam2", "grounded_sam2"], default="opencv")
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_SAM2_CHECKPOINT)
    parser.add_argument("--sam2-config", default=None)
    parser.add_argument("--grounded-sam2-root", type=Path, default=DEFAULT_GROUNDED_SAM2_ROOT)
    parser.add_argument("--florence2-model-id", default="microsoft/Florence-2-large")
    parser.add_argument("--grounding-prompt", default="product", help="Open-vocabulary prompt for Florence-2")
    parser.add_argument("--campaign-prompt", default="清晰呈现 重点突出")
    parser.add_argument("--force", action="store_true", help="Redownload/rebuild existing files")
    parser.add_argument("--dry-run", action="store_true", help="Only print selected metadata rows")
    return parser.parse_args()


def _run_curl(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-L", "-o", str(output), url]
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"curl failed for {url}")


def ensure_metadata(args: argparse.Namespace, metadata_dir: Path) -> Path:
    if args.metadata_path:
        path = args.metadata_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    metadata_path = metadata_dir / "images.csv.gz"
    if args.force or not metadata_path.exists():
        print(f"Downloading ABO metadata: {args.metadata_url}", flush=True)
        _run_curl(args.metadata_url, metadata_path)
    return metadata_path


def ensure_listings(args: argparse.Namespace, metadata_dir: Path) -> Path | None:
    if args.listings_path:
        path = args.listings_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    if not args.prefer_ad_products:
        return None
    listings_path = metadata_dir / "listings_0.json.gz"
    if args.force or not listings_path.exists():
        print(f"Downloading ABO listings: {args.listings_url}", flush=True)
        _run_curl(args.listings_url, listings_path)
    return listings_path


def _localized_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("value") or item.get("text") or item.get("name") or ""
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return " ".join(parts)
    if isinstance(value, dict):
        return str(value.get("value") or value.get("text") or value.get("name") or "")
    return str(value)


STRONG_AD_PRODUCT_TYPES = {
    "BACKPACK",
    "BAG",
    "BEAUTY",
    "BOOT",
    "BRACELET",
    "COFFEE",
    "COSMETIC_CASE",
    "DRINKING_CUP",
    "EARRING",
    "EYEWEAR",
    "FINEEARRING",
    "FINENECKLACEBRACELETANKLET",
    "FINERING",
    "GROCERY",
    "HANDBAG",
    "HAT",
    "HEADPHONES",
    "JAR",
    "LUGGAGE",
    "NECKLACE",
    "NUTRITIONAL_SUPPLEMENT",
    "RING",
    "SANDAL",
    "SHOES",
    "SKIN_CLEANING_AGENT",
    "SKIN_MOISTURIZER",
    "SUITCASE",
    "TOY",
    "UMBRELLA",
    "VITAMIN",
    "WALLET",
    "WRITING_INSTRUMENT",
}


WEAK_PRODUCT_TYPES = {
    "ACCESSORY",
    "ACCESSORY_OR_PART_OR_SUPPLY",
    "AUTO_ACCESSORY",
    "BATTERY",
    "BISS",
    "CABINET",
    "CELLULAR_PHONE_CASE",
    "CHAIR",
    "CHARGING_ADAPTER",
    "CLOTHES_HANGER",
    "COMPUTER_COMPONENT",
    "ELECTRONIC_ADAPTER",
    "FLAT_SCREEN_DISPLAY_MOUNT",
    "FURNITURE",
    "FURNITURE_COVER",
    "HARDWARE",
    "HARDWARE_HANDLE",
    "HEADBOARD",
    "HOME_BED_AND_BATH",
    "INSTRUMENT_PARTS_AND_ACCESSORIES",
    "LAMP",
    "LIGHT_BULB",
    "LIGHT_FIXTURE",
    "MECHANICAL_COMPONENTS",
    "OFFICE_PRODUCTS",
    "OUTDOOR_LIVING",
    "PLUMBING_FIXTURE",
    "PORTABLE_ELECTRONIC_DEVICE_COVER",
    "RACK",
    "RUG",
    "SAFETY_SUPPLY",
    "SCREEN_PROTECTOR",
    "SHELF",
    "SOFA",
    "STOOL_SEATING",
    "STORAGE_BINDER",
    "STORAGE_HOOK",
    "TABLE",
    "TOOLS",
    "WALL_ART",
    "WIRELESS_ACCESSORY",
}


AD_TITLE_KEYWORDS = {
    "bag",
    "backpack",
    "bottle",
    "bowl",
    "bracelet",
    "candle",
    "cleanser",
    "coffee",
    "cream",
    "cup",
    "earring",
    "fragrance",
    "gift",
    "handbag",
    "headphone",
    "jar",
    "jewelry",
    "lipstick",
    "lotion",
    "makeup",
    "mug",
    "necklace",
    "perfume",
    "plate",
    "purse",
    "serum",
    "shampoo",
    "shoe",
    "sneaker",
    "speaker",
    "toy",
    "vase",
    "wallet",
    "watch",
}


WEAK_TITLE_KEYWORDS = {
    "adapter",
    "bracket",
    "bulb",
    "cable",
    "cover",
    "drawer slide",
    "filter",
    "fixture",
    "frame",
    "hardware",
    "holder",
    "lamp",
    "mount",
    "part",
    "phone case",
    "replacement",
    "screen protector",
    "screw",
    "spare",
    "stand",
    "sticker",
    "support",
    "swatch",
    "tool",
}


def _parse_type_list(value: str) -> set[str]:
    return {part.strip().upper() for part in value.split(",") if part.strip()}


def _listing_image_ids(record: dict[str, Any], *, max_images: int) -> list[tuple[str, str]]:
    ids: list[str] = []
    for key in ("main_image_id", "image_id"):
        value = record.get(key)
        if value:
            ids.append(str(value))
    for key in ("other_image_id", "other_image_ids", "image_ids", "images"):
        value = record.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    image_id = item.get("image_id") or item.get("id")
                    if image_id:
                        ids.append(str(image_id))
                elif item:
                    ids.append(str(item))
        elif value:
            ids.append(str(value))
    seen = set()
    unique = []
    for image_id in ids:
        if image_id not in seen:
            seen.add(image_id)
            unique.append(image_id)
    if max_images > 0:
        unique = unique[:max_images]
    return [(image_id, "main" if index == 0 else "other") for index, image_id in enumerate(unique)]


def _record_product_types(record: dict[str, Any]) -> list[str]:
    value = record.get("product_type") or record.get("item_type_keyword") or record.get("category")
    values = value if isinstance(value, list) else [value]
    types = []
    for item in values:
        if isinstance(item, dict):
            raw_type = item.get("value") or item.get("name") or item.get("text") or ""
        elif item:
            raw_type = str(item)
        else:
            raw_type = ""
        raw_type = str(raw_type).strip().upper()
        if raw_type:
            types.append(raw_type)
    return types


def _listing_score(
    record: dict[str, Any],
    *,
    include_phone_cases: bool,
    allowed_product_types: set[str],
    excluded_product_types: set[str],
) -> tuple[int, str, str]:
    title = _localized_text(record.get("item_name") or record.get("title") or record.get("product_name"))
    product_types = _record_product_types(record)
    product_type = product_types[0] if product_types else ""
    node_text = _localized_text(record.get("node"))
    keyword_text = _localized_text(record.get("item_keywords"))
    text = f"{title} {product_type} {node_text} {keyword_text}".lower()

    weak_product_types = set(WEAK_PRODUCT_TYPES) | excluded_product_types
    if include_phone_cases:
        weak_product_types.discard("CELLULAR_PHONE_CASE")
        weak_product_types.discard("PORTABLE_ELECTRONIC_DEVICE_COVER")

    positive = sum(1 for item_type in product_types if item_type in STRONG_AD_PRODUCT_TYPES) * 3
    negative = sum(1 for item_type in product_types if item_type in weak_product_types) * 4
    if allowed_product_types and not any(item_type in allowed_product_types for item_type in product_types):
        negative += 6
    positive += sum(1 for keyword in AD_TITLE_KEYWORDS if keyword in text)
    negative += sum(1 for keyword in WEAK_TITLE_KEYWORDS if keyword in text)
    if len(title.strip()) < 6:
        negative += 1
    score = positive * 4 - negative * 5
    return score, title, product_type


def load_listing_preferences(
    path: Path | None,
    *,
    include_phone_cases: bool,
    allowed_product_types: set[str],
    excluded_product_types: set[str],
    max_images_per_listing: int,
    min_listing_score: int,
) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    preferences: dict[str, dict[str, Any]] = {}
    type_counts: Counter[str] = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            score, title, product_type = _listing_score(
                record,
                include_phone_cases=include_phone_cases,
                allowed_product_types=allowed_product_types,
                excluded_product_types=excluded_product_types,
            )
            if score < min_listing_score:
                continue
            listing_id = record.get("item_id") or record.get("listing_id") or record.get("asin")
            for image_id, image_role in _listing_image_ids(record, max_images=max_images_per_listing):
                preferences[image_id] = {
                    "score": score,
                    "item_name": title,
                    "product_type": product_type,
                    "listing_id": listing_id,
                    "image_role": image_role,
                }
                type_counts[product_type or "UNKNOWN"] += 1
    if preferences:
        top_types = ", ".join(f"{item_type}:{count}" for item_type, count in type_counts.most_common(12))
        print(f"Loaded {len(preferences)} preferred ABO image ids from listings ({top_types})", flush=True)
    return preferences


def _candidate_image_url(row: dict[str, str]) -> str | None:
    for key in ("image_url", "url", "download_url", "main_image_url"):
        value = (row.get(key) or "").strip()
        if value.startswith("http"):
            return value
    for key in ("path", "image_path", "file_path", "relative_path"):
        value = (row.get(key) or "").strip().lstrip("/")
        if value:
            if value.startswith(("small/", "original/", "metadata/")):
                return f"{ABO_BASE_URL}/images/{value}"
            return f"{ABO_BASE_URL}/images/small/{value}"
    image_id = (row.get("image_id") or row.get("id") or "").strip()
    if image_id:
        if "." in image_id:
            return f"{ABO_BASE_URL}/images/small/{image_id}"
        return f"{ABO_BASE_URL}/images/small/{image_id}.jpg"
    return None


def _safe_id(value: str, index: int) -> str:
    value = value.strip() or f"abo_{index:04d}"
    value = Path(value).stem
    value = re.sub(r"[^0-9A-Za-z_-]+", "_", value).strip("_").lower()
    return value or f"abo_{index:04d}"


def _row_short_side(row: dict[str, str]) -> int | None:
    candidates = []
    for key in ("height", "width", "image_height", "image_width"):
        value = row.get(key)
        if value is None:
            continue
        try:
            candidates.append(int(float(value)))
        except ValueError:
            pass
    return min(candidates) if candidates else None


def iter_selected_rows(
    metadata_path: Path,
    *,
    count: int,
    start_index: int,
    min_size: int,
    listing_preferences: dict[str, dict[str, Any]] | None = None,
    balance_product_types: bool = True,
):
    rows = []
    with gzip.open(metadata_path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            if row_index < start_index:
                continue
            url = _candidate_image_url(row)
            if not url:
                continue
            short_side = _row_short_side(row)
            if short_side is not None and short_side < min_size:
                continue
            image_id = _safe_id(
                row.get("image_id") or row.get("id") or row.get("path") or row.get("image_path") or "",
                row_index,
            )
            original_image_id = row.get("image_id") or row.get("id") or image_id
            preference = (listing_preferences or {}).get(original_image_id) or (listing_preferences or {}).get(image_id)
            if listing_preferences is not None and not preference:
                continue
            merged_row = dict(row)
            if preference:
                merged_row.update(
                    {
                        "item_name": preference.get("item_name", ""),
                        "product_type": preference.get("product_type", ""),
                        "listing_score": str(preference.get("score", "")),
                        "listing_id": str(preference.get("listing_id", "")),
                    }
                )
            score = int(preference.get("score", 0)) if preference else 0
            rows.append((score, row_index, image_id, url, merged_row))
    rows.sort(key=lambda item: (-item[0], item[1]))
    if balance_product_types and listing_preferences:
        buckets: dict[str, list[tuple[int, int, str, str, dict[str, Any]]]] = defaultdict(list)
        for item in rows:
            row = item[4]
            product_type = str(row.get("product_type") or "UNKNOWN")
            buckets[product_type].append(item)
        ordered_types = [item_type for item_type, _count in Counter({key: len(value) for key, value in buckets.items()}).most_common()]
        balanced_rows = []
        while len(balanced_rows) < count and ordered_types:
            next_types = []
            for item_type in ordered_types:
                bucket = buckets[item_type]
                if bucket:
                    balanced_rows.append(bucket.pop(0))
                    if len(balanced_rows) >= count:
                        break
                if bucket:
                    next_types.append(item_type)
            ordered_types = next_types
        rows = balanced_rows
    else:
        rows = rows[:count]
    for score, row_index, image_id, url, row in rows:
        yield row_index, image_id, url, row


def download_image(url: str, output_path: Path, *, force: bool = False) -> bool:
    if output_path.exists() and not force:
        return True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, output_path)
    except Exception:
        return False
    try:
        Image.open(output_path).verify()
    except Exception:
        output_path.unlink(missing_ok=True)
        return False
    return True


def _largest_component(mask: np.ndarray) -> np.ndarray:
    import cv2

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    return (labels == largest).astype(np.uint8) * 255


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    import cv2

    height, width = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((height + 2, width + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)


def opencv_catalog_cutout(image_path: Path, output_path: Path) -> dict[str, Any]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to read image: {image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    border = max(4, min(width, height) // 18)
    border_pixels = np.concatenate(
        [
            rgb[:border, :, :].reshape(-1, 3),
            rgb[-border:, :, :].reshape(-1, 3),
            rgb[:, :border, :].reshape(-1, 3),
            rgb[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    color_distance = np.linalg.norm(rgb.astype(np.float32) - bg_color.reshape(1, 1, 3), axis=2)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    edges = cv2.Canny(gray, 40, 120)
    mask = ((color_distance > 24) | (saturation > 38) | (edges > 0)).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = _largest_component(mask)
    mask = _fill_holes(mask)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.0)
    _, mask = cv2.threshold(mask, 32, 255, cv2.THRESH_BINARY)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        mask = np.ones((height, width), dtype=np.uint8) * 255
        bbox = [0, 0, width, height]
    else:
        pad = max(8, min(width, height) // 35)
        left = max(0, int(xs.min()) - pad)
        top = max(0, int(ys.min()) - pad)
        right = min(width, int(xs.max()) + pad + 1)
        bottom = min(height, int(ys.max()) + pad + 1)
        bbox = [left, top, right - left, bottom - top]

    alpha = mask
    rgba = np.dstack([rgb, alpha])
    x, y, w, h = bbox
    cropped = rgba[y : y + h, x : x + w]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cropped, mode="RGBA").save(output_path)
    white_ratio = float((mask > 0).mean())
    return {
        "backend": "opencv_catalog_cutout",
        "bbox": bbox,
        "mask_area_ratio": round(white_ratio, 4),
        "source_size": [width, height],
        "cutout_size": [w, h],
    }


def _mask_bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    return [left, top, right - left, bottom - top]


def _save_cutout_from_mask(image_path: Path, output_path: Path, mask: np.ndarray, *, backend: str) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    rgb = np.asarray(image)
    height, width = mask.shape[:2]
    if (width, height) != image.size:
        mask_image = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").resize(image.size, Image.Resampling.NEAREST)
        mask = np.asarray(mask_image)
        height, width = mask.shape[:2]
    mask = (mask > 0).astype(np.uint8) * 255
    mask_image = Image.fromarray(mask, mode="L").filter(Image.Filter.GaussianBlur(0.6)) if False else Image.fromarray(mask, mode="L")
    mask = np.asarray(mask_image)
    bbox = _mask_bbox(mask)
    if bbox is None:
        bbox = [0, 0, image.width, image.height]
        mask = np.ones((image.height, image.width), dtype=np.uint8) * 255
    x, y, w, h = bbox
    pad = max(8, min(image.width, image.height) // 45)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(image.width, x + w + pad)
    y1 = min(image.height, y + h + pad)
    alpha = mask
    rgba = np.dstack([rgb, alpha])
    cropped = rgba[y0:y1, x0:x1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cropped, mode="RGBA").save(output_path)
    return {
        "backend": backend,
        "bbox": [x0, y0, x1 - x0, y1 - y0],
        "mask_area_ratio": round(float((mask > 0).mean()), 4),
        "source_size": [image.width, image.height],
        "cutout_size": [x1 - x0, y1 - y0],
    }


def _sam2_config_from_checkpoint(checkpoint: Path, explicit_config: str | None) -> str:
    if explicit_config:
        return explicit_config
    name = checkpoint.name.lower()
    if "sam2.1" in name:
        if "tiny" in name or "hiera_t" in name:
            return "configs/sam2.1/sam2.1_hiera_t.yaml"
        if "small" in name or "hiera_s" in name:
            return "configs/sam2.1/sam2.1_hiera_s.yaml"
        if "base_plus" in name or "hiera_b" in name:
            return "configs/sam2.1/sam2.1_hiera_b+.yaml"
        return "configs/sam2.1/sam2.1_hiera_l.yaml"
    if "tiny" in name or "hiera_t" in name:
        return "configs/sam2/sam2_hiera_t.yaml"
    if "small" in name or "hiera_s" in name:
        return "configs/sam2/sam2_hiera_s.yaml"
    if "base_plus" in name or "hiera_b" in name:
        return "configs/sam2/sam2_hiera_b+.yaml"
    return "configs/sam2/sam2_hiera_l.yaml"


_SAM2_MASK_GENERATOR: Any | None = None


def _get_sam2_mask_generator(args: argparse.Namespace):
    global _SAM2_MASK_GENERATOR
    if _SAM2_MASK_GENERATOR is not None:
        return _SAM2_MASK_GENERATOR
    if args.sam2_checkpoint is None:
        raise ValueError("--sam2-checkpoint is required for --backend sam2")
    checkpoint = args.sam2_checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    config = _sam2_config_from_checkpoint(checkpoint, args.sam2_config)
    model = build_sam2(config, str(checkpoint), device="cuda" if torch.cuda.is_available() else "cpu")
    _SAM2_MASK_GENERATOR = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=24,
        pred_iou_thresh=0.82,
        stability_score_thresh=0.86,
        min_mask_region_area=256,
    )
    return _SAM2_MASK_GENERATOR


def _ensure_grounded_sam2_path(args: argparse.Namespace) -> Path:
    root = args.grounded_sam2_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


_GROUNDED_SAM2_STATE: dict[str, Any] | None = None


def _get_grounded_sam2_state(args: argparse.Namespace) -> dict[str, Any]:
    global _GROUNDED_SAM2_STATE
    if _GROUNDED_SAM2_STATE is not None:
        return _GROUNDED_SAM2_STATE
    root = _ensure_grounded_sam2_path(args)
    checkpoint = args.sam2_checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    processor = AutoProcessor.from_pretrained(args.florence2_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.florence2_model_id,
        trust_remote_code=True,
        torch_dtype="auto",
    ).eval().to(device)
    config = _sam2_config_from_checkpoint(checkpoint, args.sam2_config)
    sam2_model = build_sam2(config, str(checkpoint), device=device, current_dir=str(root))
    predictor = SAM2ImagePredictor(sam2_model)
    _GROUNDED_SAM2_STATE = {
        "device": device,
        "florence2_model": model,
        "florence2_processor": processor,
        "sam2_predictor": predictor,
        "sam2_config": config,
        "sam2_checkpoint": str(checkpoint),
        "root": str(root),
    }
    return _GROUNDED_SAM2_STATE


def _run_florence2(state: dict[str, Any], task_prompt: str, text_input: str | None, image: Image.Image) -> dict[str, Any]:
    import torch

    model = state["florence2_model"]
    processor = state["florence2_processor"]
    device = model.device
    prompt = task_prompt if text_input is None else task_prompt + text_input
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16 if torch.cuda.is_available() else torch.float32)
    generated_ids = model.generate(
        input_ids=inputs["input_ids"].to(device),
        pixel_values=inputs["pixel_values"].to(device),
        max_new_tokens=1024,
        early_stopping=False,
        do_sample=False,
        num_beams=3,
    )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(generated_text, task=task_prompt, image_size=(image.width, image.height))


def _normalize_xyxy(box: list[float], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(x1 + 1.0, min(float(width), x2))
    y2 = max(y1 + 1.0, min(float(height), y2))
    return [x1, y1, x2, y2]


def _score_box_xyxy(box: list[float], image_size: tuple[int, int]) -> float:
    width, height = image_size
    x1, y1, x2, y2 = box
    area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(width * height))
    if area_ratio < 0.02 or area_ratio > 0.92:
        return -1.0
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    center_dist = abs(cx - width / 2) / max(1, width) + abs(cy - height / 2) / max(1, height)
    touches = int(x1 <= 2) + int(y1 <= 2) + int(x2 >= width - 2) + int(y2 >= height - 2)
    return area_ratio * 2.0 - center_dist - touches * 0.25


def _boxes_from_florence(result: dict[str, Any], image_size: tuple[int, int]) -> tuple[np.ndarray, list[str], str]:
    for key in ("<OPEN_VOCABULARY_DETECTION>", "<OD>", "<REGION_PROPOSAL>"):
        payload = result.get(key)
        if not payload:
            continue
        raw_boxes = payload.get("bboxes") or []
        labels = payload.get("bboxes_labels") or payload.get("labels") or []
        boxes = [_normalize_xyxy(box, image_size) for box in raw_boxes]
        scored = [(box, str(labels[index]) if index < len(labels) else "", _score_box_xyxy(box, image_size)) for index, box in enumerate(boxes)]
        scored = [item for item in scored if item[2] >= 0]
        if scored:
            scored.sort(key=lambda item: item[2], reverse=True)
            chosen = scored[:3]
            return np.asarray([item[0] for item in chosen], dtype=np.float32), [item[1] for item in chosen], key
    return np.zeros((0, 4), dtype=np.float32), [], ""


def _score_sam2_mask(mask_item: dict[str, Any], image_size: tuple[int, int]) -> float:
    width, height = image_size
    mask = mask_item["segmentation"].astype(np.uint8)
    bbox = mask_item.get("bbox") or _mask_bbox(mask)
    if not bbox:
        return -1.0
    x, y, w, h = [float(v) for v in bbox]
    area_ratio = float(mask.mean())
    if area_ratio < 0.02 or area_ratio > 0.88:
        return -1.0
    touches = 0
    touches += 1 if x <= 2 else 0
    touches += 1 if y <= 2 else 0
    touches += 1 if x + w >= width - 2 else 0
    touches += 1 if y + h >= height - 2 else 0
    center_x = x + w / 2
    center_y = y + h / 2
    center_dist = abs(center_x - width / 2) / max(1, width) + abs(center_y - height / 2) / max(1, height)
    compactness = min(w / max(1, width), h / max(1, height))
    stability = float(mask_item.get("stability_score", 0.8))
    predicted_iou = float(mask_item.get("predicted_iou", 0.8))
    return area_ratio * 3.0 + compactness + stability + predicted_iou - touches * 0.7 - center_dist


def build_sam2_cutout(args: argparse.Namespace, image_path: Path, output_path: Path) -> dict[str, Any]:
    generator = _get_sam2_mask_generator(args)
    image = Image.open(image_path).convert("RGB")
    masks = generator.generate(np.asarray(image))
    if not masks:
        raise RuntimeError("SAM2 returned no masks")
    best = max(masks, key=lambda item: _score_sam2_mask(item, image.size))
    score = _score_sam2_mask(best, image.size)
    if score < 0:
        raise RuntimeError("SAM2 returned no usable foreground mask")
    report = _save_cutout_from_mask(
        image_path,
        output_path,
        best["segmentation"].astype(np.uint8) * 255,
        backend="sam2_automatic_mask_generator",
    )
    report["sam2_score"] = round(float(score), 4)
    report["sam2_mask_count"] = len(masks)
    report["sam2_predicted_iou"] = float(best.get("predicted_iou", 0.0))
    report["sam2_stability_score"] = float(best.get("stability_score", 0.0))
    return report


def build_grounded_sam2_cutout(args: argparse.Namespace, image_path: Path, output_path: Path) -> dict[str, Any]:
    state = _get_grounded_sam2_state(args)
    image = Image.open(image_path).convert("RGB")
    task_attempts = [
        ("<OPEN_VOCABULARY_DETECTION>", args.grounding_prompt),
        ("<OD>", None),
        ("<REGION_PROPOSAL>", None),
    ]
    input_boxes = np.zeros((0, 4), dtype=np.float32)
    labels: list[str] = []
    task_used = ""
    raw_result: dict[str, Any] = {}
    for task_prompt, text_input in task_attempts:
        raw_result = _run_florence2(state, task_prompt, text_input, image)
        input_boxes, labels, task_used = _boxes_from_florence(raw_result, image.size)
        if len(input_boxes):
            break
    if not len(input_boxes):
        raise RuntimeError(f"Florence2 returned no usable boxes: {raw_result}")

    predictor = state["sam2_predictor"]
    predictor.set_image(np.asarray(image))
    masks, scores, _logits = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    if masks.ndim == 2:
        masks = masks[None]
    if len(masks) == 0:
        raise RuntimeError("SAM2 predictor returned no masks for Florence2 boxes")

    scored_masks = []
    for index, mask in enumerate(masks):
        mask_uint8 = mask.astype(np.uint8)
        bbox = _mask_bbox(mask_uint8)
        if bbox is None:
            continue
        x, y, w, h = bbox
        area_ratio = float(mask_uint8.mean())
        score = float(scores[index]) if index < len(scores) else 0.0
        box_score = _score_box_xyxy([x, y, x + w, y + h], image.size)
        scored_masks.append((mask_uint8, index, score + box_score + area_ratio * 2.0))
    if not scored_masks:
        raise RuntimeError("SAM2 masks were empty after Florence2 grounding")
    best_mask, best_index, best_score = max(scored_masks, key=lambda item: item[2])
    report = _save_cutout_from_mask(
        image_path,
        output_path,
        best_mask * 255,
        backend="grounded_sam2_florence2_sam2",
    )
    report["grounded_sam2_task"] = task_used
    report["grounding_prompt"] = args.grounding_prompt
    report["labels"] = labels
    report["selected_mask_index"] = int(best_index)
    report["selected_score"] = round(float(best_score), 4)
    report["sam2_checkpoint"] = state["sam2_checkpoint"]
    report["sam2_config"] = state["sam2_config"]
    return report


def write_manifest(products: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"products": products}, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_cutout_report(report: dict[str, Any], args: argparse.Namespace) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    area = float(report.get("mask_area_ratio") or 0.0)
    cutout_size = report.get("cutout_size") or [0, 0]
    short_side = min(int(cutout_size[0] or 0), int(cutout_size[1] or 0)) if len(cutout_size) >= 2 else 0
    if area < args.min_cutout_mask_area:
        reasons.append(f"mask_area_ratio {area:.4f} < {args.min_cutout_mask_area:.4f}")
    if area > args.max_cutout_mask_area:
        reasons.append(f"mask_area_ratio {area:.4f} > {args.max_cutout_mask_area:.4f}")
    if short_side < args.min_cutout_short_side:
        reasons.append(f"cutout short side {short_side} < {args.min_cutout_short_side}")
    return not reasons, reasons


def main() -> int:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    raw_dir = output_root / "raw"
    cutout_dir = output_root / "cutouts"
    metadata_dir = output_root / "metadata"
    reports_dir = output_root / "reports"
    metadata_path = ensure_metadata(args, metadata_dir)
    listings_path = ensure_listings(args, metadata_dir)
    listing_preferences = (
        load_listing_preferences(
            listings_path,
            include_phone_cases=args.include_phone_cases,
            allowed_product_types=_parse_type_list(args.allowed_product_types),
            excluded_product_types=_parse_type_list(args.excluded_product_types),
            max_images_per_listing=max(1, args.max_images_per_listing),
            min_listing_score=args.min_listing_score,
        )
        if args.prefer_ad_products
        else None
    )

    selected_rows = list(
        iter_selected_rows(
            metadata_path,
            count=max(args.count, args.count * max(1, args.candidate_multiplier)),
            start_index=max(0, args.start_index),
            min_size=max(1, args.min_size),
            listing_preferences=listing_preferences,
            balance_product_types=args.balance_product_types,
        )
    )
    if not selected_rows and listing_preferences:
        raise RuntimeError("No ABO images matched the listing-based ad-product filter")
    if args.dry_run:
        for row_index, image_id, url, row in selected_rows[: args.count]:
            print(json.dumps({"row_index": row_index, "image_id": image_id, "url": url, "row": row}, ensure_ascii=False))
        return 0

    products = []
    reports = []
    for row_index, image_id, url, row in selected_rows:
        if len(products) >= args.count:
            break
        raw_path = raw_dir / f"{image_id}.jpg"
        cutout_path = cutout_dir / f"{image_id}.png"
        if not download_image(url, raw_path, force=args.force):
            reports.append({"image_id": image_id, "row_index": row_index, "status": "download_failed", "url": url})
            continue
        try:
            if args.backend == "grounded_sam2":
                cutout_report = build_grounded_sam2_cutout(args, raw_path, cutout_path)
            elif args.backend == "sam2":
                cutout_report = build_sam2_cutout(args, raw_path, cutout_path)
            else:
                cutout_report = opencv_catalog_cutout(raw_path, cutout_path)
        except Exception as exc:
            reports.append({"image_id": image_id, "row_index": row_index, "status": "cutout_failed", "url": url, "error": str(exc)})
            continue
        valid_cutout, reject_reasons = validate_cutout_report(cutout_report, args)
        if not valid_cutout:
            reports.append(
                {
                    "image_id": image_id,
                    "row_index": row_index,
                    "status": "cutout_rejected",
                    "url": url,
                    "raw_path": str(raw_path),
                    "cutout_path": str(cutout_path),
                    "cutout": cutout_report,
                    "reasons": reject_reasons,
                }
            )
            print(f"[reject] {image_id}: {'; '.join(reject_reasons)}", flush=True)
            continue
        product = {
            "id": image_id,
            "category": str(row.get("category") or row.get("product_type") or "abo"),
            "product_name": str(row.get("item_name") or row.get("product_type") or f"ABO商品{len(products) + 1:02d}"),
            "product_image": str(cutout_path),
            "campaign_prompt": args.campaign_prompt,
            "source": "abo",
            "source_metadata": {
                "listing_id": str(row.get("listing_id") or ""),
                "product_type": str(row.get("product_type") or ""),
                "listing_score": str(row.get("listing_score") or ""),
                "image_role": str(row.get("image_role") or ""),
            },
        }
        products.append(product)
        reports.append(
            {
                "image_id": image_id,
                "row_index": row_index,
                "status": "ok",
                "url": url,
                "raw_path": str(raw_path),
                "cutout_path": str(cutout_path),
                "cutout": cutout_report,
            }
        )
        print(f"[{len(products):03d}/{args.count:03d}] {image_id} -> {cutout_path}", flush=True)

    manifest_path = output_root / f"abo_{len(products)}_products.json"
    report_path = reports_dir / "prepare_abo_products_report.json"
    write_manifest(products, manifest_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"products": products, "reports": reports}, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_manifest = output_root / "products.json"
    shutil.copyfile(manifest_path, latest_manifest)
    print(
        json.dumps(
            {
                "status": "ok" if len(products) == args.count else "partial",
                "requested": args.count,
                "prepared": len(products),
                "manifest": str(manifest_path),
                "latest_manifest": str(latest_manifest),
                "cutout_dir": str(cutout_dir),
                "report": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if products else 1


if __name__ == "__main__":
    raise SystemExit(main())
