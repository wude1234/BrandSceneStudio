#!/usr/bin/env python3
"""Build a visual contact sheet for a BrandScene product manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import shorten

from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a contact sheet for product cutouts")
    parser.add_argument("--manifest", type=Path, required=True, help="BrandScene product manifest JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output contact sheet image")
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--tile-size", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0, help="Maximum products to show; 0 means all")
    return parser.parse_args()


def _load_products(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        products = payload.get("products", [])
    else:
        products = payload
    if not isinstance(products, list):
        raise ValueError(f"manifest does not contain a product list: {path}")
    return [item for item in products if isinstance(item, dict)]


def _fit_rgba(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGBA")
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    max_side = max(image.size)
    if max_side <= 0:
        return canvas
    scale = min((size - 28) / max_side, 1.0)
    resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
    x = (size - resized.width) // 2
    y = (size - resized.height) // 2
    canvas.alpha_composite(resized, (x, y))
    return canvas


def main() -> int:
    args = parse_args()
    products = _load_products(args.manifest)
    if args.limit > 0:
        products = products[: args.limit]
    columns = max(1, args.columns)
    tile_size = max(120, args.tile_size)
    label_h = 64
    rows = max(1, (len(products) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * tile_size, rows * (tile_size + label_h)), (244, 244, 241))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, product in enumerate(products):
        x0 = (index % columns) * tile_size
        y0 = (index // columns) * (tile_size + label_h)
        image_path = Path(str(product.get("product_image", ""))).expanduser()
        if image_path.exists():
            cutout = _fit_rgba(Image.open(image_path), tile_size)
            checker = Image.new("RGB", (tile_size, tile_size), (252, 252, 250))
            checker.paste(cutout, (0, 0), cutout)
            sheet.paste(checker, (x0, y0))
        else:
            draw.rectangle([x0, y0, x0 + tile_size - 1, y0 + tile_size - 1], fill=(235, 235, 232))
            draw.text((x0 + 12, y0 + tile_size // 2), "missing image", fill=(140, 80, 80), font=font)
        draw.rectangle([x0, y0, x0 + tile_size - 1, y0 + tile_size + label_h - 1], outline=(210, 210, 205))
        product_id = shorten(str(product.get("id") or ""), width=26, placeholder="...")
        name = shorten(str(product.get("product_name") or product.get("id") or "product"), width=34, placeholder="...")
        category = shorten(str(product.get("category") or ""), width=28, placeholder="...")
        draw.text((x0 + 8, y0 + tile_size + 8), name, fill=(36, 36, 34), font=font)
        draw.text((x0 + 8, y0 + tile_size + 28), product_id, fill=(80, 80, 78), font=font)
        draw.text((x0 + 8, y0 + tile_size + 46), category, fill=(90, 90, 86), font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
