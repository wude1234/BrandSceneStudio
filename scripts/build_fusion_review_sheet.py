#!/usr/bin/env python3
"""Build metric-ranked Fusion v2 review sheets from saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from analyze_fusion_eval import analyze


COLUMNS = [
    ("v1", "v1_composite.png"),
    ("mask clean", "fusion/mask_clean_composite.png"),
    ("harmonize", "fusion/harmonize_only_composite.png"),
    ("v2", "v2_composite.png"),
    ("support", "fusion/support_overlay.png"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Fusion v2 visual review sheets")
    parser.add_argument("eval_root", type=Path)
    parser.add_argument(
        "--metric",
        choices=[
            "support_overlap",
            "support_confidence",
            "horizontal_shift_abs",
            "edge_halo",
            "edge_residual",
            "boundary_sharpness",
            "lighting_delta_l",
            "lighting_delta_ab",
            "lighting_gradient_mismatch",
        ],
        default="support_overlap",
    )
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _fit(image: Image.Image, tile_size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_size, tile_size), "white")
    tile.paste(image, ((tile_size - image.width) // 2, (tile_size - image.height) // 2))
    return tile


def main() -> int:
    args = parse_args()
    report = analyze(args.eval_root, max(1, args.limit))
    rows = report["ranked_cases"][args.metric][: max(1, args.limit)]
    if not rows:
        raise SystemExit("no Fusion QA cases found")

    tile = max(128, args.tile_size)
    header_height = 30
    label_height = 48
    canvas = Image.new(
        "RGB",
        (tile * len(COLUMNS), header_height + (tile + label_height) * len(rows)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for column, (title, _) in enumerate(COLUMNS):
        draw.text((column * tile + 8, 9), title, fill=(20, 20, 20), font=font)

    for row_index, row in enumerate(rows):
        top = header_height + row_index * (tile + label_height)
        case_dir = Path(row["case_dir"])
        for column, (_, relative_path) in enumerate(COLUMNS):
            path = case_dir / relative_path
            image = _fit(Image.open(path), tile) if path.exists() else Image.new("RGB", (tile, tile), (235, 235, 235))
            canvas.paste(image, (column * tile, top))
        label = (
            f"{row['case']} | {args.metric}={row[args.metric]:.4f} | "
            f"overlap={row['support_overlap']:.3f} conf={row['support_confidence']:.3f} "
            f"shift_y={row['requested_shift_px']} shift_x={row['horizontal_shift_px']} "
            f"retry={row['layout_retry']}"
        )
        draw.text((8, top + tile + 8), label, fill=(20, 20, 20), font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, quality=92)
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "metric": args.metric,
                "eval_root": str(args.eval_root.resolve()),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "metadata": str(metadata_path), "rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
