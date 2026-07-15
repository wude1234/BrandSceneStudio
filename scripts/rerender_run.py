#!/usr/bin/env python3
"""Rerender BrandScene outputs from existing layouts and backgrounds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config
from brandscene.image_backend import composite_product, make_mask
from brandscene.layout_agent import heuristic_layout
from brandscene.ocr import run_ocr_text_checks
from brandscene.poster_renderer import render_poster_text, text_items_to_postermaker
from brandscene.quality import build_scene_quality_report
from brandscene.schemas import PipelineInput, ProductPlacement, SceneLayout, PosterText
from brandscene.visual_qa import build_visual_qa_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerender product/text layers for an existing BrandScene run")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument("--suffix", default="rerender")
    parser.add_argument(
        "--use-current-layout",
        action="store_true",
        help="Regenerate heuristic layouts with current code, but reuse existing backgrounds.",
    )
    return parser.parse_args()


def load_request(run_dir: Path) -> PipelineInput:
    payload = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
    return PipelineInput(**payload)


def load_layout(path: Path) -> SceneLayout:
    payload = json.loads(path.read_text(encoding="utf-8"))
    product = ProductPlacement(**payload["product"])
    texts = [PosterText(**item) for item in payload.get("texts", [])]
    return SceneLayout(
        scene_id=payload["scene_id"],
        background_prompt=payload["background_prompt"],
        style=payload["style"],
        camera_view=payload["camera_view"],
        product=product,
        text_safe_area=payload["text_safe_area"],
        texts=texts,
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    run_dir = args.run_dir.resolve()
    request = load_request(run_dir)
    outputs: list[dict[str, object]] = []

    current_layouts: dict[str, SceneLayout] = {}
    if args.use_current_layout:
        request.num_scenes = len(list(run_dir.glob("scenes/*/layout.json"))) or request.num_scenes
        current_layouts = {layout.scene_id: layout for layout in heuristic_layout(request, config.canvas_size)}

    for layout_path in sorted(run_dir.glob("scenes/*/layout.json")):
        scene_dir = layout_path.parent
        layout = current_layouts.get(scene_dir.name) if args.use_current_layout else None
        if layout is None:
            layout = load_layout(layout_path)
        background_path = scene_dir / "background.png"
        if not background_path.exists():
            raise FileNotFoundError(f"missing background: {background_path}")

        from PIL import Image

        background = Image.open(background_path).convert("RGB")
        mask = make_mask(background.size, layout.product.bbox)
        product_composite = composite_product(background, layout, request.product_image)
        text_overlay, text_report = render_poster_text(
            product_composite,
            layout,
            config.poster_font_path,
            draw_boxes=True,
            underlay=True,
        )
        final, final_text_report = render_poster_text(
            product_composite,
            layout,
            config.poster_font_path,
            draw_boxes=False,
            underlay=True,
        )
        ocr_report = run_ocr_text_checks(final, layout) if config.enable_ocr_check and layout.texts else None
        layout_quality_path = scene_dir / "layout_quality.json"
        layout_quality = {}
        if layout_quality_path.exists():
            layout_quality = json.loads(layout_quality_path.read_text(encoding="utf-8"))
        quality_report = build_scene_quality_report(
            request=request,
            layout=layout,
            layout_quality=layout_quality,
            mask=mask,
            text_report=final_text_report,
            ocr_report=ocr_report,
        )
        visual_qa_report = build_visual_qa_report(request=request, layout=layout, final=final, background=background)

        product_path = scene_dir / f"product_composite_{args.suffix}.png"
        overlay_path = scene_dir / f"text_overlay_{args.suffix}.png"
        final_path = scene_dir / f"final_poster_{args.suffix}.png"
        quality_path = scene_dir / f"quality_report_{args.suffix}.json"
        visual_qa_path = scene_dir / f"visual_qa_{args.suffix}.json"
        layout_path_out = scene_dir / f"layout_{args.suffix}.json"
        poster_text_path = scene_dir / f"poster_text_{args.suffix}.json"
        product_composite.save(product_path)
        text_overlay.save(overlay_path)
        final.save(final_path)
        layout_path_out.write_text(
            json.dumps(
                {
                    "scene_id": layout.scene_id,
                    "background_prompt": layout.background_prompt,
                    "style": layout.style,
                    "camera_view": layout.camera_view,
                    "product": layout.product.__dict__,
                    "text_safe_area": layout.text_safe_area,
                    "texts": [item.__dict__ for item in layout.texts],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        quality_path.write_text(json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8")
        visual_qa_path.write_text(json.dumps(visual_qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
        poster_text_path.write_text(
            json.dumps(
                {
                    "texts": [item.__dict__ for item in layout.texts],
                    "postermaker_payload": text_items_to_postermaker(layout),
                    "render_report": final_text_report,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        outputs.append(
            {
                "scene": scene_dir.name,
                "final_poster": str(final_path),
                "quality_report": str(quality_path),
                "visual_qa": str(visual_qa_path),
                "status": quality_report["status"],
                "visual_qa_status": visual_qa_report["status"],
            }
        )

    print(json.dumps({"run_dir": str(run_dir), "outputs": outputs}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
