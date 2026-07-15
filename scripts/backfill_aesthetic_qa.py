#!/usr/bin/env python3
"""Backfill aesthetic_qa.json for existing BrandScene artifact directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.aesthetic_qa import build_aesthetic_qa_report
from brandscene.schemas import PipelineInput, PosterText, ProductPlacement, SceneLayout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill aesthetic_qa.json for BrandScene runs")
    parser.add_argument("runs", nargs="+", type=Path, help="Run artifact directories")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _scene_layout(payload: dict[str, object]) -> SceneLayout:
    product_payload = payload.get("product", {}) or {}
    texts_payload = payload.get("texts", []) or []
    product = ProductPlacement(
        name=str(product_payload.get("name", "")),
        description=str(product_payload.get("description", "")),
        bbox=list(product_payload.get("bbox", [0, 0, 1, 1])),
        scale=product_payload.get("scale", "hero"),
        placement_reason=str(product_payload.get("placement_reason", "")),
        lighting_hint=str(product_payload.get("lighting_hint", "")),
        requires_reference=bool(product_payload.get("requires_reference", True)),
    )
    texts = [
        PosterText(
            content=str(item.get("content", "")),
            bbox=list(item.get("bbox", [0, 0, 1, 1])),
            role=str(item.get("role", "body")),
        )
        for item in texts_payload
    ]
    return SceneLayout(
        scene_id=str(payload.get("scene_id", "scene_001")),
        background_prompt=str(payload.get("background_prompt", "")),
        style=str(payload.get("style", "lifestyle")),
        camera_view=str(payload.get("camera_view", "")),
        product=product,
        text_safe_area=list(payload.get("text_safe_area", [0, 0, 1, 1])),
        texts=texts,
    )


def backfill_run(run_dir: Path) -> list[Path]:
    input_payload = load_json(run_dir / "input.json")
    request = PipelineInput(
        product_name=str(input_payload.get("product_name", "")),
        campaign_prompt=str(input_payload.get("campaign_prompt", "")),
        product_image=input_payload.get("product_image"),
        num_scenes=int(input_payload.get("num_scenes", 1)),
        style=str(input_payload.get("style", "lifestyle")),
    )
    written = []
    for scene_dir in sorted(path for path in (run_dir / "scenes").glob("*") if path.is_dir()):
        layout = _scene_layout(load_json(scene_dir / "layout.json"))
        final_path = scene_dir / "final_poster.png"
        if not final_path.exists():
            final_path = scene_dir / "final.png"
        if not final_path.exists():
            continue
        final = Image.open(final_path).convert("RGB")
        quality_report = load_json(scene_dir / "quality_report.json")
        visual_qa_report = load_json(scene_dir / "visual_qa.json")
        report = build_aesthetic_qa_report(
            request=request,
            layout=layout,
            final=final,
            quality_report=quality_report,
            visual_qa_report=visual_qa_report,
        )
        target = scene_dir / "aesthetic_qa.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(target)
    return written


def main() -> int:
    args = parse_args()
    all_written = []
    for run_dir in args.runs:
        path = run_dir if run_dir.is_absolute() else ROOT / run_dir
        all_written.extend(backfill_run(path))
    print(json.dumps({"written": [str(path) for path in all_written]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
