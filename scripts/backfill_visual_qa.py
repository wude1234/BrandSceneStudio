#!/usr/bin/env python3
"""Backfill visual_qa.json and aesthetic_qa.json for existing BrandScene runs."""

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
from brandscene.visual_qa import build_visual_qa_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill visual/aesthetic QA for BrandScene runs")
    parser.add_argument("runs", nargs="+", type=Path, help="Run artifact directories")
    parser.add_argument("--suffix", default="", help="Optional suffix, e.g. expandedqa")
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


def _request(run_dir: Path) -> PipelineInput:
    input_payload = load_json(run_dir / "input.json")
    return PipelineInput(
        product_name=str(input_payload.get("product_name", "")),
        campaign_prompt=str(input_payload.get("campaign_prompt", "")),
        product_image=input_payload.get("product_image"),
        num_scenes=int(input_payload.get("num_scenes", 1)),
        style=str(input_payload.get("style", "lifestyle")),
    )


def _target(scene_dir: Path, stem: str, suffix: str) -> Path:
    if suffix:
        return scene_dir / f"{stem}_{suffix}.json"
    return scene_dir / f"{stem}.json"


def backfill_run(run_dir: Path, suffix: str) -> list[Path]:
    request = _request(run_dir)
    written: list[Path] = []
    for scene_dir in sorted(path for path in (run_dir / "scenes").glob("*") if path.is_dir()):
        layout = _scene_layout(load_json(scene_dir / "layout.json"))
        final_path = scene_dir / "final_poster.png"
        if not final_path.exists():
            final_path = scene_dir / "final.png"
        background_path = scene_dir / "background.png"
        if not final_path.exists() or not background_path.exists():
            continue
        final = Image.open(final_path).convert("RGB")
        background = Image.open(background_path).convert("RGB")
        quality_report = load_json(scene_dir / "quality_report.json")
        visual_report = build_visual_qa_report(
            request=request,
            layout=layout,
            final=final,
            background=background,
        )
        aesthetic_report = build_aesthetic_qa_report(
            request=request,
            layout=layout,
            final=final,
            quality_report=quality_report,
            visual_qa_report=visual_report,
        )
        visual_path = _target(scene_dir, "visual_qa", suffix)
        aesthetic_path = _target(scene_dir, "aesthetic_qa", suffix)
        visual_path.write_text(json.dumps(visual_report, indent=2, ensure_ascii=False), encoding="utf-8")
        aesthetic_path.write_text(json.dumps(aesthetic_report, indent=2, ensure_ascii=False), encoding="utf-8")
        written.extend([visual_path, aesthetic_path])
    return written


def main() -> int:
    args = parse_args()
    written = []
    for run_dir in args.runs:
        path = run_dir if run_dir.is_absolute() else ROOT / run_dir
        written.extend(backfill_run(path, args.suffix))
    print(json.dumps({"written": [str(path) for path in written]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
