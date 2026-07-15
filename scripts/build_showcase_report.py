#!/usr/bin/env python3
"""Build a compact markdown index for verified BrandScene showcase runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [
    ROOT / "examples" / "outputs" / "20260620-022814_0086167b",
    ROOT / "examples" / "outputs" / "20260620-023226_b1c64e32",
    ROOT / "examples" / "outputs" / "20260620-024345_637e84e1",
    ROOT / "examples" / "outputs" / "20260621-025508_d4934c9a",
]

FINAL_POSTER_CANDIDATES = [
    "final_poster_finalqa.png",
    "final_poster_qa_layoutv2.png",
    "final_poster_layoutv2.png",
    "final_poster_v2.png",
    "final_poster.png",
]
QUALITY_CANDIDATES = [
    "quality_report_finalqa.json",
    "quality_report_qa_layoutv2.json",
    "quality_report_layoutv2.json",
    "quality_report_v2.json",
    "quality_report.json",
]
VISUAL_QA_CANDIDATES = [
    "visual_qa_finalqa.json",
    "visual_qa_qa_layoutv2.json",
    "visual_qa_layoutv2.json",
    "visual_qa_v2.json",
    "visual_qa.json",
]
LAYOUT_CANDIDATES = [
    "layout_finalqa.json",
    "layout_qa_layoutv2.json",
    "layout_layoutv2.json",
    "layout_v2.json",
    "layout.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a markdown showcase report from BrandScene run artifacts")
    parser.add_argument(
        "runs",
        nargs="*",
        type=Path,
        default=DEFAULT_RUNS,
        help="Run artifact directories. Defaults to the verified GPU1 real-FLUX runs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "showcase_index.md",
        help="Markdown output path.",
    )
    return parser.parse_args()


def load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def choose_first(directory: Path, names: list[str]) -> Path | None:
    for name in names:
        path = directory / name
        if path.exists():
            return path
    return None


def choose_latest(directory: Path, pattern: str) -> Path | None:
    paths = sorted(directory.glob(pattern))
    if not paths:
        return None
    return max(paths, key=lambda path: path.stat().st_mtime)


def path_for_markdown(path: Path | None, output_path: Path) -> str:
    if path is None:
        return ""
    return Path(os.path.relpath(path.resolve(), start=output_path.resolve().parent)).as_posix()


def rel_root(path: Path | None) -> str:
    if path is None:
        return "missing"
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def escape_cell(value: object) -> str:
    text = str(value) if value is not None else ""
    return text.replace("\n", " ").replace("|", "\\|")


def summarize_ocr(quality: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    items = quality.get("checks", {}).get("ocr", {}).get("items", [])
    passed = sum(1 for item in items if item.get("pass"))
    return f"{passed}/{len(items)}", items


def summarize_flux(command: dict[str, Any]) -> str:
    if not command:
        return "missing"
    return (
        f"return={command.get('returncode')}, "
        f"mode={command.get('execution_mode', 'subprocess')}, "
        f"physical_gpu={command.get('physical_gpu_id')}, "
        f"CUDA_VISIBLE_DEVICES={command.get('cuda_visible_devices')}, "
        f"device={command.get('effective_device')}, "
        f"size={command.get('flux_width')}x{command.get('flux_height')}, "
        f"steps={command.get('flux_steps')}, "
        f"offload={command.get('flux_offload')}"
    )


def collect_run(run_dir: Path) -> dict[str, Any]:
    scene_dir = run_dir / "scenes" / "scene_001"
    final_poster = choose_first(scene_dir, FINAL_POSTER_CANDIDATES)
    quality_path = choose_first(scene_dir, QUALITY_CANDIDATES) or choose_latest(scene_dir, "quality_report*.json")
    visual_qa_path = choose_first(scene_dir, VISUAL_QA_CANDIDATES) or choose_latest(scene_dir, "visual_qa*.json")
    layout_path = choose_first(scene_dir, LAYOUT_CANDIDATES) or choose_latest(scene_dir, "layout*.json")
    aesthetic_path = choose_latest(scene_dir, "aesthetic_qa*.json")
    input_data = load_json(run_dir / "input.json")
    layout = load_json(layout_path)
    quality = load_json(quality_path)
    visual_qa = load_json(visual_qa_path)
    aesthetic_qa = load_json(aesthetic_path)
    flux_command = load_json(scene_dir / "flux_raw" / "flux_command.json")
    ocr_summary, ocr_items = summarize_ocr(quality)
    product = layout.get("product", {})

    return {
        "run_dir": run_dir,
        "scene_dir": scene_dir,
        "input": input_data,
        "layout": layout,
        "quality": quality,
        "visual_qa": visual_qa,
        "flux_command": flux_command,
        "final_poster": final_poster,
        "background": scene_dir / "background.png",
        "bbox_overlay": scene_dir / "bbox_overlay.png",
        "product_composite": scene_dir / "product_composite.png",
        "quality_path": quality_path,
        "visual_qa_path": visual_qa_path,
        "aesthetic_path": aesthetic_path,
        "layout_path": layout_path,
        "product_name": input_data.get("product_name") or product.get("name") or run_dir.name,
        "campaign_prompt": input_data.get("campaign_prompt", ""),
        "style": layout.get("style") or input_data.get("style", ""),
        "bbox": product.get("bbox", []),
        "background_prompt": layout.get("background_prompt", ""),
        "quality_status": quality.get("status", "missing"),
        "visual_qa_status": visual_qa.get("status", "missing"),
        "aesthetic_status": aesthetic_qa.get("status", "missing"),
        "aesthetic_score": aesthetic_qa.get("score", "n/a"),
        "quality_warnings": len(quality.get("warnings", [])),
        "quality_errors": len(quality.get("errors", [])),
        "visual_warnings": len(visual_qa.get("warnings", [])),
        "ocr_summary": ocr_summary,
        "ocr_items": ocr_items,
    }


def build_markdown(runs: list[dict[str, Any]], output_path: Path) -> str:
    lines: list[str] = []
    lines.extend(
        [
            "# BrandScene Showcase Index",
            "",
            "This file is generated by `scripts/build_showcase_report.py` from verified local-FLUX artifacts.",
            "",
            "## Current Scope",
            "",
            "- Resolution: 512x512 real local-FLUX background smoke showcase.",
            "- Default route: no training, no OpenAI, deterministic product/text composition.",
            "- Purpose: interview/demo evidence index, not a high-quality 1024 benchmark.",
            "",
            "## Summary",
            "",
            "| Run | Product | Style | Quality | OCR | Visual QA | Aesthetic | FLUX Evidence |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for run in runs:
        flux = run["flux_command"]
        flux_short = "missing"
        if flux:
            flux_short = (
                f"return {flux.get('returncode')}, "
                f"GPU {flux.get('physical_gpu_id')}, "
                f"{flux.get('flux_width')}x{flux.get('flux_height')}, "
                f"{flux.get('flux_steps')} steps"
            )
        lines.append(
            "| {run_id} | {product} | {style} | {quality} | {ocr} | {visual} | {aesthetic} | {flux} |".format(
                run_id=escape_cell(run["run_dir"].name),
                product=escape_cell(run["product_name"]),
                style=escape_cell(run["style"]),
                quality=escape_cell(
                    f"{run['quality_status']} ({run['quality_errors']} errors, {run['quality_warnings']} warnings)"
                ),
                ocr=escape_cell(run["ocr_summary"]),
                visual=escape_cell(f"{run['visual_qa_status']} ({run['visual_warnings']} warnings)"),
                aesthetic=escape_cell(f"{run['aesthetic_status']} {run['aesthetic_score']}"),
                flux=escape_cell(flux_short),
            )
        )

    lines.extend(
        [
            "",
            "## Runs",
            "",
        ]
    )

    for index, run in enumerate(runs, start=1):
        final_path = path_for_markdown(run["final_poster"], output_path)
        background_path = path_for_markdown(run["background"], output_path)
        overlay_path = path_for_markdown(run["bbox_overlay"], output_path)
        product_path = path_for_markdown(run["product_composite"], output_path)

        lines.extend(
            [
                f"### {index}. {run['product_name']} ({run['run_dir'].name})",
                "",
                f"![Final poster]({final_path})",
                "",
                "| Field | Value |",
                "| --- | --- |",
                f"| Artifact dir | `{rel_root(run['run_dir'])}` |",
                f"| Product | {escape_cell(run['product_name'])} |",
                f"| Campaign | {escape_cell(run['campaign_prompt'])} |",
                f"| Style | {escape_cell(run['style'])} |",
                f"| Product bbox | `{run['bbox']}` |",
                f"| Quality report | `{run['quality_status']}` from `{rel_root(run['quality_path'])}` |",
                f"| OCR | `{run['ocr_summary']}` text items passed |",
                f"| Visual QA | `{run['visual_qa_status']}` from `{rel_root(run['visual_qa_path'])}` |",
                f"| Aesthetic QA | `{run['aesthetic_status']}` score `{run['aesthetic_score']}` from `{rel_root(run['aesthetic_path'])}` |",
                f"| FLUX command | {escape_cell(summarize_flux(run['flux_command']))} |",
                f"| Layout | `{rel_root(run['layout_path'])}` |",
                "",
                "Background prompt:",
                "",
                f"> {run['background_prompt']}",
                "",
                "Supporting artifacts:",
                "",
                f"- Background: [`background.png`]({background_path})",
                f"- Bbox overlay: [`bbox_overlay.png`]({overlay_path})",
                f"- Product composite: [`product_composite.png`]({product_path})",
                "",
            ]
        )

        if run["ocr_items"]:
            lines.extend(
                [
                    "OCR details:",
                    "",
                    "| Role | Target | Recognized | Similarity | Confidence |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for item in run["ocr_items"]:
                lines.append(
                    "| {role} | {target} | {recognized} | {similarity} | {confidence} |".format(
                        role=escape_cell(item.get("role", "")),
                        target=escape_cell(item.get("content", "")),
                        recognized=escape_cell(item.get("recognized", "")),
                        similarity=escape_cell(item.get("similarity", "")),
                        confidence=escape_cell(item.get("mean_confidence", "")),
                    )
                )
            lines.append("")

    lines.extend(
        [
            "## How To Rebuild",
            "",
            "```bash",
            "cd BrandSceneStudio",
            "python scripts/build_showcase_report.py",
            "```",
            "",
            "To add a new verified run:",
            "",
            "```bash",
            "python scripts/build_showcase_report.py \\",
            "  examples/outputs/<run_id_1> examples/outputs/<run_id_2>",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    run_dirs = [path if path.is_absolute() else ROOT / path for path in args.runs]
    runs = [collect_run(path) for path in run_dirs]
    markdown = build_markdown(runs, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
