#!/usr/bin/env python3
"""Build a markdown report for the latest product x style showcase matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BrandScene matrix report")
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "examples" / "outputs" / "showcase_matrix_latest.json",
        help="Path to showcase_matrix_latest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "showcase_matrix_report.md",
        help="Markdown output path",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _scene_dir(run_dir: Path) -> Path:
    return run_dir / "scenes" / "scene_001"


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def collect(summary_path: Path) -> tuple[str, list[dict[str, Any]]]:
    summary = load_json(summary_path)
    backend = str(summary.get("background_backend", "unknown"))
    rows = []
    for item in summary.get("cases", []):
        output = item.get("output", {})
        run_dir = Path(output.get("artifacts_dir", ""))
        scene_dir = _scene_dir(run_dir)
        quality = load_json(scene_dir / "quality_report.json")
        visual_qa = load_json(scene_dir / "visual_qa.json")
        aesthetic_qa = load_json(scene_dir / "aesthetic_qa.json")
        input_payload = load_json(run_dir / "input.json")
        ocr_items = quality.get("checks", {}).get("ocr", {}).get("items", []) or []
        rows.append(
            {
                "case_id": item.get("case_id", run_dir.name),
                "product": input_payload.get("product_name", ""),
                "style": item.get("style", input_payload.get("style", "")),
                "ad_category": item.get("ad_category", "base"),
                "run_dir": run_dir,
                "quality": quality.get("status", "missing"),
                "ocr": f"{sum(1 for row in ocr_items if row.get('pass'))}/{len(ocr_items)}",
                "visual": visual_qa.get("status", "missing"),
                "aesthetic": aesthetic_qa.get("status", "missing"),
                "score": aesthetic_qa.get("score", "n/a"),
                "final": scene_dir / "final_poster.png",
            }
        )
    return backend, rows


def build_markdown(backend: str, rows: list[dict[str, Any]]) -> str:
    total = len(rows)
    quality_pass = sum(1 for row in rows if row["quality"] == "pass")
    visual_pass = sum(1 for row in rows if row["visual"] == "pass")
    aesthetic_pass = sum(1 for row in rows if row["aesthetic"] == "pass")
    ocr_full = sum(1 for row in rows if row["ocr"] == "3/3")
    lines = [
        "# BrandScene Showcase Matrix Report",
        "",
        f"This report summarizes the product x style showcase matrix for `{backend}` background generation.",
        "",
        "## Summary",
        "",
        f"- Cases: {total}",
        f"- Quality pass: {quality_pass}/{total}",
        f"- OCR full pass: {ocr_full}/{total}",
        f"- Visual QA pass: {visual_pass}/{total}",
        f"- Aesthetic QA pass: {aesthetic_pass}/{total}",
        "",
        "## Cases",
        "",
        "| Case | Product | Ad Category | Style | Quality | OCR | Visual QA | Aesthetic | Final |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {case} | {product} | {ad_category} | {style} | {quality} | {ocr} | {visual} | {aesthetic} {score} | `{final}` |".format(
                case=row["case_id"],
                product=row["product"],
                ad_category=row["ad_category"],
                style=row["style"],
                quality=row["quality"],
                ocr=row["ocr"],
                visual=row["visual"],
                aesthetic=row["aesthetic"],
                score=row["score"],
                final=_rel(row["final"]),
            )
        )
    lines.extend(
        [
            "",
            "## Rebuild",
            "",
            "```bash",
            "cd BrandSceneStudio",
            f"python scripts/run_showcase_matrix.py --background-backend {backend}",
            "python scripts/build_matrix_report.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    summary_path = args.summary if args.summary.is_absolute() else ROOT / args.summary
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    backend, rows = collect(summary_path)
    output_path.write_text(build_markdown(backend, rows), encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
