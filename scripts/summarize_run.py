#!/usr/bin/env python3
"""Summarize BrandScene artifact quality reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize BrandScene run artifacts")
    parser.add_argument("paths", nargs="+", help="Run artifact directories")
    return parser.parse_args()


def _load(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _latest_existing(paths: list[Path]) -> Path | None:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def summarize_run(run_dir: Path) -> dict[str, object]:
    output_path = run_dir / "output.json"
    output = _load(output_path) if output_path.exists() else {}
    scenes = []
    for scene_dir in sorted(path for path in (run_dir / "scenes").glob("*") if path.is_dir()):
        quality_path = _latest_existing([scene_dir / name for name in QUALITY_CANDIDATES] + sorted(scene_dir.glob("quality_report*.json")))
        if quality_path is None:
            continue
        quality = _load(quality_path)
        visual_qa_path = _latest_existing(
            [quality_path.parent / "visual_qa.json"] + sorted(quality_path.parent.glob("visual_qa_*.json"))
        )
        visual_qa = _load(visual_qa_path) if visual_qa_path is not None else {}
        aesthetic_qa_path = _latest_existing([scene_dir / "aesthetic_qa.json"] + sorted(scene_dir.glob("aesthetic_qa_*.json")))
        aesthetic_qa = _load(aesthetic_qa_path) if aesthetic_qa_path is not None else {}
        vlm_qa_path = _latest_existing([scene_dir / "vlm_qa.json"] + sorted(scene_dir.glob("vlm_qa_*.json")))
        vlm_qa = _load(vlm_qa_path) if vlm_qa_path is not None else {}
        fusion_report_path = scene_dir / "fusion_report.json"
        fusion_report = _load(fusion_report_path) if fusion_report_path.exists() else {}
        fusion_qa_path = scene_dir / "fusion_qa.json"
        fusion_qa = _load(fusion_qa_path) if fusion_qa_path.exists() else {}
        final_poster_path = _latest_existing([scene_dir / name for name in FINAL_POSTER_CANDIDATES])
        ocr = quality.get("checks", {}).get("ocr") or {}
        ocr_items = ocr.get("items", [])
        scenes.append(
            {
                "scene": scene_dir.name,
                "status": quality.get("status"),
                "warnings": len(quality.get("warnings", [])),
                "errors": len(quality.get("errors", [])),
                "ocr_pass": sum(1 for item in ocr_items if item.get("pass")),
                "ocr_total": len(ocr_items),
                "visual_qa_status": visual_qa.get("status", "missing"),
                "visual_qa_warnings": len(visual_qa.get("warnings", [])),
                "aesthetic_status": aesthetic_qa.get("status", "missing"),
                "aesthetic_score": aesthetic_qa.get("score", "n/a"),
                "vlm_retry_target": vlm_qa.get("retry_target", "disabled"),
                "vlm_reason": vlm_qa.get("reason", "n/a"),
                "fusion_backend": fusion_report.get("backend", "missing"),
                "fusion_qa_status": fusion_qa.get("status", "missing"),
                "fusion_qa_mode": fusion_qa.get("mode", "missing"),
                "fusion_retry_target": fusion_qa.get("retry_target", "none"),
                "quality_report": str(quality_path),
                "visual_qa": str(visual_qa_path) if visual_qa_path is not None else "missing",
                "aesthetic_qa": str(aesthetic_qa_path) if aesthetic_qa_path is not None else "missing",
                "vlm_qa": str(vlm_qa_path) if vlm_qa_path is not None else "missing",
                "fusion_report": str(fusion_report_path) if fusion_report_path.exists() else "missing",
                "fusion_qa": str(fusion_qa_path) if fusion_qa_path.exists() else "missing",
                "final_poster": str(final_poster_path) if final_poster_path is not None else "missing",
            }
        )
    agent_trace_path = run_dir / "agent_trace.json"
    run_summary_path = run_dir / "run_summary.json"
    return {
        "run_dir": str(run_dir),
        "run_id": output.get("run_id", run_dir.name),
        "agent_trace": str(agent_trace_path) if agent_trace_path.exists() else "missing",
        "run_summary": _load(run_summary_path) if run_summary_path.exists() else {},
        "scenes": scenes,
    }


def main() -> int:
    args = parse_args()
    summaries = [summarize_run(Path(path)) for path in args.paths]
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
