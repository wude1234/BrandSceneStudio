#!/usr/bin/env python3
"""Build final-poster QA and commitments for an archived Fusion evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.aesthetic_qa import build_aesthetic_qa_report
from brandscene.commitments import build_commitment_report, build_generation_spec
from brandscene.image_backend import make_mask
from brandscene.ocr import run_ocr_text_checks
from brandscene.quality import build_scene_quality_report
from brandscene.schemas import PipelineInput, scene_layout_from_dict
from brandscene.visual_qa import build_visual_qa_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill commitments for a frozen Fusion evaluation")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _request(payload: dict[str, Any]) -> PipelineInput:
    allowed = PipelineInput.__dataclass_fields__
    return PipelineInput(**{key: value for key, value in payload.items() if key in allowed})


def main() -> int:
    args = parse_args()
    eval_root = args.eval_root.resolve()
    summary_path = eval_root / "summary.json"
    summary = _load(summary_path)
    specs = []
    reports = []
    for row in summary.get("cases", []):
        case_dir = eval_root / Path(str(row["case_dir"])).name
        case = _load(case_dir / "case.json")
        source_run = Path(str(case["source_run"]))
        source_scene = source_run / "scenes" / "scene_001"
        request = _request(_load(source_run / "input.json"))
        layout = scene_layout_from_dict(_load(source_scene / "layout.json"))
        if args.resume and (case_dir / "commitments.json").exists() and (case_dir / "generation_spec.json").exists():
            if not args.skip_ocr and not (case_dir / "ocr_report_v1.json").exists():
                v1_ocr = run_ocr_text_checks(
                    Image.open(case_dir / "v1_final.png").convert("RGB"), layout
                )
                (case_dir / "ocr_report_v1.json").write_text(
                    json.dumps(v1_ocr, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            spec = _load(case_dir / "generation_spec.json")
            commitments = _load(case_dir / "commitments.json")
            row["commitment_status"] = commitments["overall_status"]
            row["entity_gate_passed"] = commitments["entity_gate_passed"]
            specs.append(spec)
            reports.append(commitments)
            continue
        layout_quality = _load(source_scene / "layout_quality.json")
        background = Image.open(case_dir / "background.png").convert("RGB")
        final = Image.open(case_dir / "v2_final.png").convert("RGB")
        mask = make_mask(background.size, layout.product.bbox)
        ocr_report = None if args.skip_ocr else run_ocr_text_checks(final, layout)
        ocr_report_v1 = (
            None
            if args.skip_ocr
            else run_ocr_text_checks(
                Image.open(case_dir / "v1_final.png").convert("RGB"), layout
            )
        )
        quality = build_scene_quality_report(
            request=request,
            layout=layout,
            layout_quality=layout_quality,
            mask=mask,
            text_report=case.get("text_report", []),
            ocr_report=ocr_report,
        )
        visual = build_visual_qa_report(
            request=request, layout=layout, final=final, background=background
        )
        aesthetic = build_aesthetic_qa_report(
            request=request,
            layout=layout,
            final=final,
            quality_report=quality,
            visual_qa_report=visual,
        )
        spec = build_generation_spec(request, layout)
        commitments = build_commitment_report(
            request=request,
            layout=layout,
            layout_quality=layout_quality,
            fusion_report=_load(case_dir / "fusion_report.json"),
            fusion_qa_report=_load(case_dir / "fusion_qa.json"),
            quality_report=quality,
            visual_qa_report=visual,
            aesthetic_report=aesthetic,
        )
        artifacts = {
            "generation_spec.json": spec,
            "quality_report.json": quality,
            "visual_qa.json": visual,
            "aesthetic_qa.json": aesthetic,
            "commitments.json": commitments,
        }
        if ocr_report is not None:
            artifacts["ocr_report.json"] = ocr_report
        if ocr_report_v1 is not None:
            artifacts["ocr_report_v1.json"] = ocr_report_v1
        for name, payload in artifacts.items():
            (case_dir / name).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        row["commitment_status"] = commitments["overall_status"]
        row["entity_gate_passed"] = commitments["entity_gate_passed"]
        specs.append(spec)
        reports.append(commitments)
        if len(reports) % 5 == 0:
            print(json.dumps({"completed": len(reports), "total": len(summary.get("cases", []))}), flush=True)

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (eval_root / "generation_spec.json").write_text(
        json.dumps({"schema_version": 1, "scenes": specs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (eval_root / "commitments.json").write_text(
        json.dumps({"schema_version": 1, "scenes": reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    result = {
        "case_count": len(reports),
        "pass": sum(item["overall_status"] == "pass" for item in reports),
        "manual_review": sum(item["overall_status"] == "manual_review" for item in reports),
        "fail": sum(item["overall_status"] == "fail" for item in reports),
        "ocr_enabled": not args.skip_ocr,
    }
    def ocr_stats(name: str) -> dict[str, Any]:
        case_reports = []
        for row in summary.get("cases", []):
            path = eval_root / Path(str(row["case_dir"])).name / name
            if path.exists():
                case_reports.append(_load(path))
        items = [item for report in case_reports for item in report.get("items", [])]
        return {
            "available_case_count": sum(report.get("available") is True for report in case_reports),
            "all_text_pass_case_count": sum(
                report.get("available") is True
                and all(item.get("pass") is True for item in report.get("items", []))
                for report in case_reports
            ),
            "text_item_pass_count": sum(item.get("pass") is True for item in items),
            "text_item_count": len(items),
        }

    timing = _load(eval_root / "fusion_qa_metrics.json") if (eval_root / "fusion_qa_metrics.json").exists() else {}
    automated_metrics = {
        "schema_version": 1,
        "case_count": len(reports),
        "identity_hard_pass_count": sum(
            next(
                item["status"] == "pass"
                for item in report["commitments"]
                if item["id"] == "identity.product_locked"
            )
            for report in reports
        ),
        "entity_gate_pass_count": sum(report["entity_gate_passed"] for report in reports),
        "ocr": {"v1": ocr_stats("ocr_report_v1.json"), "v2": ocr_stats("ocr_report.json")},
        "deterministic_seconds": timing.get("deterministic_seconds", {}),
    }
    (eval_root / "evaluation_automated_metrics.json").write_text(
        json.dumps(automated_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    result["automated_metrics"] = automated_metrics
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
