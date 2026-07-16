#!/usr/bin/env python3
"""Rerun fusion on existing BrandScene backgrounds without invoking FLUX."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config
from brandscene.fusion_qa import (
    build_fusion_qa_report,
    evaluate_refine_acceptance,
    report_penalty,
    retry_options,
)
from brandscene.fusion_v2 import FusionOptions, core_mask, harmonize_product, powerpaint_edit_mask
from brandscene.human_eval import (
    build_review_manifest,
    empty_labels,
    materialize_blind_assets,
    save_labels,
)
from brandscene.poster_renderer import render_poster_text
from brandscene.powerpaint_backend import PowerPaintPersistentBackend
from brandscene.schemas import scene_layout_from_dict, to_jsonable


DEVELOPMENT_PRODUCTS = ["7148pib2sul", "81fgb2jakzl", "61steru2hrl", "71utl6x0zfl"]
CATEGORY_SUFFIXES = {
    "clean_studio": "清爽呈现 重点突出",
    "daily_lifestyle": "日常灵感 自然融入",
    "gift": "礼赠心意 精致呈现",
    "social_media": "镜头感出片 一眼种草",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate identity-safe Fusion v2 on existing backgrounds")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("outputs/runs"),
    )
    parser.add_argument(
        "--product-manifest",
        type=Path,
        default=ROOT / "examples" / "products.json",
    )
    parser.add_argument("--product-ids", default=",".join(DEVELOPMENT_PRODUCTS))
    parser.add_argument("--ad-categories", default=",".join(CATEGORY_SUFFIXES))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--calibration-50", action="store_true")
    selection.add_argument("--all-200", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/fusion_v2_eval"),
    )
    parser.add_argument("--thresholds", type=Path, default=ROOT / "configs/fusion_qa_thresholds.json")
    parser.add_argument("--powerpaint-policy", choices=["never", "on_fail", "always"], default="never")
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--acceptance-report", type=Path, default=None)
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_ids(path: Path) -> list[str]:
    payload = _load_json(path)
    products = payload.get("products", payload) if isinstance(payload, dict) else payload
    return [str(item["id"]) for item in products if isinstance(item, dict) and item.get("id")]


def _categories(value: str) -> list[str]:
    result = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in result if item not in CATEGORY_SUFFIXES]
    if unknown:
        raise SystemExit(f"unknown categories: {unknown}")
    return result


def _latest_sources(runs_root: Path) -> dict[tuple[str, str], Path]:
    latest: dict[tuple[str, str], tuple[float, Path]] = {}
    for input_path in runs_root.glob("202*/input.json"):
        run_dir = input_path.parent
        scene_dir = run_dir / "scenes" / "scene_001"
        required = [scene_dir / "background.png", scene_dir / "layout.json", scene_dir / "final_poster.png"]
        if not all(path.exists() and path.stat().st_size > 0 for path in required):
            continue
        try:
            payload = _load_json(input_path)
        except Exception:
            continue
        product_image = payload.get("product_image")
        if not product_image:
            continue
        product_id = Path(str(product_image)).stem
        campaign = str(payload.get("campaign_prompt", ""))
        category = next((key for key, suffix in CATEGORY_SUFFIXES.items() if suffix in campaign), None)
        if category is None:
            continue
        modified = (scene_dir / "final_poster.png").stat().st_mtime
        key = (product_id, category)
        if key not in latest or modified > latest[key][0]:
            latest[key] = (modified, run_dir)
    return {key: value[1] for key, value in latest.items()}


def _save_artifacts(case_dir: Path, artifacts: dict[str, Image.Image]) -> None:
    fusion_dir = case_dir / "fusion"
    fusion_dir.mkdir(parents=True, exist_ok=True)
    for name, image in artifacts.items():
        image.save(fusion_dir / name)


def _contact_sheet(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    tile = 320
    label_height = 34
    canvas = Image.new("RGB", (tile * 2, (tile + label_height) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        top = index * (tile + label_height)
        v1 = Image.open(row["v1_final"]).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        v2 = Image.open(row["v2_final"]).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(v1, (0, top))
        canvas.paste(v2, (tile, top))
        label = f"{row['product_id']} | {row['category']} | v1 left / v2 right"
        draw.text((8, top + tile + 8), label, fill=(20, 20, 20), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return float(ordered[index])


def main() -> int:
    args = parse_args()
    if args.all_200:
        if args.acceptance_report is None or not args.acceptance_report.exists():
            raise SystemExit("--all-200 requires a passing --acceptance-report from the frozen 50-case review")
        acceptance = _load_json(args.acceptance_report)
        if acceptance.get("status") != "pass":
            raise SystemExit(
                f"fusion acceptance is not passing: {acceptance.get('status')} {acceptance.get('failures', [])}"
            )
    product_ids = _manifest_ids(args.product_manifest) if (args.all_200 or args.calibration_50) else [
        item.strip() for item in args.product_ids.split(",") if item.strip()
    ]
    categories = _categories(args.ad_categories)
    sources = _latest_sources(args.runs_root)
    if args.calibration_50:
        requested = [
            (product_id, categories[index % len(categories)])
            for index, product_id in enumerate(product_ids)
        ]
    else:
        requested = [(product_id, category) for product_id in product_ids for category in categories]
    if args.limit is not None:
        requested = requested[: max(0, args.limit)]

    missing = [key for key in requested if key not in sources]
    if missing:
        raise SystemExit(f"missing existing background/layout artifacts for {len(missing)} cases: {missing[:12]}")

    run_id = datetime.now().strftime("fusion_v2_%Y%m%d-%H%M%S")
    output_root = args.output_root / run_id
    output_root.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    config.gpu_id = args.gpu_id
    config.background_backend = "mock"
    config.flux_execution_mode = "subprocess"
    config.fusion_qa_thresholds_path = args.thresholds
    powerpaint = PowerPaintPersistentBackend(config) if args.powerpaint_policy != "never" else None

    summary_rows = []
    label_rows = []
    for index, key in enumerate(requested, start=1):
        product_id, category = key
        source_run = sources[key]
        source_scene = source_run / "scenes" / "scene_001"
        input_payload = _load_json(source_run / "input.json")
        layout = scene_layout_from_dict(_load_json(source_scene / "layout.json"))
        product_image = str(input_payload["product_image"])
        background = Image.open(source_scene / "background.png").convert("RGB")
        case_dir = output_root / f"{index:03d}_{product_id}_{category}"
        case_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source_scene / "background.png", case_dir / "background.png")
        shutil.copy2(source_scene / "final_poster.png", case_dir / "v1_final.png")
        if (source_scene / "product_composite.png").exists():
            shutil.copy2(source_scene / "product_composite.png", case_dir / "v1_composite.png")

        deterministic_started = time.perf_counter()
        result = harmonize_product(background, layout, product_image)
        deterministic_seconds = time.perf_counter() - deterministic_started
        qa = build_fusion_qa_report(
            result=result,
            background=background,
            thresholds_path=args.thresholds,
        )
        deterministic_retry_report: dict[str, Any] | None = None
        if qa.get("calibrated") and qa.get("status") == "fail" and qa.get("retry_target") != "identity_protection":
            retry_option = retry_options(qa, FusionOptions())
            if retry_option != FusionOptions():
                retry_result = harmonize_product(
                    background, layout, product_image, options=retry_option
                )
                retry_qa = build_fusion_qa_report(
                    result=retry_result,
                    background=background,
                    thresholds_path=args.thresholds,
                )
                accepted_retry = report_penalty(retry_qa) < report_penalty(qa)
                deterministic_retry_report = {
                    "attempt": 1,
                    "target": qa.get("retry_target"),
                    "options": to_jsonable(retry_option),
                    "accepted": accepted_retry,
                    "baseline_penalty": report_penalty(qa),
                    "candidate_penalty": report_penalty(retry_qa),
                    "qa": retry_qa,
                }
                if accepted_retry:
                    result = retry_result
                    qa = retry_qa
        powerpaint_report: dict[str, Any] = {"status": "not_requested"}
        should_refine = args.powerpaint_policy == "always" or (
            args.powerpaint_policy == "on_fail" and qa.get("calibrated") and qa.get("status") == "fail"
        )
        if should_refine and powerpaint is not None:
            candidate, powerpaint_report, powerpaint_artifacts = powerpaint.refine(
                deterministic=result.image,
                edit_mask=powerpaint_edit_mask(result),
                core_mask=core_mask(result),
                bbox=result.geometry["global_bbox"],
                output_dir=case_dir / "fusion",
                seed=42 + index,
            )
            candidate_result = replace(result, image=candidate)
            candidate_qa = build_fusion_qa_report(
                result=candidate_result,
                background=background,
                thresholds_path=args.thresholds,
                core_lock_ratio=float(powerpaint_report.get("core_lock_ratio", 1.0) or 0.0),
            )
            acceptance = evaluate_refine_acceptance(
                baseline_report=qa,
                candidate_report=candidate_qa,
                backend_status=str(powerpaint_report.get("status", "missing")),
                core_lock_ratio=float(powerpaint_report.get("core_lock_ratio", 0.0)),
            )
            accepted = bool(acceptance["accepted"])
            powerpaint_report.update(acceptance)
            powerpaint_report["candidate_qa"] = candidate_qa
            result.artifacts.update(powerpaint_artifacts)
            if accepted:
                result = candidate_result
                qa = candidate_qa

        result.report["fill_refine"] = powerpaint_report
        if deterministic_retry_report is not None:
            (case_dir / "fusion_retry_1.json").write_text(
                json.dumps(deterministic_retry_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        _save_artifacts(case_dir, result.artifacts)
        result.image.save(case_dir / "v2_composite.png")
        v2_final, text_report = render_poster_text(
            result.image,
            layout,
            config.poster_font_path,
            draw_boxes=False,
            underlay=True,
            underlay_style="poster",
        )
        v2_final.save(case_dir / "v2_final.png")
        (case_dir / "fusion_report.json").write_text(
            json.dumps(to_jsonable(result.report), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (case_dir / "fusion_qa.json").write_text(
            json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (case_dir / "case.json").write_text(
            json.dumps(
                {
                    "product_id": product_id,
                    "category": category,
                    "source_run": str(source_run),
                    "product_image": product_image,
                    "text_report": text_report,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        summary_rows.append(
            {
                "product_id": product_id,
                "category": category,
                "source_run": str(source_run),
                "case_dir": str(case_dir),
                "v1_final": str(case_dir / "v1_final.png"),
                "v2_final": str(case_dir / "v2_final.png"),
                "fusion_qa_status": qa.get("status"),
                "fusion_qa_mode": qa.get("mode"),
                "penalty": report_penalty(qa),
                "deterministic_seconds": round(deterministic_seconds, 4),
                "support_source": result.report.get("placement", {}).get("source"),
                "support_confidence": result.report.get("placement", {}).get("confidence"),
                "support_overlap": result.report.get("placement", {}).get("horizontal_overlap_ratio"),
                "layout_retry": result.report.get("placement", {}).get("layout_retry", False),
                "powerpaint_status": powerpaint_report.get("status"),
                "powerpaint_accepted": powerpaint_report.get("accepted", False),
                "deterministic_retry_accepted": bool(
                    deterministic_retry_report and deterministic_retry_report.get("accepted")
                ),
                "final_disposition": "manual_review" if qa.get("status") == "fail" else qa.get("status"),
            }
        )
        label_rows.append(
            {
                "product_id": product_id,
                "category": category,
                "fusion_qa_path": str(case_dir / "fusion_qa.json"),
                "edge_halo": None,
                "floating": None,
                "lighting_mismatch": None,
                "shadow_issue": None,
                "identity_changed": None,
                "overall_natural": None,
                "blind_preference": None,
                "preference": None,
            }
        )

    if powerpaint is not None:
        powerpaint.close()
    summary = {
        "run_id": run_id,
        "case_count": len(summary_rows),
        "all_200": bool(args.all_200),
        "calibration_50": bool(args.calibration_50),
        "thresholds": str(args.thresholds),
        "powerpaint_policy": args.powerpaint_policy,
        "cases": summary_rows,
    }
    deterministic_times = [float(row["deterministic_seconds"]) for row in summary_rows]
    qa_status_counts: dict[str, int] = {}
    powerpaint_status_counts: dict[str, int] = {}
    for row in summary_rows:
        qa_status = str(row.get("fusion_qa_status", "missing"))
        qa_status_counts[qa_status] = qa_status_counts.get(qa_status, 0) + 1
        powerpaint_status = str(row.get("powerpaint_status", "not_requested"))
        powerpaint_status_counts[powerpaint_status] = powerpaint_status_counts.get(powerpaint_status, 0) + 1
    metrics = {
        "case_count": len(summary_rows),
        "fusion_qa_calibrated": any(
            str(row.get("fusion_qa_mode", "")).startswith("calibrated")
            for row in summary_rows
        ),
        "qa_status_counts": qa_status_counts,
        "deterministic_seconds": {
            "mean": round(sum(deterministic_times) / max(1, len(deterministic_times)), 4),
            "p95": round(_percentile(deterministic_times, 0.95), 4),
            "max": round(max(deterministic_times, default=0.0), 4),
        },
        "support_signals": {
            "layout_retry_count": sum(bool(row.get("layout_retry")) for row in summary_rows),
            "low_overlap_count_below_0_35": sum(
                float(row.get("support_overlap") or 0.0) < 0.35 for row in summary_rows
            ),
            "fallback_count": sum(row.get("support_source") == "bbox_fallback" for row in summary_rows),
        },
        "powerpaint": {
            "status_counts": powerpaint_status_counts,
            "accepted_count": sum(bool(row.get("powerpaint_accepted")) for row in summary_rows),
            "call_rate": round(
                sum(row.get("powerpaint_status") != "not_requested" for row in summary_rows)
                / max(1, len(summary_rows)),
                4,
            ),
        },
        "deterministic_retry": {
            "accepted_count": sum(bool(row.get("deterministic_retry_accepted")) for row in summary_rows)
        },
    }
    failure_taxonomy = {
        "schema_version": 1,
        "note": "Pre-calibration signals; human labels remain the source of truth.",
        "support_alignment": {
            "layout_retry": [
                row for row in summary_rows if bool(row.get("layout_retry"))
            ],
            "horizontal_overlap_below_0_35": [
                row
                for row in summary_rows
                if float(row.get("support_overlap") or 0.0) < 0.35
            ],
            "bbox_fallback": [
                row for row in summary_rows if row.get("support_source") == "bbox_fallback"
            ],
        },
        "fusion_qa_fail": [
            row for row in summary_rows if row.get("fusion_qa_status") == "fail"
        ],
        "powerpaint_rejected": [
            row
            for row in summary_rows
            if row.get("powerpaint_status") == "completed"
            and not bool(row.get("powerpaint_accepted"))
        ],
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    review_manifest = materialize_blind_assets(build_review_manifest(output_root))
    (output_root / "review_manifest.json").write_text(
        json.dumps(review_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    review_labels = empty_labels(review_manifest)
    save_labels(output_root / "human_labels.json", review_labels)
    (output_root / "human_labels_template.json").write_text(
        json.dumps(review_labels, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_root / "fusion_qa_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_root / "powerpaint_refine_cases.json").write_text(
        json.dumps(
            [row for row in summary_rows if row.get("powerpaint_status") != "not_requested"],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output_root / "fusion_failure_taxonomy.json").write_text(
        json.dumps(failure_taxonomy, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _contact_sheet(summary_rows, output_root / "before_after_contact_sheet.jpg")
    shutil.copy2(
        output_root / "before_after_contact_sheet.jpg",
        output_root / "before_after_v2_contact_sheet.jpg",
    )
    print(json.dumps({"output_root": str(output_root), "case_count": len(summary_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
