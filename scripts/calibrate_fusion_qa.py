#!/usr/bin/env python3
"""Calibrate Fusion QA thresholds from human-reviewed artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate BrandScene Fusion QA thresholds")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/fusion_qa_thresholds.json"),
    )
    parser.add_argument("--minimum-recall", type=float, default=0.80)
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _qa_path(row: dict[str, Any], labels_path: Path) -> Path:
    if row.get("fusion_qa_path"):
        path = Path(str(row["fusion_qa_path"]))
    elif row.get("artifacts_dir"):
        path = Path(str(row["artifacts_dir"])) / "fusion_qa.json"
    else:
        raise ValueError("each label row needs fusion_qa_path or artifacts_dir")
    if not path.is_absolute():
        path = labels_path.parent / path
    return path.resolve()


def _precision_recall_f1(labels: list[bool], predictions: list[bool]) -> tuple[float, float, float]:
    true_positive = sum(label and prediction for label, prediction in zip(labels, predictions))
    false_positive = sum(not label and prediction for label, prediction in zip(labels, predictions))
    false_negative = sum(label and not prediction for label, prediction in zip(labels, predictions))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def _calibrate(
    values: list[float],
    labels: list[bool],
    *,
    issue_when: str,
    minimum_recall: float,
) -> dict[str, float] | None:
    if len(values) < 4 or len(set(labels)) < 2:
        return None
    unique = sorted(set(values))
    candidates = [unique[0] - 1e-6, *[(a + b) / 2.0 for a, b in zip(unique, unique[1:])], unique[-1] + 1e-6]
    scored = []
    for threshold in candidates:
        predictions = [value > threshold for value in values] if issue_when == "high" else [value < threshold for value in values]
        precision, recall, f1 = _precision_recall_f1(labels, predictions)
        scored.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    eligible = [item for item in scored if item["recall"] >= minimum_recall]
    selected = max(eligible or scored, key=lambda item: (item["f1"], item["recall"], item["precision"]))
    return {key: round(float(value), 6) for key, value in selected.items()}


def _value(report: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = report.get("checks", {})
    for key in path:
        value = value[key]
    return float(value)


def main() -> int:
    args = parse_args()
    payload = _load_json(args.labels)
    rows = payload.get("labels", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise SystemExit("labels file must be a list or an object with a labels list")

    samples = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        qa_path = _qa_path(row, args.labels)
        if not qa_path.exists():
            raise FileNotFoundError(f"fusion QA report does not exist: {qa_path}")
        samples.append((row, _load_json(qa_path), str(qa_path)))

    definitions: dict[str, tuple[str, tuple[str, ...], str]] = {
        "edge_halo_max": ("edge_halo", ("edge_halo", "score"), "high"),
        "boundary_sharpness_mismatch_max": (
            "edge_halo",
            ("boundary_sharpness_mismatch", "score"),
            "high",
        ),
        "lighting_delta_l_max": ("lighting_mismatch", ("lighting_mismatch", "delta_l"), "high"),
        "lighting_delta_ab_max": ("lighting_mismatch", ("lighting_mismatch", "delta_ab"), "high"),
        "lighting_gradient_mismatch_max": (
            "lighting_mismatch",
            ("lighting_mismatch", "gradient_mismatch"),
            "high",
        ),
        "contact_gap_px_max": ("floating", ("support_alignment", "contact_gap_px"), "high"),
        "support_confidence_min": (
            "floating",
            ("support_alignment", "support_confidence"),
            "low",
        ),
        "support_overlap_min": (
            "floating",
            ("support_alignment", "horizontal_overlap_ratio"),
            "low",
        ),
        "contact_coverage_min": (
            "shadow_issue",
            ("shadow_alignment", "contact_coverage"),
            "low",
        ),
        "core_lock_ratio_min": (
            "identity_changed",
            ("identity_protection", "core_lock_ratio"),
            "low",
        ),
    }

    thresholds = {}
    metrics = {}
    skipped = {}
    for threshold_key, (label_key, value_path, issue_when) in definitions.items():
        selected = [item for item in samples if isinstance(item[0].get(label_key), bool)]
        values = [_value(report, value_path) for _, report, _ in selected]
        labels = [bool(row[label_key]) for row, _, _ in selected]
        calibrated = _calibrate(
            values,
            labels,
            issue_when=issue_when,
            minimum_recall=float(args.minimum_recall),
        )
        if calibrated is None:
            skipped[threshold_key] = {
                "reason": "needs_at_least_four_samples_with_positive_and_negative_labels",
                "sample_count": len(selected),
            }
            continue
        thresholds[threshold_key] = calibrated["threshold"]
        metrics[threshold_key] = {
            **calibrated,
            "label": label_key,
            "issue_when": issue_when,
            "sample_count": len(selected),
        }

    output = {
        "schema_version": 1,
        "source_labels": str(args.labels.resolve()),
        "sample_count": len(samples),
        "minimum_recall": float(args.minimum_recall),
        "thresholds": thresholds,
        "calibration_metrics": metrics,
        "skipped": skipped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if thresholds else 1


if __name__ == "__main__":
    raise SystemExit(main())
