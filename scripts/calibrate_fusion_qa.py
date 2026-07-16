#!/usr/bin/env python3
"""Calibrate Fusion QA proxies with out-of-fold human-label evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
from typing import Any


METRIC_DEFINITIONS: dict[str, tuple[str, tuple[str, ...], str]] = {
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
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate BrandScene Fusion QA thresholds")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("configs/fusion_qa_thresholds.json"))
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--minimum-recall", type=float, default=0.80)
    parser.add_argument("--minimum-precision", type=float, default=0.70)
    parser.add_argument("--minimum-class-count", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--allow-partial", action="store_true")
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


def _label_to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "yes":
            return True
        if normalized == "no":
            return False
    return None


def _precision_recall_f1(labels: list[bool], predictions: list[bool]) -> tuple[float, float, float]:
    true_positive = sum(label and prediction for label, prediction in zip(labels, predictions))
    false_positive = sum(not label and prediction for label, prediction in zip(labels, predictions))
    false_negative = sum(label and not prediction for label, prediction in zip(labels, predictions))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def _predict(values: list[float], threshold: float, issue_when: str) -> list[bool]:
    if issue_when == "high":
        return [value > threshold for value in values]
    return [value < threshold for value in values]


def _calibrate(
    values: list[float],
    labels: list[bool],
    *,
    issue_when: str,
    minimum_recall: float,
) -> dict[str, float] | None:
    if len(values) < 4 or len(set(labels)) < 2 or len(set(values)) < 2:
        return None
    unique = sorted(set(values))
    candidates = [
        unique[0] - 1e-6,
        *[(left + right) / 2.0 for left, right in zip(unique, unique[1:])],
        unique[-1] + 1e-6,
    ]
    scored = []
    for threshold in candidates:
        precision, recall, f1 = _precision_recall_f1(
            labels, _predict(values, threshold, issue_when)
        )
        scored.append(
            {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1}
        )
    eligible = [item for item in scored if item["recall"] >= minimum_recall]
    selected = max(eligible or scored, key=lambda item: (item["f1"], item["recall"], item["precision"]))
    return {key: round(float(value), 6) for key, value in selected.items()}


def _value(report: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = report.get("checks", {})
    for key in path:
        value = value[key]
    return float(value)


def _stratified_folds(labels: list[bool], fold_count: int, seed: int) -> list[list[int]]:
    positives = [index for index, label in enumerate(labels) if label]
    negatives = [index for index, label in enumerate(labels) if not label]
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    folds = [[] for _ in range(fold_count)]
    for group in (positives, negatives):
        for offset, index in enumerate(group):
            folds[offset % fold_count].append(index)
    return folds


def _bootstrap_ci(
    labels: list[bool], predictions: list[bool], *, samples: int, seed: int
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    observed: dict[str, list[float]] = {"precision": [], "recall": [], "f1": []}
    for _ in range(samples):
        indices = [rng.randrange(len(labels)) for _ in labels]
        sampled_labels = [labels[index] for index in indices]
        if len(set(sampled_labels)) < 2:
            continue
        sampled_predictions = [predictions[index] for index in indices]
        values = _precision_recall_f1(sampled_labels, sampled_predictions)
        for name, value in zip(("precision", "recall", "f1"), values):
            observed[name].append(value)

    def interval(values: list[float]) -> list[float]:
        if not values:
            return [0.0, 0.0]
        ordered = sorted(values)
        low = ordered[int(0.025 * (len(ordered) - 1))]
        high = ordered[int(0.975 * (len(ordered) - 1))]
        return [round(low, 6), round(high, 6)]

    return {name: interval(values) for name, values in observed.items()}


def _oof_evaluate(
    values: list[float],
    labels: list[bool],
    *,
    issue_when: str,
    minimum_recall: float,
    fold_count: int,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any] | None:
    folds = _stratified_folds(labels, fold_count, seed)
    predictions: list[bool | None] = [None] * len(labels)
    thresholds = []
    for validation_indices in folds:
        validation = set(validation_indices)
        training_indices = [index for index in range(len(labels)) if index not in validation]
        fit = _calibrate(
            [values[index] for index in training_indices],
            [labels[index] for index in training_indices],
            issue_when=issue_when,
            minimum_recall=minimum_recall,
        )
        if fit is None:
            return None
        thresholds.append(fit["threshold"])
        fold_values = [values[index] for index in validation_indices]
        for index, prediction in zip(validation_indices, _predict(fold_values, fit["threshold"], issue_when)):
            predictions[index] = prediction
    if any(value is None for value in predictions):
        return None
    complete_predictions = [bool(value) for value in predictions]
    precision, recall, f1 = _precision_recall_f1(labels, complete_predictions)
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fold_thresholds": [round(value, 6) for value in thresholds],
        "confidence_interval_95": _bootstrap_ci(
            labels, complete_predictions, samples=bootstrap_samples, seed=seed
        ),
    }


def _human_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    preferences = [str(row.get("preference")) for row in rows if row.get("preference") in {"v1", "v2", "tie"}]
    v2_wins = preferences.count("v2")
    v1_wins = preferences.count("v1")
    ties = preferences.count("tie")
    naturalness = [
        int(row["overall_natural"])
        for row in rows
        if isinstance(row.get("overall_natural"), (int, float)) and 1 <= int(row["overall_natural"]) <= 5
    ]
    identity = [_label_to_bool(row.get("identity_changed")) for row in rows]
    identity_known = [value for value in identity if value is not None]
    return {
        "study_type": "internal_human_review",
        "labeled_case_count": len(preferences),
        "preference": {
            "v2_wins": v2_wins,
            "v1_wins": v1_wins,
            "ties": ties,
            "v2_win_rate_non_ties": round(v2_wins / max(1, v2_wins + v1_wins), 6),
            "tie_adjusted_v2_score": round((v2_wins + 0.5 * ties) / max(1, len(preferences)), 6),
        },
        "v2_naturalness_mean": round(statistics.mean(naturalness), 4) if naturalness else None,
        "identity_preservation_rate": round(
            sum(value is False for value in identity_known) / max(1, len(identity_known)), 6
        ),
    }


def main() -> int:
    args = parse_args()
    payload = _load_json(args.labels)
    rows = payload.get("labels", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise SystemExit("labels file must be a list or an object with a labels list")
    required_fields = {
        "edge_halo",
        "floating",
        "lighting_mismatch",
        "shadow_issue",
        "identity_changed",
        "overall_natural",
        "preference",
    }
    incomplete = [
        str(row.get("case_id", row.get("product_id", index)))
        for index, row in enumerate(rows)
        if not isinstance(row, dict)
        or any(row.get(field) is None for field in required_fields)
    ]
    if incomplete and not args.allow_partial:
        raise SystemExit(
            f"human review is incomplete for {len(incomplete)} cases; finish labeling or use --allow-partial: {incomplete[:8]}"
        )

    samples = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        qa_path = _qa_path(row, args.labels)
        if not qa_path.exists():
            raise FileNotFoundError(f"fusion QA report does not exist: {qa_path}")
        samples.append((row, _load_json(qa_path), str(qa_path)))

    thresholds: dict[str, float] = {"core_lock_ratio_min": 0.95}
    activated: dict[str, Any] = {}
    evaluated: dict[str, Any] = {}
    skipped: dict[str, Any] = {}
    for metric_index, (threshold_key, (label_key, value_path, issue_when)) in enumerate(METRIC_DEFINITIONS.items()):
        selected = []
        for row, report, path in samples:
            label = _label_to_bool(row.get(label_key))
            if label is not None:
                selected.append((label, report, path))
        values = [_value(report, value_path) for _, report, _ in selected]
        labels = [label for label, _, _ in selected]
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count
        base = {
            "label": label_key,
            "issue_when": issue_when,
            "sample_count": len(labels),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "kind": "human_calibrated_diagnostic_proxy",
        }
        if positive_count < args.minimum_class_count or negative_count < args.minimum_class_count:
            skipped[threshold_key] = {
                **base,
                "reason": "insufficient_class_support",
                "minimum_class_count": args.minimum_class_count,
            }
            continue
        if len(set(values)) < 4 or max(values) - min(values) < 1e-6:
            skipped[threshold_key] = {**base, "reason": "diagnostic_feature_has_insufficient_variation"}
            continue
        oof = _oof_evaluate(
            values,
            labels,
            issue_when=issue_when,
            minimum_recall=args.minimum_recall,
            fold_count=args.folds,
            seed=args.seed + metric_index,
            bootstrap_samples=args.bootstrap_samples,
        )
        final_fit = _calibrate(
            values,
            labels,
            issue_when=issue_when,
            minimum_recall=args.minimum_recall,
        )
        if oof is None or final_fit is None:
            skipped[threshold_key] = {**base, "reason": "cross_validation_fit_failed"}
            continue
        result = {**base, "oof": oof, "final_fit_all_labels": final_fit}
        qualifies = oof["precision"] >= args.minimum_precision and oof["recall"] >= args.minimum_recall
        result["activated_for_routing"] = qualifies
        evaluated[threshold_key] = result
        if qualifies:
            thresholds[threshold_key] = final_fit["threshold"]
            activated[threshold_key] = result
        else:
            skipped[threshold_key] = {
                **base,
                "reason": "oof_acceptance_threshold_not_met",
                "oof": oof,
            }

    metrics_output = args.metrics_output or args.output.with_name("evaluation_oof_metrics.json")
    metrics_payload = {
        "schema_version": 2,
        "source_labels": str(args.labels.resolve()),
        "sample_count": len(samples),
        "protocol": {
            "folds": args.folds,
            "minimum_class_count": args.minimum_class_count,
            "minimum_precision": args.minimum_precision,
            "minimum_recall": args.minimum_recall,
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
        },
        "human_evaluation": _human_summary(rows),
        "evaluated_metrics": evaluated,
        "activated_metrics": activated,
        "skipped": skipped,
    }
    output = {
        "schema_version": 2,
        "source_labels": str(args.labels.resolve()),
        "sample_count": len(samples),
        "thresholds": thresholds,
        "fixed_invariants": {"core_lock_ratio_min": 0.95},
        "calibration_metrics": activated,
        "metrics_report": str(metrics_output.resolve()),
        "note": "Only OOF-qualified diagnostic proxies are activated; perceptual labels remain ground truth.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_output.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if activated else 2


if __name__ == "__main__":
    raise SystemExit(main())
