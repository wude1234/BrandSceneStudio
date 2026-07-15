#!/usr/bin/env python3
"""Analyze Fusion v2 evaluation artifacts without rerunning image models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = {
    "edge_halo": ("edge_halo", "score"),
    "edge_residual": ("edge_halo", "blend_residual"),
    "boundary_sharpness": ("boundary_sharpness_mismatch", "score"),
    "lighting_delta_l": ("lighting_mismatch", "delta_l"),
    "lighting_delta_ab": ("lighting_mismatch", "delta_ab"),
    "lighting_gradient_mismatch": ("lighting_mismatch", "gradient_mismatch"),
    "support_confidence": ("support_alignment", "support_confidence"),
    "support_overlap": ("support_alignment", "horizontal_overlap_ratio"),
    "horizontal_shift_abs": ("support_alignment", "horizontal_shift_px"),
    "contact_gap_px": ("support_alignment", "contact_gap_px"),
    "contact_coverage": ("shadow_alignment", "contact_coverage"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a Fusion v2 evaluation directory")
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    result = {}
    for label, fraction in (("min", 0.0), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90), ("p95", 0.95), ("max", 1.0)):
        index = int(round((len(ordered) - 1) * fraction))
        result[label] = round(float(ordered[index]), 4)
    return result


def _case_rows(eval_root: Path) -> list[dict[str, Any]]:
    rows = []
    for case_dir in sorted(path for path in eval_root.iterdir() if path.is_dir()):
        qa_path = case_dir / "fusion_qa.json"
        report_path = case_dir / "fusion_report.json"
        if not qa_path.exists() or not report_path.exists():
            continue
        qa = _load(qa_path)
        report = _load(report_path)
        checks = qa.get("checks", {}) or {}
        row: dict[str, Any] = {
            "case": case_dir.name,
            "case_dir": str(case_dir),
            "qa_status": qa.get("status"),
            "qa_mode": qa.get("mode"),
            "layout_retry": bool((checks.get("support_alignment", {}) or {}).get("layout_retry", False)),
            "support_source": (checks.get("support_alignment", {}) or {}).get("support_source"),
            "requested_shift_px": abs(int((report.get("placement", {}) or {}).get("requested_shift_px", 0) or 0)),
            "horizontal_shift_px": int(
                (report.get("placement", {}) or {}).get("horizontal_shift_px", 0) or 0
            ),
            "requested_horizontal_shift_px": int(
                (report.get("placement", {}) or {}).get(
                    "requested_horizontal_shift_px", 0
                )
                or 0
            ),
            "cast_enabled": bool((checks.get("shadow_alignment", {}) or {}).get("cast_enabled", False)),
            "cast_disabled_reason": (report.get("shadow", {}) or {}).get("cast_disabled_reason", "none"),
            "product_type": (report.get("product_path") or "").split("/")[-1].rsplit(".", 1)[0],
        }
        for metric, path in METRICS.items():
            value: Any = checks
            for key in path:
                value = (value or {}).get(key)
            row[metric] = float(value or 0.0)
        row["horizontal_shift_abs"] = abs(row["horizontal_shift_abs"])
        rows.append(row)
    return rows


def analyze(eval_root: Path, top_k: int) -> dict[str, Any]:
    rows = _case_rows(eval_root)
    distributions = {
        metric: _percentiles([float(row[metric]) for row in rows])
        for metric in METRICS
    }
    high_is_risky = {
        "edge_halo",
        "edge_residual",
        "boundary_sharpness",
        "lighting_delta_l",
        "lighting_delta_ab",
        "lighting_gradient_mismatch",
        "horizontal_shift_abs",
        "contact_gap_px",
    }
    ranked = {}
    for metric in METRICS:
        reverse = metric in high_is_risky
        ranked[metric] = sorted(rows, key=lambda row: float(row[metric]), reverse=reverse)[:top_k]
    signals = {
        "layout_retry": [row for row in rows if row["layout_retry"]],
        "support_overlap_below_0_35": [row for row in rows if row["support_overlap"] < 0.35],
        "support_confidence_below_0_20": [row for row in rows if row["support_confidence"] < 0.20],
        "bbox_fallback": [row for row in rows if row["support_source"] == "bbox_fallback"],
        "horizontal_snap_applied": [row for row in rows if row["horizontal_shift_px"] != 0],
        "cast_shadow_enabled": [row for row in rows if row["cast_enabled"]],
        "cast_shadow_suppressed_low_confidence": [
            row for row in rows if row["cast_disabled_reason"] == "low_support_confidence"
        ],
        "cast_shadow_suppressed_layout_retry": [
            row for row in rows if row["cast_disabled_reason"] == "layout_retry"
        ],
        "edge_residual_above_0_03": [row for row in rows if row["edge_residual"] > 0.03],
        "lighting_delta_l_above_20": [row for row in rows if row["lighting_delta_l"] > 20.0],
        "lighting_delta_ab_above_8": [row for row in rows if row["lighting_delta_ab"] > 8.0],
        "lighting_gradient_mismatch_above_0_50": [
            row for row in rows if row["lighting_gradient_mismatch"] > 0.50
        ],
    }
    return {
        "schema_version": 1,
        "eval_root": str(eval_root.resolve()),
        "case_count": len(rows),
        "distributions": distributions,
        "signal_counts": {key: len(value) for key, value in signals.items()},
        "signals": signals,
        "ranked_cases": ranked,
    }


def main() -> int:
    args = parse_args()
    if not args.eval_root.exists():
        raise SystemExit(f"evaluation directory does not exist: {args.eval_root}")
    report = analyze(args.eval_root, max(1, args.top_k))
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "case_count": report["case_count"],
                    "signal_counts": report["signal_counts"],
                    "distributions": report["distributions"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
