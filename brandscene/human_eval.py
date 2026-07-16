"""Deterministic blind A/B manifest and human-label persistence."""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
from typing import Any


DEFECT_FIELDS = [
    "edge_halo",
    "floating",
    "lighting_mismatch",
    "shadow_issue",
    "identity_changed",
]
LABEL_VALUES = {"yes", "no", "uncertain"}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_review_manifest(eval_root: str | Path, *, seed: int = 20260715) -> dict[str, Any]:
    root = Path(eval_root).resolve()
    summary = _load_json(root / "summary.json")
    rows = list(summary.get("cases", []))
    case_ids = [Path(str(row["case_dir"])).name for row in rows]
    shuffled = sorted(case_ids)
    random.Random(seed).shuffle(shuffled)
    v2_on_a = set(shuffled[: len(shuffled) // 2])
    review_cases = []
    for row, case_id in zip(rows, case_ids):
        case_dir = root / case_id
        case_payload = _load_json(case_dir / "case.json")
        v1 = case_dir / "v1_final.png"
        v2 = case_dir / "v2_final.png"
        mapping = {"A": "v2", "B": "v1"} if case_id in v2_on_a else {"A": "v1", "B": "v2"}
        review_cases.append(
            {
                "case_id": case_id,
                "product_id": row["product_id"],
                "category": row["category"],
                "fusion_qa_path": str(Path(case_id) / "fusion_qa.json"),
                "source_product": str(Path(str(case_payload["product_image"])).resolve()),
                "background": str(case_dir / "background.png"),
                "mask_clean": str(case_dir / "fusion" / "mask_clean.png"),
                "support_overlay": str(case_dir / "fusion" / "support_overlay.png"),
                "v2_composite": str(case_dir / "v2_composite.png"),
                "blind_a": str(v2 if mapping["A"] == "v2" else v1),
                "blind_b": str(v2 if mapping["B"] == "v2" else v1),
                "blind_mapping": mapping,
            }
        )
    return {
        "schema_version": 1,
        "study_type": "internal_human_review",
        "seed": seed,
        "eval_root": str(root),
        "case_count": len(review_cases),
        "cases": review_cases,
    }


def materialize_blind_assets(manifest: dict[str, Any]) -> dict[str, Any]:
    """Copy comparison images to neutral filenames used by the review UI."""

    root = Path(str(manifest["eval_root"]))
    for case in manifest["cases"]:
        target_dir = root / "blind_assets" / str(case["case_id"])
        target_dir.mkdir(parents=True, exist_ok=True)
        source_a = Path(str(case["blind_a"]))
        source_b = Path(str(case["blind_b"]))
        target_a = target_dir / "A.png"
        target_b = target_dir / "B.png"
        if source_a.resolve() != target_a.resolve():
            shutil.copy2(source_a, target_a)
        if source_b.resolve() != target_b.resolve():
            shutil.copy2(source_b, target_b)
        case["blind_a"] = str(target_a)
        case["blind_b"] = str(target_b)
    return manifest


def empty_labels(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "study_type": "internal_human_review",
        "seed": manifest["seed"],
        "labels": [
            {
                "case_id": case["case_id"],
                "product_id": case["product_id"],
                "category": case["category"],
                "fusion_qa_path": case["fusion_qa_path"],
                **{field: None for field in DEFECT_FIELDS},
                "overall_natural": None,
                "blind_preference": None,
                "preference": None,
            }
            for case in manifest["cases"]
        ],
    }


def normalize_label(label: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    result = dict(label)
    for field in DEFECT_FIELDS:
        value = result.get(field)
        if value not in LABEL_VALUES:
            raise ValueError(f"{field} must be yes, no, or uncertain")
    natural = int(result.get("overall_natural"))
    if natural < 1 or natural > 5:
        raise ValueError("overall_natural must be between 1 and 5")
    blind = result.get("blind_preference")
    if blind not in {"A", "B", "tie"}:
        raise ValueError("blind_preference must be A, B, or tie")
    result["overall_natural"] = natural
    result["preference"] = "tie" if blind == "tie" else case["blind_mapping"][blind]
    return result


def save_labels(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
