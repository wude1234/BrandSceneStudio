from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from brandscene.human_eval import (
    build_review_manifest,
    empty_labels,
    materialize_blind_assets,
    normalize_label,
)


class HumanEvalTests(unittest.TestCase):
    def test_blind_assignment_is_stable_and_balanced(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = []
            for index in range(10):
                case_dir = root / f"{index:03d}_p_clean"
                case_dir.mkdir()
                (case_dir / "case.json").write_text(
                    json.dumps({"product_image": str(root / "product.png")}), encoding="utf-8"
                )
                rows.append(
                    {
                        "product_id": f"p{index}",
                        "category": "clean",
                        "case_dir": str(case_dir),
                    }
                )
            (root / "summary.json").write_text(json.dumps({"cases": rows}), encoding="utf-8")
            first = build_review_manifest(root, seed=7)
            second = build_review_manifest(root, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(sum(case["blind_mapping"]["A"] == "v2" for case in first["cases"]), 5)

    def test_preference_is_resolved_without_exposing_version_to_reviewer(self) -> None:
        manifest = {
            "seed": 1,
            "cases": [
                {
                    "case_id": "c",
                    "product_id": "p",
                    "category": "clean",
                    "fusion_qa_path": "c/fusion_qa.json",
                    "blind_mapping": {"A": "v2", "B": "v1"},
                }
            ],
        }
        row = empty_labels(manifest)["labels"][0]
        row.update(
            {
                "edge_halo": "no",
                "floating": "yes",
                "lighting_mismatch": "uncertain",
                "shadow_issue": "no",
                "identity_changed": "no",
                "overall_natural": 4,
                "blind_preference": "A",
            }
        )
        normalized = normalize_label(row, manifest["cases"][0])
        self.assertEqual(normalized["preference"], "v2")

    def test_materialized_blind_assets_have_neutral_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case_dir = root / "001_p_clean"
            case_dir.mkdir()
            for name in ("v1_final.png", "v2_final.png"):
                (case_dir / name).write_bytes(name.encode("ascii"))
            manifest = {
                "eval_root": str(root),
                "cases": [
                    {
                        "case_id": case_dir.name,
                        "blind_a": str(case_dir / "v2_final.png"),
                        "blind_b": str(case_dir / "v1_final.png"),
                    }
                ],
            }
            result = materialize_blind_assets(manifest)
            case = result["cases"][0]
            self.assertEqual(Path(case["blind_a"]).name, "A.png")
            self.assertEqual(Path(case["blind_b"]).name, "B.png")
            self.assertEqual(Path(case["blind_a"]).read_bytes(), b"v2_final.png")


if __name__ == "__main__":
    unittest.main()
