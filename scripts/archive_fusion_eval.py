#!/usr/bin/env python3
"""Freeze a Fusion evaluation run and rewrite its paths for durable review."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.human_eval import (
    build_review_manifest,
    empty_labels,
    materialize_blind_assets,
    save_labels,
)


CORE_FILES = [
    "case.json",
    "background.png",
    "v1_final.png",
    "v2_final.png",
    "v2_composite.png",
    "fusion_qa.json",
    "fusion_report.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Archive a fixed BrandScene fusion evaluation")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260715)
    return parser.parse_args()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if not (source / "summary.json").exists():
        raise SystemExit(f"source is not a fusion evaluation run: {source}")
    if destination.exists():
        raise SystemExit(f"destination already exists: {destination}")

    summary = _load(source / "summary.json")
    destination.mkdir(parents=True)
    rewritten_rows = []
    hashes: dict[str, str] = {}
    for row in summary.get("cases", []):
        source_case = Path(str(row["case_dir"]))
        if not source_case.exists():
            source_case = source / source_case.name
        target_case = destination / source_case.name
        shutil.copytree(source_case, target_case)
        rewritten = dict(row)
        rewritten.update(
            {
                "case_dir": str(target_case),
                "v1_final": str(target_case / "v1_final.png"),
                "v2_final": str(target_case / "v2_final.png"),
            }
        )
        rewritten_rows.append(rewritten)
        for relative in CORE_FILES:
            path = target_case / relative
            if path.exists():
                hashes[str(Path(source_case.name) / relative)] = _sha256(path)

    summary["cases"] = rewritten_rows
    summary["archived_from"] = str(source)
    summary["archive_root"] = str(destination)
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name in (
        "fusion_qa_metrics.json",
        "fusion_failure_taxonomy.json",
        "powerpaint_refine_cases.json",
        "before_after_contact_sheet.jpg",
        "before_after_v2_contact_sheet.jpg",
    ):
        path = source / name
        if path.exists():
            shutil.copy2(path, destination / name)

    manifest = materialize_blind_assets(build_review_manifest(destination, seed=args.seed))
    (destination / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_labels(destination / "human_labels.json", empty_labels(manifest))
    archive_manifest = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(source),
        "destination": str(destination),
        "case_count": len(rewritten_rows),
        "git_commit": _git_commit(),
        "blind_review_seed": args.seed,
        "core_file_sha256": hashes,
    }
    (destination / "archive_manifest.json").write_text(
        json.dumps(archive_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(archive_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
