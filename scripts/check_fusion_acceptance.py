#!/usr/bin/env python3
"""Refuse Fusion rollout until all documented acceptance evidence passes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.acceptance import evaluate_fusion_acceptance


def main() -> int:
    parser = argparse.ArgumentParser(description="Check BrandScene Fusion acceptance gates")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate_fusion_acceptance(args.eval_root)
    output = args.output or args.eval_root / "fusion_acceptance_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
