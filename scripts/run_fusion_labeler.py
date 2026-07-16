#!/usr/bin/env python3
"""Launch the local randomized Fusion v1/v2 internal review UI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.human_eval import (
    DEFECT_FIELDS,
    build_review_manifest,
    empty_labels,
    materialize_blind_assets,
    normalize_label,
    save_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the BrandScene Fusion review UI")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    return parser.parse_args()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    eval_root = args.eval_root.resolve()
    labels_path = (args.labels or eval_root / "human_labels.json").resolve()
    manifest_path = eval_root / "review_manifest.json"
    manifest = _load(manifest_path) if manifest_path.exists() else build_review_manifest(eval_root, seed=args.seed)
    needs_neutral_assets = any(
        Path(str(case["blind_a"])).name != "A.png" or Path(str(case["blind_b"])).name != "B.png"
        for case in manifest["cases"]
    )
    if needs_neutral_assets:
        manifest = materialize_blind_assets(manifest)
    if not manifest_path.exists() or needs_neutral_assets:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    labels = _load(labels_path) if labels_path.exists() else empty_labels(manifest)
    if not labels_path.exists():
        save_labels(labels_path, labels)

    import gradio as gr

    cases = manifest["cases"]
    label_rows = labels["labels"]

    def completed_count() -> int:
        return sum(row.get("preference") in {"v1", "v2", "tie"} for row in label_rows)

    def next_unlabeled(start: int) -> int:
        for index in range(max(0, start), len(label_rows)):
            if label_rows[index].get("preference") is None:
                return index
        for index in range(0, max(0, start)):
            if label_rows[index].get("preference") is None:
                return index
        return min(max(0, start - 1), len(label_rows) - 1)

    def view(index: int):
        index = max(0, min(int(index), len(cases) - 1))
        case = cases[index]
        row = label_rows[index]
        return (
            index,
            f"Case {index + 1}/{len(cases)} | Saved {completed_count()}/{len(cases)} | "
            f"{case['product_id']} | {case['category']}",
            case["source_product"],
            case["background"],
            case["mask_clean"],
            case["support_overlay"],
            case["v2_composite"],
            case["blind_a"],
            case["blind_b"],
            *[row.get(field) or "uncertain" for field in DEFECT_FIELDS],
            int(row.get("overall_natural") or 3),
            row.get("blind_preference") or "tie",
        )

    def save_and_move(index: int, *values: Any):
        index = max(0, min(int(index), len(cases) - 1))
        defect_values = values[: len(DEFECT_FIELDS)]
        naturalness = values[len(DEFECT_FIELDS)]
        preference = values[len(DEFECT_FIELDS) + 1]
        proposed = {
            **label_rows[index],
            **dict(zip(DEFECT_FIELDS, defect_values)),
            "overall_natural": naturalness,
            "blind_preference": preference,
        }
        label_rows[index] = normalize_label(proposed, cases[index])
        save_labels(labels_path, labels)
        return view(next_unlabeled(index + 1))

    def previous(index: int):
        return view(max(0, int(index) - 1))

    with gr.Blocks(title="BrandScene Fusion Review") as demo:
        index_state = gr.State(next_unlabeled(0))
        progress = gr.Markdown()
        with gr.Row():
            source = gr.Image(label="Source product", height=260)
            background = gr.Image(label="Background", height=260)
            mask = gr.Image(label="Clean mask", height=260)
            support = gr.Image(label="Support evidence", height=260)
            composite = gr.Image(label="V2 composite", height=260)
        with gr.Row():
            blind_a = gr.Image(label="A", height=420)
            blind_b = gr.Image(label="B", height=420)
        defect_inputs = [gr.Radio(["no", "yes", "uncertain"], label=field) for field in DEFECT_FIELDS]
        naturalness = gr.Slider(1, 5, value=3, step=1, label="V2 naturalness")
        preference = gr.Radio(["A", "B", "tie"], value="tie", label="Blind preference")
        with gr.Row():
            previous_button = gr.Button("Previous")
            save_button = gr.Button("Save and next", variant="primary")

        outputs = [
            index_state,
            progress,
            source,
            background,
            mask,
            support,
            composite,
            blind_a,
            blind_b,
            *defect_inputs,
            naturalness,
            preference,
        ]
        demo.load(view, inputs=[index_state], outputs=outputs)
        previous_button.click(previous, inputs=[index_state], outputs=outputs)
        save_button.click(
            save_and_move,
            inputs=[index_state, *defect_inputs, naturalness, preference],
            outputs=outputs,
        )

    allowed = [str(eval_root)] + sorted({str(Path(case["source_product"]).parent) for case in cases})
    demo.launch(server_name=args.host, server_port=args.port, allowed_paths=allowed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
