"""Gradio app for BrandScene Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from brandscene.config import load_config
from brandscene.pipeline import BrandScenePipeline
from brandscene.schemas import PipelineInput, coerce_style


ROOT = Path(__file__).resolve().parent


def _load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_artifacts(artifacts_dir: str) -> str:
    run_dir = Path(artifacts_dir)
    lines = [f"Run: {run_dir.name}"]
    for quality_path in sorted(run_dir.glob("scenes/*/quality_report.json")):
        scene = quality_path.parent.name
        quality = _load_json(quality_path)
        visual_qa = _load_json(quality_path.parent / "visual_qa.json")
        aesthetic_qa = _load_json(quality_path.parent / "aesthetic_qa.json")
        vlm_qa = _load_json(quality_path.parent / "vlm_qa.json")
        fusion_report = _load_json(quality_path.parent / "fusion_report.json")
        fusion_qa = _load_json(quality_path.parent / "fusion_qa.json")
        commitments = _load_json(quality_path.parent / "commitments.json")
        ocr = (quality.get("checks", {}) or {}).get("ocr", {}) or {}
        ocr_items = ocr.get("items", []) or []
        ocr_pass = sum(1 for item in ocr_items if item.get("pass"))
        lines.append(
            f"{scene}: quality={quality.get('status', 'missing')} "
            f"ocr={ocr_pass}/{len(ocr_items)} "
            f"visual_qa={visual_qa.get('status', 'missing')} "
            f"aesthetic={aesthetic_qa.get('status', 'missing')}:{aesthetic_qa.get('score', 'n/a')} "
            f"vlm_retry={vlm_qa.get('retry_target', 'disabled')} "
            f"fusion={fusion_report.get('backend', 'missing')} "
            f"fusion_qa={fusion_qa.get('status', 'missing')}/"
            f"{fusion_qa.get('mode', 'missing')} "
            f"commitments={commitments.get('overall_status', 'missing')} "
            f"entity_gate={commitments.get('entity_gate_passed', 'unknown')} "
            f"warnings={len(quality.get('warnings', []) or [])}+{len(visual_qa.get('warnings', []) or [])}"
        )
    return "\n".join(lines)


def build_review_markdown(artifacts_dir: str) -> str:
    run_dir = Path(artifacts_dir)
    input_payload = _load_json(run_dir / "input.json")
    lines = [
        f"## {run_dir.name}",
        "",
        f"- Product: `{input_payload.get('product_name', '')}`",
        f"- Campaign: `{input_payload.get('campaign_prompt', '')}`",
        f"- Style: `{input_payload.get('style', '')}`",
        "",
        "| Scene | Layout | Quality | OCR | Visual QA | Aesthetic |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for scene_dir in sorted(path for path in (run_dir / "scenes").glob("*") if path.is_dir()):
        quality = _load_json(scene_dir / "quality_report.json")
        visual_qa = _load_json(scene_dir / "visual_qa.json")
        aesthetic_qa = _load_json(scene_dir / "aesthetic_qa.json")
        vlm_qa = _load_json(scene_dir / "vlm_qa.json")
        fusion_report = _load_json(scene_dir / "fusion_report.json")
        fusion_qa = _load_json(scene_dir / "fusion_qa.json")
        commitments = _load_json(scene_dir / "commitments.json")
        ocr_items = (((quality.get("checks", {}) or {}).get("ocr", {}) or {}).get("items", []) or [])
        ocr_pass = sum(1 for item in ocr_items if item.get("pass"))
        lines.append(
            "| {scene} | `{layout}` | {quality} | {ocr} | {visual} | {aesthetic} |".format(
                scene=scene_dir.name,
                layout=(scene_dir / "layout.json").name,
                quality=quality.get("status", "missing"),
                ocr=f"{ocr_pass}/{len(ocr_items)}",
                visual=visual_qa.get("status", "missing"),
                aesthetic=f"{aesthetic_qa.get('status', 'missing')} {aesthetic_qa.get('score', '')}",
            )
        )
        if vlm_qa:
            lines.append(
                f"  \n  VLM QA: retry=`{vlm_qa.get('retry_target')}` reason=`{vlm_qa.get('reason')}`"
            )
        if fusion_report:
            placement = (fusion_report.get("placement") or {}).get("global_bbox_estimate", "n/a")
            lines.append(
                f"  \n  Fusion: backend=`{fusion_report.get('backend')}` placement=`{placement}`"
            )
        if fusion_qa:
            lines.append(
                f"  \n  Fusion QA: status=`{fusion_qa.get('status')}` "
                f"mode=`{fusion_qa.get('mode')}` retry=`{fusion_qa.get('retry_target')}`"
            )
        if commitments:
            lines.append(
                f"  \n  Commitments: status=`{commitments.get('overall_status')}` "
                f"entity_gate=`{commitments.get('entity_gate_passed')}` "
                f"unresolved=`{len((commitments.get('summary') or {}).get('unresolved', []))}`"
            )
    lines.extend(
        [
            "",
            "Artifacts to inspect:",
            "",
            "- `layout.json`: planned scene, bboxes, text slots",
            "- `bbox_overlay.png`: spatial control proof",
            "- `quality_report.json`: text fit, OCR, mask/product checks",
            "- `visual_qa.json`: grounding and overlap checks",
            "- `aesthetic_qa.json`: local judge score, replaceable with VLM later",
            "- `vlm_qa.json`: optional VLM-style semantic QA contract",
            "- `fusion_report.json`: product scale, color matching, and shadow decisions",
            "- `fusion_qa.json`: calibrated fusion checks and retry routing",
            "- `agent_trace.json`: agent graph decisions and retry targets",
            "- `generation_spec.json` / `commitments.json`: fixed requirements, evidence, owners, and unresolved constraints",
            "- `best_candidate.json`: strict-improvement retry acceptance and rollback history",
            "- `trace.jsonl`: agent/tool execution trace",
        ]
    )
    return "\n".join(lines)


def trace_tail(artifacts_dir: str, limit: int = 6) -> str:
    trace_path = Path(artifacts_dir) / "trace.jsonl"
    if not trace_path.exists():
        return "trace.jsonl not found"
    rows = trace_path.read_text(encoding="utf-8").splitlines()[-limit:]
    rendered = []
    for row in rows:
        try:
            event = json.loads(row)
        except json.JSONDecodeError:
            rendered.append(row)
            continue
        rendered.append(f"{event.get('ts')}  {event.get('event')}")
    return "\n".join(rendered)


def agent_trace_summary(artifacts_dir: str) -> str:
    payload = _load_json(Path(artifacts_dir) / "agent_trace.json")
    if not payload:
        return "agent_trace.json not found"
    lines = [f"mode={payload.get('mode')}"]
    summary = payload.get("summary", {}) or {}
    lines.append(f"steps={summary.get('step_count')} decisions={summary.get('decision_count')}")
    for decision in payload.get("decisions", [])[-6:]:
        lines.append(
            f"{decision.get('scene_id')}: retry={decision.get('retry_target')} reason={decision.get('reason')}"
        )
    return "\n".join(lines)


def run_demo(
    product_name: str,
    product_image,
    campaign_prompt: str,
    style: str,
    num_scenes: int,
    agent_mode: str,
    qa_backend: str,
    fusion_backend: str,
    dry_run: bool,
):
    config = load_config(ROOT / "configs" / "brandscene.yaml")
    config.agent_mode = agent_mode
    config.qa_backend = qa_backend
    config.fusion_backend = fusion_backend
    product_image_path = product_image if isinstance(product_image, str) else None
    request = PipelineInput(
        product_name=product_name or "ceramic mug",
        product_image=product_image_path,
        campaign_prompt=campaign_prompt or "premium advertising campaign",
        num_scenes=int(num_scenes),
        style=coerce_style(style),
    )
    output = BrandScenePipeline(config).run(request, dry_run=dry_run)
    quality_summary = summarize_artifacts(output.artifacts_dir)
    review = build_review_markdown(output.artifacts_dir)
    trace_summary = trace_tail(output.artifacts_dir)
    agent_summary = agent_trace_summary(output.artifacts_dir)
    return output.final_images, output.artifacts_dir, quality_summary, review, trace_summary, agent_summary


with gr.Blocks(title="BrandScene Studio") as demo:
    gr.Markdown(
        "# BrandScene Studio\n"
        "Agent layout, local-FLUX backgrounds, faithful product composition, deterministic poster text, OCR and QA artifacts."
    )
    with gr.Row():
        with gr.Column(scale=1):
            product_name = gr.Textbox(label="Product name", value="ceramic mug")
            product_image = gr.Image(label="Optional product image", type="filepath")
            campaign_prompt = gr.Textbox(
                label="Campaign prompt",
                value="warm morning lifestyle campaign with clean composition and premium product focus",
                lines=3,
            )
            style = gr.Dropdown(["premium", "lifestyle", "minimal", "outdoor"], value="lifestyle", label="Style")
            num_scenes = gr.Slider(1, 8, value=4, step=1, label="Scenes")
            agent_mode = gr.Dropdown(["linear", "graph"], value="linear", label="Agent mode")
            qa_backend = gr.Dropdown(["heuristic", "hybrid", "vlm"], value="heuristic", label="QA backend")
            fusion_backend = gr.Dropdown(["composite", "harmonize", "fill_refine"], value="composite", label="Fusion backend")
            dry_run = gr.Checkbox(label="Dry run", value=False)
            run_button = gr.Button("Generate")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Generated scenes", columns=2)
            artifacts = gr.Textbox(label="Artifacts directory")
            quality_summary = gr.Textbox(label="Quality / OCR / Visual / Aesthetic QA", lines=6)
            review = gr.Markdown(label="Review")
            trace_summary = gr.Textbox(label="Trace tail", lines=6)
            agent_summary = gr.Textbox(label="Agent trace / retry decisions", lines=6)
    run_button.click(
        run_demo,
        inputs=[product_name, product_image, campaign_prompt, style, num_scenes, agent_mode, qa_backend, fusion_backend, dry_run],
        outputs=[gallery, artifacts, quality_summary, review, trace_summary, agent_summary],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
