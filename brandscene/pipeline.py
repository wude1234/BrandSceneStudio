"""End-to-end BrandScene Studio pipeline."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import re

from .aesthetic_qa import build_aesthetic_qa_report
from .agent_trace import AgentTrace, route_retry_target
from .candidate_selection import BestCandidateTracker, assess_candidate
from .commitments import build_commitment_report, build_generation_spec
from .experience_memory import ExperienceMemory
from .image_backend import (
    LocalFluxPersistentBackend,
    build_fusion_report,
    composite_product,
    draw_overlay,
    generate_local_flux_background,
    make_mask,
    make_mock_background,
    openai_edit_product,
)
from .fusion_qa import (
    build_fusion_qa_report,
    evaluate_refine_acceptance,
    report_penalty,
    retry_options,
)
from .fusion_v2 import FusionOptions, FusionResult, core_mask, harmonize_product, powerpaint_edit_mask
from .layout_agent import heuristic_layout, openai_layout
from .ocr import run_ocr_text_checks
from .poster_renderer import render_poster_text, text_items_to_postermaker
from .powerpaint_backend import PowerPaintPersistentBackend
from .quality import build_scene_quality_report
from .recorder import RunRecorder
from .schemas import BrandSceneConfig, PipelineInput, PipelineOutput, coerce_style
from .validators import validate_and_repair_layout
from .visual_qa import build_visual_qa_report
from .vlm_qa import build_vlm_qa_report


def _background_variant_report(layout) -> dict[str, object]:
    match = re.search(r"Background variant id:\s*([^\.]+)\.", layout.background_prompt)
    variant_id = match.group(1).strip() if match else "unknown"
    parts = variant_id.split("/") if variant_id != "unknown" else []
    return {
        "variant_id": variant_id,
        "category": parts[0] if len(parts) > 0 else "unknown",
        "name": parts[1] if len(parts) > 1 else "unknown",
        "index": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
        "background_prompt": layout.background_prompt,
    }


def _ad_category(layout) -> str:
    category = str(_background_variant_report(layout).get("category", "unknown"))
    return layout.style if category == "unknown" else category


def _needs_light_retry(quality_report: dict[str, object], visual_qa_report: dict[str, object], aesthetic_report: dict[str, object]) -> bool:
    if quality_report.get("status") != "pass":
        return True
    if visual_qa_report.get("status") != "pass":
        return True
    if aesthetic_report.get("status") == "fail":
        return True
    if float(aesthetic_report.get("score", 1.0)) < 0.72:
        return True
    return False


def _needs_background_retry(visual_qa_report: dict[str, object]) -> bool:
    checks = visual_qa_report.get("checks", {}) if visual_qa_report else {}
    for name in ("background_reserved_area", "background_product_surrounding"):
        check = checks.get(name, {})
        if check and not check.get("pass", True):
            return True
    return False


def _clean_background_retry_layout(layout):
    product_bbox = layout.product.bbox
    prompt = (
        "clean ecommerce studio advertising set with one simple matte surface, smooth gradient backdrop, "
        "large empty hero product area, no props around the product zone, no plants, no laptop, no bottles, "
        "no cups, no trays, no baskets, no extra objects, no pedestal except a simple flat surface, "
        f"clear open foreground space around pixel area {product_bbox}, clean negative space for copy. "
        "No product, no package, no logo, no readable text, no letters, no poster typography."
    )
    return replace(
        layout,
        background_prompt=prompt,
        camera_view="front-facing clean product advertising view, realistic perspective, 70mm lens feel",
    )


class BrandScenePipeline:
    def __init__(self, config: BrandSceneConfig) -> None:
        self.config = config
        self._local_flux_backend = (
            LocalFluxPersistentBackend(config)
            if config.background_backend == "local_flux" and config.flux_execution_mode == "persistent"
            else None
        )
        use_powerpaint = config.fusion_refine_backend == "powerpaint" or config.fusion_backend == "fill_refine"
        self._powerpaint_backend = PowerPaintPersistentBackend(config) if use_powerpaint else None

    def _fusion_policy(self) -> tuple[str, str]:
        refine_backend = self.config.fusion_refine_backend
        refine_policy = self.config.fusion_refine_policy
        if self.config.fusion_backend == "fill_refine":
            if refine_backend == "none":
                refine_backend = "powerpaint"
            if refine_policy == "never":
                refine_policy = "on_fail"
        return refine_backend, refine_policy

    def _render_harmonized_product(
        self,
        *,
        background,
        layout,
        product_image: str | None,
        fusion_dir: Path,
    ) -> dict[str, object]:
        def evaluate(candidate: FusionResult, *, core_lock_ratio: float = 1.0) -> dict[str, object]:
            if not self.config.enable_fusion_qa:
                return {
                    "status": "disabled",
                    "mode": "disabled",
                    "calibrated": False,
                    "checks": {},
                    "retry_target": "none",
                    "reason": "fusion_qa_disabled",
                    "warnings": [],
                }
            return build_fusion_qa_report(
                result=candidate,
                background=background,
                thresholds_path=self.config.fusion_qa_thresholds_path,
                core_lock_ratio=core_lock_ratio,
            )

        v1 = composite_product(background, layout, product_image)
        options = FusionOptions()
        result = harmonize_product(background, layout, product_image, options=options)
        qa_report = evaluate(result)
        retry_reports: list[dict[str, object]] = []
        events = [
            {"name": "fusion_started", "backend": "harmonize"},
            {"name": "mask_preprocessed", "detail": result.report.get("mask", {})},
            {"name": "support_estimated", "detail": result.report.get("placement", {})},
            {"name": "photometric_harmonized", "detail": result.report.get("harmonization", {})},
            {"name": "shadow_generated", "detail": result.report.get("shadow", {})},
            {
                "name": "fusion_qa_completed",
                "status": qa_report.get("status"),
                "retry_target": qa_report.get("retry_target"),
                "mode": qa_report.get("mode"),
            },
        ]

        deterministic_attempts = min(1, max(0, int(self.config.fusion_retry_max_attempts)))
        if qa_report.get("calibrated") and qa_report.get("status") == "fail" and deterministic_attempts:
            retry_option = retry_options(qa_report, options)
            if retry_option != options and qa_report.get("retry_target") != "identity_protection":
                events.append(
                    {
                        "name": "fusion_retry_started",
                        "attempt": 1,
                        "retry_target": qa_report.get("retry_target"),
                    }
                )
                retry_result = harmonize_product(background, layout, product_image, options=retry_option)
                retry_qa = evaluate(retry_result)
                retry_record = {
                    "attempt": 1,
                    "target": qa_report.get("retry_target"),
                    "options": asdict(retry_option),
                    "qa": retry_qa,
                    "accepted": report_penalty(retry_qa) <= report_penalty(qa_report),
                }
                retry_reports.append(retry_record)
                if retry_record["accepted"]:
                    result = retry_result
                    qa_report = retry_qa
                    options = retry_option

        refine_backend, refine_policy = self._fusion_policy()
        should_refine = refine_policy == "always" or (
            refine_policy == "on_fail"
            and bool(qa_report.get("calibrated"))
            and qa_report.get("status") == "fail"
        )
        powerpaint_report: dict[str, object] = {
            "enabled": refine_backend == "powerpaint",
            "status": "not_requested",
            "policy": refine_policy,
        }
        powerpaint_artifacts: dict[str, object] = {}
        if should_refine and refine_backend == "powerpaint" and self._powerpaint_backend is not None:
            events.append({"name": "powerpaint_refine_started", "policy": refine_policy})
            edit_mask = powerpaint_edit_mask(result)
            locked_core = core_mask(result)
            seed_material = f"{layout.scene_id}|{layout.product.name}|fusion_refine"
            seed = 42 + int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16) % 900_000
            refined_image, powerpaint_report, powerpaint_artifacts = self._powerpaint_backend.refine(
                deterministic=result.image,
                edit_mask=edit_mask,
                core_mask=locked_core,
                bbox=result.geometry["global_bbox"],
                output_dir=fusion_dir,
                seed=seed,
            )
            core_lock_ratio = float(powerpaint_report.get("core_lock_ratio", 1.0) or 0.0)
            refined_result = replace(result, image=refined_image)
            refined_qa = evaluate(refined_result, core_lock_ratio=core_lock_ratio)
            acceptance = evaluate_refine_acceptance(
                baseline_report=qa_report,
                candidate_report=refined_qa,
                backend_status=str(powerpaint_report.get("status", "missing")),
                core_lock_ratio=core_lock_ratio,
            )
            accepted = bool(acceptance["accepted"])
            powerpaint_report.update(acceptance)
            powerpaint_report["candidate_qa"] = refined_qa
            if accepted:
                result = refined_result
                qa_report = refined_qa
                result.artifacts.update(powerpaint_artifacts)
                result.artifacts["composite_v2.png"] = result.image
            events.append(
                {
                    "name": "powerpaint_refine_finished",
                    "status": powerpaint_report.get("status"),
                    "accepted": accepted,
                }
            )

        result.report["fill_refine"] = powerpaint_report
        result.report["fusion_qa"] = {
            "status": qa_report.get("status"),
            "mode": qa_report.get("mode"),
            "retry_target": qa_report.get("retry_target"),
        }
        events.append(
            {
                "name": "fusion_finalized",
                "status": qa_report.get("status"),
                "retry_target": qa_report.get("retry_target"),
            }
        )
        return {
            "product_composite": result.image,
            "product_composite_v1": v1,
            "fusion_report": result.report,
            "fusion_qa_report": qa_report,
            "fusion_artifacts": result.artifacts,
            "fusion_retry_reports": retry_reports,
            "fusion_events": events,
        }

    def plan_layouts(self, request: PipelineInput):
        request.style = coerce_style(request.style)
        request.num_scenes = max(1, min(int(request.num_scenes), 8))
        if self.config.layout_backend == "openai":
            return openai_layout(request, self.config.canvas_size, self.config.openai_model)
        return heuristic_layout(request, self.config.canvas_size)

    def _generate_background(self, *, layout, dry: bool, output_dir: Path):
        background = make_mock_background(layout, self.config.canvas_size)
        if not dry and self.config.background_backend == "local_flux":
            background = generate_local_flux_background(
                layout,
                self.config,
                output_dir,
                persistent_backend=self._local_flux_backend,
            )
        return background

    def _render_scene_artifacts(
        self,
        *,
        request: PipelineInput,
        layout,
        layout_quality: dict[str, object],
        background,
        mask,
        dry: bool,
        fusion_dir: Path,
    ) -> dict[str, object]:
        product_composite_v1 = None
        fusion_qa_report = None
        fusion_artifacts: dict[str, object] = {}
        fusion_retry_reports: list[dict[str, object]] = []
        fusion_events: list[dict[str, object]] = []
        if dry:
            product_composite = background
            fusion_report = build_fusion_report(
                background,
                layout,
                request.product_image,
                backend="dry_run",
            )
        elif self.config.fusion_backend == "openai_edit":
            product_composite = openai_edit_product(
                background,
                mask,
                layout,
                request.product_image,
                self.config.openai_image_model,
            )
            fusion_report = build_fusion_report(
                background,
                layout,
                request.product_image,
                backend=self.config.fusion_backend,
            )
        elif self.config.fusion_backend in {"harmonize", "fill_refine"}:
            fusion = self._render_harmonized_product(
                background=background,
                layout=layout,
                product_image=request.product_image,
                fusion_dir=fusion_dir,
            )
            product_composite = fusion["product_composite"]
            product_composite_v1 = fusion["product_composite_v1"]
            fusion_report = fusion["fusion_report"]
            fusion_qa_report = fusion["fusion_qa_report"]
            fusion_artifacts = fusion["fusion_artifacts"]
            fusion_retry_reports = fusion["fusion_retry_reports"]
            fusion_events = fusion["fusion_events"]
        else:
            product_composite = composite_product(background, layout, request.product_image)
            fusion_report = build_fusion_report(
                background,
                layout,
                request.product_image,
                backend=self.config.fusion_backend,
            )

        text_overlay = None
        text_report = []
        final_text_report = []
        if self.config.render_poster_text and layout.texts:
            text_overlay, text_report = render_poster_text(
                product_composite,
                layout,
                self.config.poster_font_path,
                draw_boxes=True,
                underlay=True,
                underlay_style="panel",
            )
            final, final_text_report = render_poster_text(
                product_composite,
                layout,
                self.config.poster_font_path,
                draw_boxes=False,
                underlay=True,
                underlay_style="poster",
            )
        else:
            final = product_composite

        ocr_report = None
        if self.config.enable_ocr_check and layout.texts:
            ocr_report = run_ocr_text_checks(final, layout)

        quality_report = build_scene_quality_report(
            request=request,
            layout=layout,
            layout_quality=layout_quality,
            mask=mask,
            text_report=final_text_report if self.config.render_poster_text and layout.texts else text_report,
            ocr_report=ocr_report,
        )
        visual_qa_report = build_visual_qa_report(request=request, layout=layout, final=final, background=background)
        aesthetic_report = build_aesthetic_qa_report(
            request=request,
            layout=layout,
            final=final,
            quality_report=quality_report,
            visual_qa_report=visual_qa_report,
        )
        vlm_qa_report = None
        if self.config.qa_backend in {"vlm", "hybrid"}:
            vlm_qa_report = build_vlm_qa_report(
                request=request,
                layout=layout,
                quality_report=quality_report,
                visual_qa_report=visual_qa_report,
                aesthetic_report=aesthetic_report,
                model_or_api=self.config.vlm_model_or_api,
            )
        return {
            "product_composite": product_composite,
            "product_composite_v1": product_composite_v1,
            "fusion_report": fusion_report,
            "fusion_qa_report": fusion_qa_report,
            "fusion_artifacts": fusion_artifacts,
            "fusion_retry_reports": fusion_retry_reports,
            "fusion_events": fusion_events,
            "text_overlay": text_overlay,
            "text_report": text_report,
            "final_text_report": final_text_report,
            "final": final,
            "ocr_report": ocr_report,
            "quality_report": quality_report,
            "visual_qa_report": visual_qa_report,
            "aesthetic_report": aesthetic_report,
            "vlm_qa_report": vlm_qa_report,
        }

    def run(self, request: PipelineInput, *, dry_run: bool | None = None) -> PipelineOutput:
        dry = self.config.dry_run if dry_run is None else dry_run
        recorder = RunRecorder(self.config.output_root, request.product_name, request.campaign_prompt)
        agent_trace = AgentTrace(mode=self.config.agent_mode)
        recorder.save_json("input.json", request)
        recorder.record("run_started", {"dry_run": dry, "config": self.config})
        agent_trace.step("run_started", dry_run=dry, agent_mode=self.config.agent_mode)

        layouts = self.plan_layouts(request)
        agent_trace.step("plan_layout", scene_count=len(layouts), backend=self.config.layout_backend)
        layout_paths: list[str] = []
        final_paths: list[str] = []
        scene_run_summaries: list[dict[str, object]] = []
        generation_specs: list[dict[str, object]] = []
        commitment_reports: list[dict[str, object]] = []
        experience_memory = (
            ExperienceMemory(self.config.experience_memory_path)
            if self.config.enable_experience_memory
            else None
        )
        recorder.save_json("layouts/all_layouts.json", layouts)

        for layout in layouts:
            scene_dir = f"scenes/{layout.scene_id}"
            layout, layout_quality = validate_and_repair_layout(layout, self.config.canvas_size)
            agent_trace.step(
                "validate_layout",
                scene_id=layout.scene_id,
                status=layout_quality.get("status", "done"),
                warnings=layout_quality.get("warnings", []),
                repairs=layout_quality.get("repairs", []),
            )
            recorder.save_json(f"{scene_dir}/layout_quality.json", layout_quality)
            generation_spec = build_generation_spec(request, layout)
            generation_specs.append(generation_spec)
            recorder.save_json(f"{scene_dir}/generation_spec.json", generation_spec)
            agent_trace.step(
                "compile_generation_spec",
                scene_id=layout.scene_id,
                commitment_count=len(generation_spec["constraints"]),
                fixed_during_retry=True,
            )
            layout_path = recorder.save_json(f"{scene_dir}/layout.json", layout)
            recorder.save_json(f"{scene_dir}/background_variant.json", _background_variant_report(layout))
            layout_paths.append(str(layout_path))
            recorder.record(
                "layout_created",
                {"scene_id": layout.scene_id, "layout": layout, "layout_quality": layout_quality},
            )

            background = self._generate_background(
                layout=layout,
                dry=dry,
                output_dir=recorder.path(f"{scene_dir}/flux_raw"),
            )
            agent_trace.step(
                "generate_background",
                scene_id=layout.scene_id,
                backend=self.config.background_backend,
                dry_run=dry,
            )
            recorder.save_image(f"{scene_dir}/background.png", background)

            overlay = draw_overlay(background, layout)
            recorder.save_image(f"{scene_dir}/bbox_overlay.png", overlay)
            mask = make_mask(background.size, layout.product.bbox)
            recorder.save_image(f"{scene_dir}/mask.png", mask)

            render = self._render_scene_artifacts(
                request=request,
                layout=layout,
                layout_quality=layout_quality,
                background=background,
                mask=mask,
                dry=dry,
                fusion_dir=recorder.path(f"{scene_dir}/fusion"),
            )
            product_composite = render["product_composite"]
            product_composite_v1 = render["product_composite_v1"]
            fusion_report = render["fusion_report"]
            fusion_qa_report = render["fusion_qa_report"]
            fusion_artifacts = render["fusion_artifacts"]
            fusion_retry_reports = render["fusion_retry_reports"]
            fusion_events = render["fusion_events"]
            text_overlay = render["text_overlay"]
            text_report = render["text_report"]
            final_text_report = render["final_text_report"]
            final = render["final"]
            quality_report = render["quality_report"]
            visual_qa_report = render["visual_qa_report"]
            aesthetic_report = render["aesthetic_report"]
            vlm_qa_report = render["vlm_qa_report"]
            best_candidate = BestCandidateTracker(
                assess_candidate(
                    candidate_id="initial",
                    stage="initial",
                    quality_report=quality_report,
                    visual_qa_report=visual_qa_report,
                    aesthetic_report=aesthetic_report,
                    fusion_qa_report=fusion_qa_report,
                )
            )
            agent_trace.step(
                "fuse_product",
                scene_id=layout.scene_id,
                backend=self.config.fusion_backend,
                fusion_status=fusion_report.get("fill_refine", {}).get("status", "done"),
                fusion_qa_status=fusion_qa_report.get("status") if fusion_qa_report else "disabled",
            )
            for fusion_event in fusion_events:
                event_payload = dict(fusion_event)
                event_name = str(event_payload.pop("name"))
                event_status = str(event_payload.pop("status", "done"))
                agent_trace.step(event_name, status=event_status, scene_id=layout.scene_id, **event_payload)
            agent_trace.step(
                "render_text_and_run_qa",
                scene_id=layout.scene_id,
                quality_status=quality_report.get("status"),
                visual_qa_status=visual_qa_report.get("status"),
                aesthetic_status=aesthetic_report.get("status"),
                aesthetic_score=aesthetic_report.get("score"),
                vlm_qa_enabled=vlm_qa_report is not None,
            )

            if (
                not dry
                and self.config.enable_background_retry
                and self.config.background_backend in {"local_flux", "mock"}
                and self.config.background_retry_max_attempts > 0
                and self.config.max_retry_per_stage > 0
                and _needs_background_retry(visual_qa_report)
            ):
                retry_layout = _clean_background_retry_layout(layout)
                retry_attempts = min(self.config.background_retry_max_attempts, self.config.max_retry_per_stage)
                for attempt in range(1, retry_attempts + 1):
                    recorder.record(
                        "background_retry_started",
                        {
                            "scene_id": layout.scene_id,
                            "attempt": attempt,
                            "visual_qa_status": visual_qa_report.get("status"),
                            "warnings": visual_qa_report.get("warnings", []),
                            "retry_background_prompt": retry_layout.background_prompt,
                        },
                    )
                    retry_background = self._generate_background(
                        layout=retry_layout,
                        dry=dry,
                        output_dir=recorder.path(f"{scene_dir}/flux_retry_{attempt}"),
                    )
                    retry_render = self._render_scene_artifacts(
                        request=request,
                        layout=layout,
                        layout_quality=layout_quality,
                        background=retry_background,
                        mask=mask,
                        dry=dry,
                        fusion_dir=recorder.path(f"{scene_dir}/fusion_background_retry_{attempt}"),
                    )
                    retry_quality = retry_render["quality_report"]
                    retry_visual = retry_render["visual_qa_report"]
                    retry_aesthetic = retry_render["aesthetic_report"]
                    retry_vlm = retry_render["vlm_qa_report"]
                    recorder.save_image(f"{scene_dir}/background_retry_{attempt}.png", retry_background)
                    recorder.save_image(f"{scene_dir}/product_composite_background_retry_{attempt}.png", retry_render["product_composite"])
                    recorder.save_image(f"{scene_dir}/final_poster_background_retry_{attempt}.png", retry_render["final"])
                    recorder.save_json(f"{scene_dir}/quality_report_background_retry_{attempt}.json", retry_quality)
                    recorder.save_json(f"{scene_dir}/visual_qa_background_retry_{attempt}.json", retry_visual)
                    recorder.save_json(f"{scene_dir}/aesthetic_qa_background_retry_{attempt}.json", retry_aesthetic)
                    retry_score = float(retry_aesthetic.get("score", 0.0))
                    current_score = float(aesthetic_report.get("score", 0.0))
                    retry_candidate = assess_candidate(
                        candidate_id=f"background_retry_{attempt}",
                        stage="background",
                        quality_report=retry_quality,
                        visual_qa_report=retry_visual,
                        aesthetic_report=retry_aesthetic,
                        fusion_qa_report=retry_render["fusion_qa_report"],
                    )
                    if best_candidate.consider(
                        retry_candidate,
                        reason="background_commitment_targeted_retry",
                    ):
                        background = retry_background
                        product_composite = retry_render["product_composite"]
                        product_composite_v1 = retry_render["product_composite_v1"]
                        fusion_report = retry_render["fusion_report"]
                        fusion_qa_report = retry_render["fusion_qa_report"]
                        fusion_artifacts = retry_render["fusion_artifacts"]
                        fusion_retry_reports = retry_render["fusion_retry_reports"]
                        text_overlay = retry_render["text_overlay"]
                        text_report = retry_render["text_report"]
                        final_text_report = retry_render["final_text_report"]
                        final = retry_render["final"]
                        quality_report = retry_quality
                        visual_qa_report = retry_visual
                        aesthetic_report = retry_aesthetic
                        vlm_qa_report = retry_vlm
                        recorder.save_image(f"{scene_dir}/background.png", background)
                        recorder.record(
                            "background_retry_accepted",
                            {
                                "scene_id": layout.scene_id,
                                "attempt": attempt,
                                "aesthetic_score": retry_score,
                            },
                        )
                        if experience_memory is not None:
                            experience_memory.record_accepted(
                                product_category=request.product_category,
                                ad_category=_ad_category(layout),
                                failed_commitment="background.reserved_area_clean",
                                action="targeted_prompt_patch",
                                improvement=max(0.0, retry_score - current_score),
                            )
                        break
                    recorder.record(
                        "background_retry_rejected",
                        {
                            "scene_id": layout.scene_id,
                            "attempt": attempt,
                            "retry_quality_status": retry_quality.get("status"),
                            "retry_visual_qa_status": retry_visual.get("status"),
                            "retry_aesthetic_score": retry_score,
                            "original_aesthetic_score": current_score,
                        },
                    )
                    break

            recorder.save_image(f"{scene_dir}/product_composite.png", product_composite)
            if product_composite_v1 is not None:
                recorder.save_image(f"{scene_dir}/product_composite_v1.png", product_composite_v1)
            recorder.save_json(f"{scene_dir}/fusion_report.json", fusion_report)
            if fusion_qa_report is not None:
                recorder.save_json(f"{scene_dir}/fusion_qa.json", fusion_qa_report)
            for relative_name, artifact_image in fusion_artifacts.items():
                recorder.save_image(f"{scene_dir}/fusion/{relative_name}", artifact_image)
            for retry_index, retry_report in enumerate(fusion_retry_reports, start=1):
                recorder.save_json(f"{scene_dir}/fusion_retry_{retry_index}.json", retry_report)
            if self.config.render_poster_text and layout.texts:
                if text_overlay is not None:
                    recorder.save_image(f"{scene_dir}/text_overlay.png", text_overlay)
                recorder.save_json(
                    f"{scene_dir}/poster_text.json",
                    {
                        "texts": layout.texts,
                        "postermaker_payload": text_items_to_postermaker(layout),
                        "render_report": final_text_report,
                    },
                )
            recorder.save_json(f"{scene_dir}/quality_report.json", quality_report)
            recorder.save_json(f"{scene_dir}/visual_qa.json", visual_qa_report)
            recorder.save_json(f"{scene_dir}/aesthetic_qa.json", aesthetic_report)
            if vlm_qa_report is not None:
                recorder.save_json(f"{scene_dir}/vlm_qa.json", vlm_qa_report)

            route = route_retry_target(
                quality_report=quality_report,
                visual_qa_report=visual_qa_report,
                aesthetic_report=aesthetic_report,
                vlm_qa_report=vlm_qa_report,
                fusion_qa_report=fusion_qa_report,
            )
            agent_trace.decision(
                scene_id=layout.scene_id,
                retry_target=route["retry_target"],
                reason=route["reason"],
                stage="initial_qa",
                quality_status=quality_report.get("status"),
                visual_qa_status=visual_qa_report.get("status"),
                aesthetic_status=aesthetic_report.get("status"),
                vlm_retry_target=vlm_qa_report.get("retry_target") if vlm_qa_report else None,
                fusion_retry_target=fusion_qa_report.get("retry_target") if fusion_qa_report else None,
            )

            if (
                self.config.enable_light_retry
                and self.config.max_retry_per_stage > 0
                and self.config.render_poster_text
                and layout.texts
            ):
                if _needs_light_retry(quality_report, visual_qa_report, aesthetic_report):
                    recorder.record(
                        "light_retry_started",
                        {
                            "scene_id": layout.scene_id,
                            "quality_status": quality_report.get("status"),
                            "visual_qa_status": visual_qa_report.get("status"),
                            "aesthetic_status": aesthetic_report.get("status"),
                            "aesthetic_score": aesthetic_report.get("score"),
                        },
                    )
                    retry_final, retry_text_report = render_poster_text(
                        product_composite,
                        layout,
                        self.config.poster_font_path,
                        draw_boxes=False,
                        underlay=True,
                        underlay_style="panel",
                    )
                    retry_ocr_report = None
                    if self.config.enable_ocr_check:
                        retry_ocr_report = run_ocr_text_checks(retry_final, layout)
                    retry_quality_report = build_scene_quality_report(
                        request=request,
                        layout=layout,
                        layout_quality=layout_quality,
                        mask=mask,
                        text_report=retry_text_report,
                        ocr_report=retry_ocr_report,
                    )
                    retry_visual_qa_report = build_visual_qa_report(
                        request=request,
                        layout=layout,
                        final=retry_final,
                        background=background,
                    )
                    retry_aesthetic_report = build_aesthetic_qa_report(
                        request=request,
                        layout=layout,
                        final=retry_final,
                        quality_report=retry_quality_report,
                        visual_qa_report=retry_visual_qa_report,
                    )
                    retry_vlm_qa_report = None
                    if self.config.qa_backend in {"vlm", "hybrid"}:
                        retry_vlm_qa_report = build_vlm_qa_report(
                            request=request,
                            layout=layout,
                            quality_report=retry_quality_report,
                            visual_qa_report=retry_visual_qa_report,
                            aesthetic_report=retry_aesthetic_report,
                            model_or_api=self.config.vlm_model_or_api,
                        )
                    recorder.save_image(f"{scene_dir}/final_poster_retry.png", retry_final)
                    recorder.save_json(f"{scene_dir}/quality_report_retry.json", retry_quality_report)
                    recorder.save_json(f"{scene_dir}/visual_qa_retry.json", retry_visual_qa_report)
                    recorder.save_json(f"{scene_dir}/aesthetic_qa_retry.json", retry_aesthetic_report)
                    if retry_vlm_qa_report is not None:
                        recorder.save_json(f"{scene_dir}/vlm_qa_retry.json", retry_vlm_qa_report)
                    retry_candidate = assess_candidate(
                        candidate_id="text_retry_1",
                        stage="text",
                        quality_report=retry_quality_report,
                        visual_qa_report=retry_visual_qa_report,
                        aesthetic_report=retry_aesthetic_report,
                        fusion_qa_report=fusion_qa_report,
                    )
                    if best_candidate.consider(
                        retry_candidate,
                        reason="text_commitment_targeted_retry",
                    ):
                        previous_aesthetic_score = float(aesthetic_report.get("score", 0.0))
                        final = retry_final
                        quality_report = retry_quality_report
                        visual_qa_report = retry_visual_qa_report
                        aesthetic_report = retry_aesthetic_report
                        vlm_qa_report = retry_vlm_qa_report
                        recorder.save_json(f"{scene_dir}/quality_report.json", quality_report)
                        recorder.save_json(f"{scene_dir}/visual_qa.json", visual_qa_report)
                        recorder.save_json(f"{scene_dir}/aesthetic_qa.json", aesthetic_report)
                        if vlm_qa_report is not None:
                            recorder.save_json(f"{scene_dir}/vlm_qa.json", vlm_qa_report)
                        recorder.record(
                            "light_retry_accepted",
                            {
                                "scene_id": layout.scene_id,
                                "aesthetic_score": aesthetic_report.get("score"),
                            },
                        )
                        if experience_memory is not None:
                            experience_memory.record_accepted(
                                product_category=request.product_category,
                                ad_category=_ad_category(layout),
                                failed_commitment="text.copy_readable",
                                action="adaptive_underlay_rerender",
                                improvement=max(
                                    0.0,
                                    float(aesthetic_report.get("score", 0.0)) - previous_aesthetic_score,
                                ),
                            )
                    else:
                        recorder.record(
                            "light_retry_rejected",
                            {
                                "scene_id": layout.scene_id,
                                "retry_quality_status": retry_quality_report.get("status"),
                                "retry_visual_qa_status": retry_visual_qa_report.get("status"),
                                "retry_aesthetic_score": retry_aesthetic_report.get("score"),
                                "original_aesthetic_score": aesthetic_report.get("score"),
                            },
                        )

            commitment_report = build_commitment_report(
                request=request,
                layout=layout,
                layout_quality=layout_quality,
                fusion_report=fusion_report,
                fusion_qa_report=fusion_qa_report,
                quality_report=quality_report,
                visual_qa_report=visual_qa_report,
                aesthetic_report=aesthetic_report,
                vlm_qa_report=vlm_qa_report,
            )
            commitment_reports.append(commitment_report)
            recorder.save_json(f"{scene_dir}/commitments.json", commitment_report)
            recorder.save_json(f"{scene_dir}/best_candidate.json", best_candidate.to_dict())
            agent_trace.step(
                "verify_commitments",
                status=str(commitment_report["overall_status"]),
                scene_id=layout.scene_id,
                entity_gate_passed=commitment_report["entity_gate_passed"],
                counts=commitment_report["summary"]["counts"],
            )

            final_route = route_retry_target(
                quality_report=quality_report,
                visual_qa_report=visual_qa_report,
                aesthetic_report=aesthetic_report,
                vlm_qa_report=vlm_qa_report,
                fusion_qa_report=fusion_qa_report,
                commitment_report=commitment_report,
            )
            agent_trace.decision(
                scene_id=layout.scene_id,
                retry_target=final_route["retry_target"],
                reason=final_route["reason"],
                stage="final_qa",
                quality_status=quality_report.get("status"),
                visual_qa_status=visual_qa_report.get("status"),
                aesthetic_status=aesthetic_report.get("status"),
                vlm_retry_target=vlm_qa_report.get("retry_target") if vlm_qa_report else None,
                fusion_retry_target=fusion_qa_report.get("retry_target") if fusion_qa_report else None,
                failed_commitments=commitment_report["summary"]["hard_failures"]
                + commitment_report["summary"]["high_failures"],
                unresolved_commitments=commitment_report["summary"]["unresolved"],
            )
            final_poster_path = recorder.save_image(f"{scene_dir}/final_poster.png", final)
            final_path = recorder.save_image(f"{scene_dir}/final.png", final)
            final_paths.append(str(final_poster_path))
            agent_trace.step(
                "scene_finished",
                scene_id=layout.scene_id,
                final_quality_status=quality_report["status"],
                final_visual_qa_status=visual_qa_report["status"],
                final_aesthetic_status=aesthetic_report["status"],
                final_aesthetic_score=aesthetic_report["score"],
                final_retry_target=final_route["retry_target"],
            )
            recorder.record(
                "scene_finished",
                {
                    "scene_id": layout.scene_id,
                    "layout_path": str(layout_path),
                    "final_path": str(final_path),
                    "final_poster_path": str(final_poster_path),
                    "text_report": text_report,
                    "quality_status": quality_report["status"],
                    "visual_qa_status": visual_qa_report["status"],
                    "aesthetic_status": aesthetic_report["status"],
                    "aesthetic_score": aesthetic_report["score"],
                    "vlm_qa_status": vlm_qa_report.get("retry_target") if vlm_qa_report else "disabled",
                    "fusion_qa_status": fusion_qa_report.get("status") if fusion_qa_report else "disabled",
                    "fusion_retry_target": fusion_qa_report.get("retry_target") if fusion_qa_report else "none",
                    "commitment_status": commitment_report.get("overall_status"),
                    "entity_gate_passed": commitment_report.get("entity_gate_passed"),
                },
            )
            scene_run_summaries.append(
                {
                    "scene_id": layout.scene_id,
                    "fusion_qa_status": fusion_qa_report.get("status") if fusion_qa_report else "disabled",
                    "fusion_qa_mode": fusion_qa_report.get("mode") if fusion_qa_report else "disabled",
                    "fusion_retry_target": fusion_qa_report.get("retry_target") if fusion_qa_report else "none",
                    "powerpaint_status": (fusion_report.get("fill_refine", {}) or {}).get(
                        "status", "not_configured"
                    ),
                    "quality_status": quality_report.get("status"),
                    "visual_qa_status": visual_qa_report.get("status"),
                    "aesthetic_status": aesthetic_report.get("status"),
                    "commitment_status": commitment_report.get("overall_status"),
                    "entity_gate_passed": commitment_report.get("entity_gate_passed"),
                }
            )

        output = PipelineOutput(
            run_id=recorder.run_id,
            final_images=final_paths,
            layouts=layout_paths,
            artifacts_dir=str(recorder.run_dir),
        )
        recorder.save_json("output.json", output)
        agent_trace.step("run_finished", output=asdict(output), scene_count=len(final_paths))
        run_summary = {
            "run_id": recorder.run_id,
            "agent_mode": self.config.agent_mode,
            "qa_backend": self.config.qa_backend,
            "fusion_backend": self.config.fusion_backend,
            "scene_count": len(final_paths),
            "scenes": scene_run_summaries,
            "final_images": final_paths,
            "agent_trace": agent_trace.to_dict()["summary"],
            "commitment_summary": {
                "pass": sum(item.get("overall_status") == "pass" for item in commitment_reports),
                "manual_review": sum(item.get("overall_status") == "manual_review" for item in commitment_reports),
                "fail": sum(item.get("overall_status") == "fail" for item in commitment_reports),
            },
        }
        recorder.save_json(
            "generation_spec.json",
            {"schema_version": 1, "run_id": recorder.run_id, "scenes": generation_specs},
        )
        recorder.save_json(
            "commitments.json",
            {"schema_version": 1, "run_id": recorder.run_id, "scenes": commitment_reports},
        )
        if experience_memory is not None:
            experience_memory.save()
            recorder.save_json("experience_memory.json", experience_memory.snapshot())
        else:
            recorder.save_json(
                "experience_memory.json",
                {"schema_version": 1, "enabled": False, "reason": "gated_until_fusion_acceptance"},
            )
        recorder.save_json("agent_trace.json", agent_trace.to_dict())
        recorder.save_json("run_summary.json", run_summary)
        recorder.record("run_finished", asdict(output))
        return output
