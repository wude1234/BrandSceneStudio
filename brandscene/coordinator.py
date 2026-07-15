"""Compatibility wrapper around the BrandScene pipeline."""

from __future__ import annotations

from .pipeline import BrandScenePipeline
from .schemas import PipelineInput, PipelineOutput


class BrandSceneCoordinator:
    def __init__(self, pipeline: BrandScenePipeline) -> None:
        self.pipeline = pipeline

    def generate_campaign(self, request: PipelineInput, *, dry_run: bool | None = None) -> PipelineOutput:
        return self.pipeline.run(request, dry_run=dry_run)
