"""Fixed domain policies used by the constraint-driven workflow."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


DOMAIN_SKILLS: dict[str, dict[str, Any]] = {
    "product_identity": {
        "owns": ["entity", "identity"],
        "constraints": [
            "Preserve product geometry, packaging, logo, and opaque core pixels.",
            "Reject generative refinements that weaken identity invariants.",
        ],
        "allowed_actions": ["alpha_cleanup", "bounded_color_match", "edge_only_refine"],
        "forbidden_actions": ["full_product_redraw", "logo_regeneration", "geometric_warp"],
    },
    "physical_grounding": {
        "owns": ["relation", "lighting"],
        "constraints": [
            "Supported products must touch a plausible local support surface.",
            "Contact and cast shadows must agree with local illumination.",
        ],
        "allowed_actions": ["support_reestimate", "contact_shadow_retry", "local_edge_refine"],
        "forbidden_actions": ["background_regeneration_for_fusion_failure", "product_core_edit"],
    },
    "poster_typography": {
        "owns": ["text", "layout"],
        "constraints": [
            "Render requested copy deterministically and verify it with OCR.",
            "Keep text readable and outside the protected product region.",
        ],
        "allowed_actions": ["text_rerender", "underlay_adjustment", "layout_repair"],
        "forbidden_actions": ["diffusion_text_rendering", "product_overlap"],
    },
    "clean_ad_background": {
        "owns": ["background", "ad_quality"],
        "constraints": [
            "Reserve a clean product region and a clean copy region.",
            "Do not generate products, packages, logos, or readable text in the background.",
        ],
        "allowed_actions": ["targeted_prompt_patch", "background_retry"],
        "forbidden_actions": ["unbounded_candidate_search", "fusion_retry_via_flux"],
    },
}


def selected_domain_skills() -> list[dict[str, Any]]:
    """Return immutable-by-convention copies for artifact serialization."""

    return [
        {"name": name, **deepcopy(payload)}
        for name, payload in DOMAIN_SKILLS.items()
    ]
