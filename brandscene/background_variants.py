"""Deterministic background variant selection for showcase diversity."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .schemas import PipelineInput


@dataclass(frozen=True)
class BackgroundVariant:
    variant_id: str
    label: str
    description: str
    palette: str
    lighting: str
    surface: str


BACKGROUND_VARIANTS: dict[str, list[BackgroundVariant]] = {
    "clean_studio": [
        BackgroundVariant("clean_ivory_sweep", "Ivory sweep", "empty ivory seamless studio sweep", "ivory and soft gray", "large diffused softbox", "matte seamless floor"),
        BackgroundVariant("clean_warm_gray", "Warm gray studio", "empty warm gray studio corner", "warm gray and white", "soft left key light", "plain matte surface"),
        BackgroundVariant("clean_pale_blue", "Pale blue sweep", "empty pale blue seamless backdrop", "pale blue and white", "soft overhead studio light", "smooth acrylic floor"),
        BackgroundVariant("clean_mint", "Mint wash", "empty very pale mint studio set", "pale mint and white", "gentle front light", "single smooth surface"),
        BackgroundVariant("clean_blush", "Blush wash", "empty blush white studio set", "blush and off white", "wide softbox light", "matte product surface"),
        BackgroundVariant("clean_charcoal", "Charcoal premium", "empty charcoal gray premium studio", "charcoal and silver gray", "controlled rim light", "plain dark matte surface"),
        BackgroundVariant("clean_sand", "Sand neutral", "empty sand neutral studio sweep", "sand and cream", "soft shadowless light", "unpatterned surface"),
        BackgroundVariant("clean_lavender", "Lavender haze", "empty pale lavender studio background", "pale lavender and white", "diffused studio light", "matte seamless floor"),
        BackgroundVariant("clean_concrete", "Soft concrete", "empty soft concrete gray set", "concrete gray and white", "gentle directional light", "smooth matte surface"),
        BackgroundVariant("clean_white_cove", "White cove", "empty white cyclorama product studio", "white and light gray", "clean commercial softbox", "seamless cove floor"),
    ],
    "social_media": [
        BackgroundVariant("social_peach_gradient", "Peach gradient", "empty peach gradient studio scene for a social feed ad", "peach and cream", "soft diagonal glow", "matte seamless surface"),
        BackgroundVariant("social_blue_minimal", "Blue minimal", "empty pale blue minimal studio set for a product post", "pale blue and white", "large soft window glow", "plain acrylic surface"),
        BackgroundVariant("social_mint_card", "Mint card", "empty mint green card backdrop with clean negative space", "mint and ivory", "diffused front light", "smooth matte platform"),
        BackgroundVariant("social_gray_editorial", "Gray editorial", "empty light gray editorial studio with subtle depth", "light gray and white", "soft side light", "unpatterned tabletop"),
        BackgroundVariant("social_lilac_soft", "Lilac soft", "empty lilac soft gradient product scene", "lilac and off white", "gentle softbox light", "matte seamless floor"),
        BackgroundVariant("social_cream_corner", "Cream corner", "empty cream studio corner with calm geometric shadow", "cream and white", "low contrast studio shadow", "plain product surface"),
        BackgroundVariant("social_aqua_clean", "Aqua clean", "empty aqua clean social product backdrop", "aqua and white", "soft overhead glow", "smooth acrylic surface"),
        BackgroundVariant("social_warm_white", "Warm white", "empty warm white product post set", "warm white and beige", "broad soft light", "seamless matte surface"),
        BackgroundVariant("social_pale_yellow", "Pale yellow", "empty pale yellow cheerful studio backdrop", "pale yellow and white", "soft frontal light", "single plain surface"),
        BackgroundVariant("social_rose_gray", "Rose gray", "empty rose gray premium social backdrop", "rose gray and white", "diffused side light", "matte studio floor"),
        BackgroundVariant("social_monochrome", "Monochrome", "empty monochrome light gray social ad set", "white and gray", "clean softbox lighting", "plain seamless floor"),
        BackgroundVariant("social_soft_shadow", "Soft shadow", "empty product studio with one simple soft shadow shape", "cream and light gray", "low contrast shadow", "unpatterned matte surface"),
    ],
    "daily_lifestyle": [
        BackgroundVariant("daily_window_shelf", "Window shelf", "quiet empty shelf near a bright window", "cream and light wood", "morning window light", "plain shelf surface"),
        BackgroundVariant("daily_kitchen_plain", "Kitchen plain", "minimal modern kitchen counter without props", "white and warm gray", "soft natural light", "clean counter"),
        BackgroundVariant("daily_bedside_clean", "Bedside clean", "calm bedside surface with plain wall", "cream and pale gray", "warm ambient light", "smooth tabletop"),
        BackgroundVariant("daily_bath_minimal", "Bath minimal", "minimal bathroom ledge without toiletries", "white and pale stone", "diffused bathroom light", "plain ledge"),
        BackgroundVariant("daily_entry_table", "Entry table", "simple entryway console with empty surface", "warm white and oak", "soft side window light", "plain console surface"),
        BackgroundVariant("daily_reading_light", "Reading light", "quiet reading corner with clean foreground space", "cream and tan", "soft window glow", "matte side table"),
        BackgroundVariant("daily_cafe_clean", "Cafe clean", "minimal cafe tabletop with no cups or props", "cream and muted brown", "gentle daylight", "plain cafe table"),
        BackgroundVariant("daily_home_studio", "Home studio", "simple home studio wall and empty tabletop", "white and pale wood", "large diffused window light", "smooth desk surface"),
    ],
    "gift": [
        BackgroundVariant("gift_ivory_ribbon", "Ivory ribbon", "elegant gift campaign set with simple ivory ribbon shapes", "ivory and muted red", "soft festive glow", "plain matte surface"),
        BackgroundVariant("gift_gold_minimal", "Gold minimal", "minimal festive set with subtle gold accent lines", "cream and muted gold", "warm softbox light", "smooth studio surface"),
        BackgroundVariant("gift_red_edge", "Red edge", "clean holiday set with one restrained red accent edge", "off white and red", "soft diagonal light", "plain product surface"),
        BackgroundVariant("gift_green_winter", "Green winter", "minimal winter gift set with muted green accent", "cream and muted green", "soft seasonal light", "matte tabletop"),
        BackgroundVariant("gift_blush_luxury", "Blush luxury", "premium blush gift backdrop with clean negative space", "blush and ivory", "warm diffused light", "seamless surface"),
        BackgroundVariant("gift_blue_silver", "Blue silver", "cool blue silver gift studio without boxes in product zone", "pale blue and silver", "cool soft light", "smooth acrylic surface"),
        BackgroundVariant("gift_warm_paper", "Warm paper", "warm paper backdrop with subtle festive geometry", "warm paper and cream", "gentle warm light", "plain matte surface"),
        BackgroundVariant("gift_black_gold", "Black gold", "premium black gold gift studio with empty hero area", "black and muted gold", "controlled spotlight", "plain dark surface"),
    ],
}


def category_from_campaign(campaign_prompt: str, scene_hint: str | None) -> str:
    text = f"{campaign_prompt} {scene_hint or ''}".lower()
    if "镜头感出片" in campaign_prompt or "social" in text:
        return "social_media"
    if "礼赠心意" in campaign_prompt or "gift" in text:
        return "gift"
    if "日常灵感" in campaign_prompt or "lifestyle" in text:
        return "daily_lifestyle"
    if "清爽呈现" in campaign_prompt or "clean ecommerce" in text:
        return "clean_studio"
    return "social_media"


def select_background_variant(request: PipelineInput, scene_index: int) -> tuple[str, BackgroundVariant, int]:
    category = category_from_campaign(request.campaign_prompt, request.scene_hint)
    variants = BACKGROUND_VARIANTS.get(category) or BACKGROUND_VARIANTS["social_media"]
    key = f"{request.product_name}|{request.product_image or ''}|{request.campaign_prompt}|{request.style}|{category}|{scene_index}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    index = int(digest[:8], 16) % len(variants)
    return category, variants[index], index
