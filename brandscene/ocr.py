"""Optional lightweight OCR checks for rendered poster text."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from PIL import Image, ImageOps

from .schemas import SceneLayout


def _similarity(a: str, b: str) -> float:
    try:
        from rapidfuzz.fuzz import ratio

        return round(ratio(a, b) / 100.0, 4)
    except Exception:
        if not a and not b:
            return 1.0
        return 1.0 if a == b else 0.0


def _normalize_text(value: str) -> str:
    return "".join(str(value).split()).lower()


@lru_cache(maxsize=1)
def _rapid_ocr() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _crop_text_region(image: Image.Image, bbox: list[int], padding: int = 8) -> Image.Image:
    x, y, w, h = [int(value) for value in bbox]
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(image.width, x + w + padding)
    bottom = min(image.height, y + h + padding)
    crop = image.crop((left, top, right, bottom)).convert("RGB")
    scale = 2 if max(crop.size) < 900 else 1
    if scale > 1:
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    return ImageOps.autocontrast(crop)


def run_ocr_text_checks(image: Image.Image, layout: SceneLayout) -> dict[str, object]:
    try:
        ocr = _rapid_ocr()
    except Exception as exc:
        return {"available": False, "error": str(exc), "items": []}

    items = []
    for text in layout.texts:
        crop = _crop_text_region(image, text.bbox)
        result, _ = ocr(crop)
        recognized_parts = []
        confidences = []
        if result:
            for line in result:
                if len(line) >= 2:
                    recognized_parts.append(str(line[1]))
                if len(line) >= 3:
                    try:
                        confidences.append(float(line[2]))
                    except Exception:
                        pass
        recognized = "".join(recognized_parts)
        expected_norm = _normalize_text(text.content)
        recognized_norm = _normalize_text(recognized)
        similarity = _similarity(expected_norm, recognized_norm)
        items.append(
            {
                "content": text.content,
                "role": text.role,
                "bbox": text.bbox,
                "recognized": recognized,
                "similarity": similarity,
                "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
                "pass": similarity >= 0.72,
            }
        )
    return {"available": True, "items": items}
