"""Artifact recording utilities."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from .schemas import to_jsonable


class RunRecorder:
    def __init__(self, output_root: Path, product_name: str, campaign_prompt: str) -> None:
        output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        digest = hashlib.sha256(f"{product_name}|{campaign_prompt}".encode()).hexdigest()[:8]
        self.run_id = f"{stamp}_{digest}"
        self.run_dir = output_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.trace_path = self.run_dir / "trace.jsonl"
        self.save_text("prompt.txt", campaign_prompt)

    def path(self, relative: str) -> Path:
        target = self.run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def save_text(self, relative: str, text: str) -> Path:
        target = self.path(relative)
        target.write_text(text, encoding="utf-8")
        return target

    def save_json(self, relative: str, payload: Any) -> Path:
        target = self.path(relative)
        target.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def save_image(self, relative: str, image: Image.Image) -> Path:
        target = self.path(relative)
        image.save(target)
        return target

    def record(self, event: str, payload: Any) -> None:
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            "payload": to_jsonable(payload),
        }
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
