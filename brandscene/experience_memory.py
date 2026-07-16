"""Bounded aggregate memory for accepted domain repairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ExperienceMemory:
    def __init__(self, path: str | Path, *, max_actions_per_key: int = 3, max_keys: int = 500) -> None:
        self.path = Path(path)
        self.max_actions_per_key = max_actions_per_key
        self.max_keys = max_keys
        self.payload: dict[str, Any] = {"schema_version": 1, "entries": {}}
        if self.path.exists():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                self.payload = loaded

    @staticmethod
    def _key(product_category: str, ad_category: str, failed_commitment: str) -> str:
        return "|".join([product_category or "unknown", ad_category or "unknown", failed_commitment])

    def record_accepted(
        self,
        *,
        product_category: str,
        ad_category: str,
        failed_commitment: str,
        action: str,
        improvement: float,
    ) -> None:
        entries = self.payload["entries"]
        key = self._key(product_category, ad_category, failed_commitment)
        actions = entries.setdefault(key, [])
        existing = next((item for item in actions if item.get("action") == action), None)
        if existing is None:
            existing = {"action": action, "accepted_count": 0, "mean_improvement": 0.0}
            actions.append(existing)
        count = int(existing["accepted_count"]) + 1
        previous = float(existing["mean_improvement"])
        existing["accepted_count"] = count
        existing["mean_improvement"] = round(previous + (float(improvement) - previous) / count, 6)
        actions.sort(key=lambda item: (item["accepted_count"], item["mean_improvement"]), reverse=True)
        entries[key] = actions[: self.max_actions_per_key]
        if len(entries) > self.max_keys:
            weakest = min(entries, key=lambda item: sum(action["accepted_count"] for action in entries[item]))
            del entries[weakest]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def snapshot(self) -> dict[str, Any]:
        return self.payload
