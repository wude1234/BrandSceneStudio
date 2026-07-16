from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from brandscene.experience_memory import ExperienceMemory


class ExperienceMemoryTests(unittest.TestCase):
    def test_memory_keeps_only_top_three_accepted_actions_per_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = ExperienceMemory(Path(temp_dir) / "memory.json")
            for index in range(5):
                memory.record_accepted(
                    product_category="beauty",
                    ad_category="clean",
                    failed_commitment="lighting.local_coherence",
                    action=f"action_{index}",
                    improvement=float(index),
                )
            entries = next(iter(memory.snapshot()["entries"].values()))
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0]["action"], "action_4")


if __name__ == "__main__":
    unittest.main()
