from __future__ import annotations

import unittest

from brandscene.candidate_selection import BestCandidateTracker, assess_candidate


def _candidate(candidate_id: str, *, score: float, visual_pass: bool = True, ocr_fail: bool = False):
    return assess_candidate(
        candidate_id=candidate_id,
        stage="test",
        quality_report={
            "errors": [],
            "warnings": [{"type": "ocr_text_mismatch"}] if ocr_fail else [],
        },
        visual_qa_report={"checks": {"background": {"pass": visual_pass}}},
        aesthetic_report={"score": score},
    )


class CandidateSelectionTests(unittest.TestCase):
    def test_hard_gate_wins_over_aesthetic_score(self) -> None:
        tracker = BestCandidateTracker(_candidate("base", score=0.6))
        accepted = tracker.consider(
            _candidate("pretty_but_wrong", score=0.99, ocr_fail=True), reason="test"
        )
        self.assertFalse(accepted)
        self.assertEqual(tracker.best["candidate_id"], "base")

    def test_tie_is_rejected_and_stops(self) -> None:
        tracker = BestCandidateTracker(_candidate("base", score=0.8))
        self.assertFalse(tracker.consider(_candidate("tie", score=0.8), reason="test"))
        self.assertTrue(tracker.to_dict()["stopped_on_no_improvement"])

    def test_fewer_high_failures_is_accepted(self) -> None:
        tracker = BestCandidateTracker(_candidate("base", score=0.9, visual_pass=False))
        self.assertTrue(tracker.consider(_candidate("fixed", score=0.7), reason="test"))


if __name__ == "__main__":
    unittest.main()
