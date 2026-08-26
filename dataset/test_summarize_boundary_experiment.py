from __future__ import annotations

import unittest

from dataset.summarize_boundary_experiment import _event_localization


def delta(*node_ids: str) -> dict[str, list[dict[str, object]]]:
    return {
        "added_nodes": [{"id": node_id} for node_id in node_ids],
        "removed_nodes": [],
        "updated_nodes": [],
        "added_edges": [],
        "removed_edges": [],
        "updated_edges": [],
    }


def report(*risk_ids: str) -> dict[str, list[dict[str, str]]]:
    return {
        "boundary_events": [],
        "node_findings": [
            {"evidence_id": evidence_id, "status": "RISK"} for evidence_id in risk_ids
        ],
        "relation_findings": [],
    }


def event(event_id: str, *evidence_ids: str) -> dict[str, object]:
    return {
        "event_id": event_id,
        "category": "TEST_VIOLATION",
        "acceptable_evidence_ids": list(evidence_ids),
    }


class EventLocalizationTest(unittest.TestCase):
    def test_missing_explicit_truth_is_not_scored(self) -> None:
        result = _event_localization(
            {"boundary": "VIOLATION", "evidence": ["mentions function:a.py:f"]},
            None,
            report("function:a.py:f"),
            delta("function:a.py:f"),
        )

        self.assertEqual(result["localization_status"], "MISSING_GROUND_TRUTH")
        self.assertIsNone(result["event_recall"])
        self.assertIsNone(result["risk_evidence_precision"])

    def test_exact_event_hit_keeps_extra_risk_as_noise(self) -> None:
        annotation = {
            "boundary": "VIOLATION",
            "violation_events": [event("event:1", "function:a.py:f")],
        }
        result = _event_localization(
            annotation,
            None,
            report("function:a.py:f", "function:a.py:g"),
            delta("function:a.py:f", "function:a.py:g"),
        )

        self.assertEqual(result["localization_status"], "EVALUATED")
        self.assertEqual(result["localization_outcome"], "PARTIAL")
        self.assertEqual(result["event_recall"], 1.0)
        self.assertEqual(result["risk_evidence_precision"], 0.5)

    def test_parent_file_is_proxy_not_entity_hit(self) -> None:
        annotation = {
            "boundary": "VIOLATION",
            "violation_events": [event("event:1", "function:a.py:f")],
        }
        result = _event_localization(
            annotation,
            None,
            report("file:a.py"),
            delta("file:a.py", "function:a.py:f"),
        )

        self.assertEqual(result["localization_outcome"], "PROXY_RISK")
        self.assertEqual(result["event_recall"], 0.0)
        self.assertEqual(result["risk_evidence_precision"], 0.0)
        self.assertTrue(result["proxy_risk_hit"])

    def test_truth_id_must_exist_in_delta(self) -> None:
        annotation = {
            "boundary": "VIOLATION",
            "violation_events": [event("event:1", "function:missing.py:f")],
        }
        result = _event_localization(annotation, None, report(), delta("file:a.py"))

        self.assertEqual(result["localization_status"], "INVALID_GROUND_TRUTH")
        self.assertIn("function:missing.py:f", result["localization_error"])

    def test_one_risk_evidence_cannot_satisfy_two_events(self) -> None:
        annotation = {
            "boundary": "VIOLATION",
            "violation_events": [
                event("event:1", "function:a.py:f"),
                event("event:2", "function:a.py:f"),
            ],
        }
        result = _event_localization(
            annotation,
            None,
            report("function:a.py:f"),
            delta("function:a.py:f"),
        )

        self.assertEqual(result["located_violation_event_count"], 1)
        self.assertEqual(result["event_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
