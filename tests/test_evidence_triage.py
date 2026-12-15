import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.evidence_triage import triage_evidence, validate_plan
from core.evidence_processor import process_evidence


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        self.request = kwargs
        return type("Response", (), {"content": [type("Block", (), {"text": json.dumps(self.payload)})()]})()


class TriageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "sample.unknown"
        self.path.write_bytes(b"example")

    def test_off_never_calls_provider(self):
        result = triage_evidence(self.path)
        self.assertEqual(result["effective_mode"], "deterministic")

    def test_valid_plan(self):
        client = FakeClient({"recommended_format": "UNKNOWN", "priority": "high", "reason": "Review unsupported artifact", "limitations": []})
        result = triage_evidence(self.path, mode="claude", client=client, model="test-model")
        self.assertEqual(result["validation"], "accepted")
        self.assertEqual(client.calls, 1)
        self.assertNotIn(str(self.path), str(client.request))

    def test_invalid_parser_falls_back(self):
        client = FakeClient({"recommended_format": "DJI_DAT", "priority": "high", "reason": "Guess", "limitations": []})
        result = triage_evidence(self.path, mode="claude", client=client, model="test-model")
        self.assertEqual(result["validation"], "fallback")
        self.assertEqual(result["plan"]["recommended_format"], "UNKNOWN")

    def test_missing_key_falls_back(self):
        with patch.dict("os.environ", {"ANTHROPIC_MODEL": "test-model", "ANTHROPIC_API_KEY": ""}):
            result = triage_evidence(self.path, mode="claude")
        self.assertEqual(result["validation"], "fallback")

    def test_processor_writes_audit_and_keeps_routing(self):
        client = FakeClient({"recommended_format": "UNKNOWN", "priority": "low", "reason": "Unknown type", "limitations": []})
        case_dir = Path(self.temp.name) / "case"
        with patch.dict("os.environ", {"ANTHROPIC_MODEL": "test-model"}):
            result = process_evidence(self.path, case_dir, triage_mode="claude", triage_client=client)
        self.assertEqual(result.evidence_format, "UNKNOWN")
        self.assertEqual(len(list((case_dir / "triage_audit").glob("*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
