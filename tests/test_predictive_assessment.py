import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agents import predictive_assessment as pa

class PredictiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'Case_test'
        (self.root / 'analysis').mkdir(parents=True)
        (self.root / 'evidence_manifest.json').write_text(json.dumps({'case_id': self.root.name}))
        self.fp = patch.object(pa, 'fingerprint', return_value='baseline').start()
        self.addCleanup(patch.stopall)

    def answer(self, *args, **kwargs):
        return {'answer': 'Purpose undetermined [E1::status]', 'verification_pass': True, 'status': 'verified'}

    def test_save_and_load(self):
        record = pa.generate_assessment(self.root, self.answer)
        self.assertEqual(record, pa.load_assessment(self.root))
        self.assertEqual(record['status'], 'hypotheses_review_required')

    def test_reject_failed_gate(self):
        with self.assertRaises(ValueError):
            pa.generate_assessment(self.root, lambda *a, **k: {'verification_pass': False})
        self.assertIsNone(pa.load_assessment(self.root))

    def test_stale(self):
        pa.generate_assessment(self.root, self.answer)
        self.fp.return_value = 'changed'
        self.assertIsNone(pa.load_assessment(self.root))

    def test_changed_during_generation(self):
        self.fp.side_effect = ['before', 'after']
        with self.assertRaises(RuntimeError):
            pa.generate_assessment(self.root, self.answer)

    def test_reexamination(self):
        (self.root / 'evidence_manifest.json').write_text(json.dumps({'case_id': self.root.name, 'memory_analysis_requires_reexamination': True}))
        with self.assertRaises(ValueError):
            pa.generate_assessment(self.root, self.answer)
