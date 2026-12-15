import json
import tempfile
import unittest
from pathlib import Path
from agents.case_triage import plan_case, validate_case_plan, inventory_case

class MockClaude:
    def __init__(self, plan):
        self.plan = plan
        self.calls = 0
        self.prompt = ''
        self.messages = self
    def create(self, **kwargs):
        self.calls += 1
        self.prompt = kwargs['messages'][0]['content']
        return type('Response',(),{'content':[type('Block',(),{'text':json.dumps(self.plan)})()]})()

class CaseTriageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = [root/'flight.dat',root/'photo.jpg',root/'unknown.xyz']
        for p in self.paths: p.write_bytes(b'fake')
        self.plan = {'examination_order':['A0002','A0001','A0003'],
                     'priorities':{'A0001':'high','A0002':'normal','A0003':'low'},
                     'relationships':[{'artifact_ids':['A0001','A0002'],
                                       'hypothesis':'Possible shared event',
                                       'verification_step':'Compare independently verified times'}],
                     'limitations':['Metadata only']}
    def tearDown(self): self.tmp.cleanup()
    def test_fallback_preserves_all(self):
        record,_ = plan_case(self.paths)
        self.assertEqual(record['plan']['examination_order'],['A0001','A0002','A0003'])
    def test_valid_claude_plan(self):
        client = MockClaude(self.plan)
        record,_ = plan_case(self.paths,mode='claude',client=client,model='test')
        self.assertEqual(record['validation'],'accepted')
        self.assertEqual(client.calls,1)
        self.assertNotIn(str(self.paths[0]),client.prompt)
        self.assertNotIn('fake',client.prompt)
    def test_omitted_artifact_falls_back(self):
        plan = dict(self.plan,examination_order=['A0002','A0001'])
        record,_ = plan_case(self.paths,mode='claude',client=MockClaude(plan),model='test')
        self.assertEqual(record['validation'],'fallback')
    def test_unknown_reference_falls_back(self):
        plan = dict(self.plan,relationships=[{'artifact_ids':['A0001','A9999'],
          'hypothesis':'x','verification_step':'y'}])
        record,_ = plan_case(self.paths,mode='claude',client=MockClaude(plan),model='test')
        self.assertEqual(record['validation'],'fallback')
    def test_no_api_key_falls_back(self):
        record,_ = plan_case(self.paths,mode='claude',model='test')
        self.assertEqual(record['effective_mode'],'deterministic')
    def test_duplicate_artifact_rejected(self):
        plan = dict(self.plan,examination_order=['A0001','A0001','A0003'])
        with self.assertRaises(ValueError):
            validate_case_plan(plan,inventory_case(self.paths)[0])

if __name__=='__main__': unittest.main()
