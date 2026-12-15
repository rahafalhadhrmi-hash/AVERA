import unittest
from agents.report_assessment import assessment_sections

class ReportAssessmentTests(unittest.TestCase):
    def test_significant_findings_and_limits(self):
        m = {'evidence_items':[{'evidence_id':'E1','analysis':{'status':'recovered','extracted':{'tamper_assessment':'SUSPICIOUS','tamper_findings':[{'rule_id':'R1','severity':'high','summary':'Recorded inconsistency'}]}}}], 'correlations':[{'finding_id':'C1','status':'CONFLICTING','summary':'Outside envelope'}]}
        sections = dict(assessment_sections(m))
        self.assertTrue(any('R1' in x for x in sections['Significant forensic findings']))
        self.assertTrue(any('C1' in x for x in sections['Investigative conclusion']))
        self.assertIn('malicious intent', sections['Intent and attribution limitations'][0])
    def test_empty(self):
        self.assertIn('No additional', dict(assessment_sections({}))['Investigative conclusion'][0])
