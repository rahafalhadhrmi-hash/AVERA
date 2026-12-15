import unittest
from decimal import Decimal
import pandas as pd

from agents.avera_agent import verify_citations
from agents.investigator_assistant import _chat_verification_pass


class AveraCitationRegressionTests(unittest.TestCase):

    def verify(self, text, **fields):
        features = pd.DataFrame([
            {"evidence_id": "A0001"}
        ])
        results = pd.DataFrame([
            {"evidence_id": "A0001", **fields}
        ])
        return verify_citations(text, features, results)

    def test_sentence_association(self):
        report = self.verify(
            "Only 3 rules were flagged [A0001::flagged]. "
            "Nine were applicable [A0001::applicable].",
            flagged=Decimal("3"),
            applicable=Decimal("9"),
        )
        self.assertTrue(report["all_valid"])
        self.assertTrue(_chat_verification_pass(report))

    def test_multiple_booleans(self):
        report = self.verify(
            "Persistent: True [A0001::persistent].\n\n"
            "- Within threshold: False [A0001::within].",
            persistent=True,
            within=False,
        )
        self.assertTrue(report["all_valid"])

    def test_exact_precision(self):
        report = self.verify(
            "Median interval: 0.033999999999991815 "
            "[A0001::interval].",
            interval=Decimal("0.033999999999991815"),
        )
        self.assertTrue(report["all_valid"])

    def test_unchecked_numeric_rejected(self):
        report = self.verify(
            "Several rules were flagged [A0001::count].",
            count=Decimal("3"),
        )
        self.assertFalse(report["all_valid"])
        self.assertFalse(_chat_verification_pass(report))

    def test_previous_value_not_reused(self):
        report = self.verify(
            "Count: 3 [A0001::first]. "
            "Unknown count [A0001::second].",
            first=Decimal("3"),
            second=Decimal("3"),
        )
        self.assertFalse(report["all_valid"])

    def test_incorrect_written_number(self):
        report = self.verify(
            "Eight rules were applicable [A0001::count].",
            count=Decimal("9"),
        )
        self.assertFalse(report["all_valid"])


if __name__ == "__main__":
    unittest.main()
