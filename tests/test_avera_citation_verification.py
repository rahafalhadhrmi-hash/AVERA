import unittest
from decimal import Decimal

import pandas as pd

from agents.avera_agent import verify_citations
from agents.investigator_assistant import _chat_verification_pass


class AveraCitationVerificationTests(unittest.TestCase):

    def setUp(self):
        self.features = pd.DataFrame([
            {"evidence_id": "A0001"}
        ])
        self.results = pd.DataFrame([{
            "evidence_id": "A0001",
            "tamper_max_gap_s": Decimal("5.134"),
            "tamper_median_interval_s":
                Decimal("0.033999999999991815"),
            "tamper_flagged_rule_count": Decimal("3"),
            "check_tamper_no_backwards_time": True,
        }])

    def verify(self, statement):
        report = verify_citations(
            statement, self.features, self.results
        )
        return _chat_verification_pass(report)

    def test_exact_decimal(self):
        self.assertTrue(self.verify(
            "Gap: 5.134 seconds "
            "[A0001::tamper_max_gap_s]."
        ))

    def test_long_decimal_precision(self):
        self.assertTrue(self.verify(
            "Interval: 0.033999999999991815 seconds "
            "[A0001::tamper_median_interval_s]."
        ))

    def test_incorrect_value_rejected(self):
        self.assertFalse(self.verify(
            "Gap: 6.134 seconds "
            "[A0001::tamper_max_gap_s]."
        ))

    def test_ambiguous_numbers_rejected(self):
        self.assertFalse(self.verify(
            "3 of 9 checks "
            "[A0001::tamper_flagged_rule_count]."
        ))

    def test_unchecked_boolean_rejected(self):
        self.assertFalse(self.verify(
            "No backwards timestamps "
            "[A0001::check_tamper_no_backwards_time]."
        ))

    def test_explicit_boolean_accepted(self):
        self.assertTrue(self.verify(
            "Value: True "
            "[A0001::check_tamper_no_backwards_time]."
        ))

    def test_nonexistent_field_rejected(self):
        self.assertFalse(self.verify(
            "Gap: 5.134 seconds "
            "[A0001::nonexistent_field]."
        ))


if __name__ == "__main__":
    unittest.main()
