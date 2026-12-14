import unittest

from scripts.recover_predictions_from_reports import parse_report_matchup


REPORT = """Generated: 2026-03-15 16:29 UTC

MATCHUP: Fighter A vs Fighter B

WINNER PREDICTION
  Fighter A: 60.0%
  Fighter B: 40.0%

METHOD OF VICTORY
  KO / TKO:    30.0%
  Submission:  20.0%
  Decision:    50.0%

ROUNDS
  Fight ends early (under 2.5): 25.0%
  Goes the distance:            75.0%
"""


class PredictionRecoveryTests(unittest.TestCase):
    def test_parser_extracts_all_required_probabilities(self):
        result = parse_report_matchup(REPORT, "Fighter A", "Fighter B")
        self.assertIsNotNone(result)
        self.assertEqual(result["prob_fighter_a"], 0.60)
        self.assertEqual(result["prob_submission"], 0.20)
        self.assertEqual(result["prob_under"], 0.25)

    def test_parser_accepts_reversed_report_order(self):
        result = parse_report_matchup(REPORT, "Fighter B", "Fighter A")
        self.assertIsNotNone(result)
        self.assertEqual(result["prob_fighter_a"], 0.40)
        self.assertEqual(result["prob_fighter_b"], 0.60)

    def test_parser_rejects_incomplete_report(self):
        self.assertIsNone(parse_report_matchup("MATCHUP: Fighter A vs Fighter B", "Fighter A", "Fighter B"))


if __name__ == "__main__":
    unittest.main()
