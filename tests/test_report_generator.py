import unittest
from datetime import datetime

from src.explainability.report_generator import ReportGenerator


PREDICTION = {
    "fighter_a": "Fighter A",
    "fighter_b": "Fighter B",
    "prob_fighter_a": 0.60,
    "prob_fighter_b": 0.40,
    "predicted_winner": "Fighter A",
    "confidence": 0.60,
    "method_probabilities": {"ko_tko": 0.30, "submission": 0.20, "decision": 0.50},
    "round_probabilities": {"under_2_5": 0.40, "over_2_5": 0.60},
    "explanation": {},
    "model_version": "test",
}


class ReportGeneratorTests(unittest.TestCase):
    def test_no_odds_does_not_present_synthetic_market_probability(self):
        report = ReportGenerator().generate_fight_report(
            PREDICTION,
            event_name="Test Event",
            fight_date=datetime(2026, 1, 1),
        )

        self.assertIn("No sportsbook odds available", report)
        self.assertNotIn("Market implied probability", report)
        self.assertNotIn("VALUE BET DETECTED", report)

    def test_real_odds_enable_market_comparison(self):
        report = ReportGenerator().generate_fight_report(
            PREDICTION,
            odds_data={"implied_prob_a": 0.50},
            event_name="Test Event",
            fight_date=datetime(2026, 1, 1),
        )

        self.assertIn("Market implied probability", report)
        self.assertIn("Edge: +10.0%", report)


if __name__ == "__main__":
    unittest.main()
