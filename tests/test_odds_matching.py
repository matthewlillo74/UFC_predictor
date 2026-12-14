import unittest
from unittest.mock import Mock

from src.database import Fighter
from src.ingestion.odds_scraper import match_odds_to_db_fighters
from src.betting.value_detector import kelly_fraction, classify_value, analyze_fight_value


class OddsMatchingTests(unittest.TestCase):
    def test_kelly_fraction_is_conservative_and_capped(self):
        self.assertEqual(kelly_fraction(0.50, 150), 0.02)
        self.assertEqual(kelly_fraction(0.40, -110), 0.0)

    def test_rejects_self_match_after_fuzzy_name_resolution(self):
        fighter = Fighter(name="Test Fighter", name_normalized="test fighter")
        session = Mock()
        session.query.return_value.all.return_value = [fighter]

        result = match_odds_to_db_fighters([
            {
                "fighter_a": "Test Fighter",
                "fighter_b": "Test Fighter",
                "odds_a": -110,
                "odds_b": -110,
            }
        ], session)

        self.assertFalse(result[0]["matched"])
        self.assertEqual(result[0]["fighter_a_id"], result[0]["fighter_b_id"])

    def test_longshot_edge_is_upset_watch_not_normal_value(self):
        result = classify_value(0.25, 0.08, 1100)
        self.assertTrue(result["mathematical_value"])
        self.assertTrue(result["upset_watch"])
        self.assertFalse(result["bettable_value"])
        self.assertEqual(result["recommendation"], "UPSET_WATCH_ONLY")

    def test_upset_uses_market_underdog_not_model_underdog(self):
        result = analyze_fight_value("Favorite", "Underdog", 0.70, -500, 350)
        self.assertEqual(result["upset_fighter"], "Underdog")


if __name__ == "__main__":
    unittest.main()
