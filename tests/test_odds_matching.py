import unittest
from unittest.mock import Mock

from src.database import Fighter
from src.ingestion.odds_scraper import match_odds_to_db_fighters
from src.betting.value_detector import kelly_fraction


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


if __name__ == "__main__":
    unittest.main()
