import unittest
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database import Base, EloRating, Fighter
from src.features.elo_calculator import EloCalculator


class EloCalculatorTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine)()

    def tearDown(self):
        self.session.close()
        self.engine.dispose()

    def test_leaderboard_uses_one_latest_row_even_when_timestamps_tie(self):
        fighter = Fighter(name="Test Fighter", name_normalized="test fighter")
        opponent = Fighter(name="Opponent", name_normalized="opponent")
        self.session.add_all([fighter, opponent])
        self.session.flush()

        timestamp = datetime(2026, 1, 1)
        self.session.add_all([
            EloRating(fighter_id=fighter.id, rating=1500, recorded_at=timestamp),
            EloRating(fighter_id=fighter.id, rating=1600, recorded_at=timestamp),
            EloRating(fighter_id=opponent.id, rating=1501, recorded_at=timestamp),
        ])
        self.session.commit()

        calculator = EloCalculator(self.session)
        leaderboard = calculator.get_leaderboard(top_n=10)

        names = [entry["name"] for entry in leaderboard]
        self.assertEqual(names.count("Test Fighter"), 1)
        self.assertEqual(calculator.get_rating(fighter.id), 1600)
        self.assertEqual(leaderboard[0]["name"], "Test Fighter")


if __name__ == "__main__":
    unittest.main()
