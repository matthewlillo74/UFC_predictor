import unittest
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database import Base, BettingOdds, Event, Fight, Fighter, Prediction
from src.evaluation.performance_tracker import PerformanceTracker


class PerformanceTrackerTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine)()
        self.a = Fighter(name="Fighter A", name_normalized="fighter a")
        self.b = Fighter(name="Fighter B", name_normalized="fighter b")
        self.event = Event(name="Test Event", date=datetime(2026, 1, 1))
        self.session.add_all([self.a, self.b, self.event])
        self.session.flush()
        self.fight = Fight(
            event_id=self.event.id, fighter_a_id=self.a.id, fighter_b_id=self.b.id,
            fight_date=datetime(2026, 1, 1), winner_id=self.b.id,
            method="Decision", finish_round=3,
        )
        self.session.add(self.fight)
        self.session.flush()
        self.session.add(Prediction(
            fight_id=self.fight.id, model_version="test",
            prob_fighter_a=0.30, prob_fighter_b=0.70,
            predicted_winner_id=self.b.id, confidence_score=0.70,
            prob_ko_tko=0.2, prob_submission=0.1, prob_decision=0.7,
            was_correct=True, method_correct=True, round_correct=True,
        ))
        self.session.commit()

    def tearDown(self):
        self.session.close()
        self.engine.dispose()

    def test_calibration_uses_picked_side_confidence(self):
        summary = PerformanceTracker(self.session).get_summary()
        self.assertEqual(summary["confidence_brier"], 0.09)
        self.assertAlmostEqual(summary["confidence_log_loss"], 0.3567, places=3)

    def test_roi_requires_closing_odds_by_default(self):
        self.session.add(BettingOdds(
            fight_id=self.fight.id, odds_fighter_a=100, odds_fighter_b=-120,
            implied_prob_a=0.5, implied_prob_b=0.545, is_opening=True,
        ))
        self.session.commit()
        result = PerformanceTracker(self.session).simulate_roi(min_edge=0.01)
        self.assertIn("error", result)

    def test_roi_does_not_count_extreme_longshot_as_bettable_value(self):
        self.session.add(BettingOdds(
            fight_id=self.fight.id,
            odds_fighter_a=1200,
            odds_fighter_b=-1200,
            implied_prob_a=0.08,
            implied_prob_b=0.92,
            is_closing=True,
        ))
        self.session.commit()
        result = PerformanceTracker(self.session).simulate_roi(min_edge=0.05)
        self.assertIn("error", result)

    def test_method_breakdown_reports_predicted_and_actual_methods(self):
        breakdown = PerformanceTracker(self.session).get_method_breakdown()
        row = breakdown[breakdown["predicted_method"] == "Decision"].iloc[0]
        self.assertEqual(row["Decision"], 1)


if __name__ == "__main__":
    unittest.main()
