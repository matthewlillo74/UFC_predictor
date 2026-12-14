import unittest

import pandas as pd
from unittest.mock import Mock

from src.evaluation.rolling import expanding_time_splits
from scripts.check_data_integrity import check_sqlite_integrity


class RollingEvaluationTests(unittest.TestCase):
    def test_splits_are_chronological_and_expanding(self):
        df = pd.DataFrame({
            "fight_date": pd.date_range("2020-01-01", periods=12),
            "winner": range(12),
        })
        splits = list(expanding_time_splits(df, min_train_size=4, test_size=2, folds=3))
        self.assertEqual([(len(train), len(test)) for train, test in splits], [(6, 2), (8, 2), (10, 2)])
        for train, test in splits:
            self.assertLess(train.fight_date.max(), test.fight_date.min())

    def test_rejects_insufficient_history(self):
        df = pd.DataFrame({"fight_date": pd.date_range("2020-01-01", periods=5)})
        with self.assertRaises(ValueError):
            list(expanding_time_splits(df, min_train_size=4, test_size=2, folds=2))

    def test_sqlite_integrity_check_reports_non_ok_result(self):
        session = Mock()
        session.execute.return_value.scalar.return_value = "malformed"
        self.assertEqual(len(check_sqlite_integrity(session)), 1)


if __name__ == "__main__":
    unittest.main()
