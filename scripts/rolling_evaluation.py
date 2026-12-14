"""Run expanding-window, out-of-time model evaluation.

Usage:
    python scripts/rolling_evaluation.py
    python scripts/rolling_evaluation.py --folds 4 --test-size 250
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from loguru import logger

from config import FEATURE_COLUMNS, PROCESSED_DIR
from src.evaluation.rolling import expanding_time_splits
from src.models.predict import UFCPredictor


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(PROCESSED_DIR / "training_dataset.csv"))
    parser.add_argument("--min-train-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=250)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset, parse_dates=["fight_date"])
    df["fight_date"] = pd.to_datetime(df["fight_date"], format="mixed", errors="coerce")
    if df["fight_date"].isna().any():
        raise ValueError("Dataset contains invalid fight_date values")

    rows = []
    for number, (train, test) in enumerate(
        expanding_time_splits(
            df,
            min_train_size=args.min_train_size,
            test_size=args.test_size,
            folds=args.folds,
        ),
        start=1,
    ):
        logger.info(
            f"Fold {number}: train {len(train)} through {train.fight_date.max().date()} | "
            f"test {len(test)} from {test.fight_date.min().date()} to {test.fight_date.max().date()}"
        )
        predictor = UFCPredictor()
        predictor.train(train)
        metrics = predictor.evaluate(test)
        metrics.update(
            fold=number,
            train_fights=len(train),
            test_start=str(test.fight_date.min().date()),
            test_end=str(test.fight_date.max().date()),
        )
        rows.append(metrics)
        logger.info(
            f"Fold {number}: accuracy={metrics['accuracy']:.3f}, "
            f"log_loss={metrics['log_loss']:.4f}, brier={metrics['brier_score']:.4f}"
        )

    summary = pd.DataFrame(rows)
    print(summary[["fold", "train_fights", "n_fights", "accuracy", "log_loss", "brier_score"]].to_string(index=False))
    print("\nMean metrics:")
    print(summary[["accuracy", "log_loss", "brier_score"]].mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
