"""Utilities for leakage-resistant expanding-window evaluation."""

from __future__ import annotations

from typing import Iterator

import pandas as pd


def expanding_time_splits(
    df: pd.DataFrame,
    *,
    min_train_size: int = 1000,
    test_size: int = 250,
    folds: int = 4,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield chronological train/test blocks with no future-data leakage."""
    if folds < 1 or min_train_size < 1 or test_size < 1:
        raise ValueError("folds, min_train_size, and test_size must be positive")
    if "fight_date" not in df.columns:
        raise ValueError("DataFrame must contain fight_date")

    ordered = df.sort_values("fight_date").reset_index(drop=True)
    first_test = len(ordered) - folds * test_size
    if first_test < min_train_size:
        raise ValueError(
            f"Not enough rows ({len(ordered)}) for {folds} folds of {test_size} "
            f"with {min_train_size} training rows"
        )

    for fold in range(folds):
        test_start = first_test + fold * test_size
        test_end = min(test_start + test_size, len(ordered))
        train = ordered.iloc[:test_start].copy()
        test = ordered.iloc[test_start:test_end].copy()
        if not test.empty:
            yield train, test
