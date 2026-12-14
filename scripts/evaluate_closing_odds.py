"""Evaluate value bets using only stored closing odds.

Usage:
    python scripts/evaluate_closing_odds.py
    python scripts/evaluate_closing_odds.py --min-edge 0.08
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import get_session, init_db
from src.evaluation.performance_tracker import PerformanceTracker


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-edge", type=float, default=0.05)
    args = parser.parse_args()

    init_db()
    session = get_session()
    try:
        result = PerformanceTracker(session).simulate_roi(
            min_edge=args.min_edge, closing_only=True
        )
    finally:
        session.close()

    if "error" in result:
        print(result["error"])
        return 0

    print("Closing-odds value-bet evaluation")
    print(f"  Bets:       {result['total_bets']}")
    print(f"  Record:     {result['wins']}-{result['losses']}")
    print(f"  Staked:     ${result['total_staked']:,.2f}")
    print(f"  Profit:     ${result['total_profit']:+,.2f}")
    print(f"  ROI:        {result['roi_pct']:+.2f}%")
    print(f"  Min edge:   {result['min_edge_used']:.1%}")
    print("  Odds source: closing snapshots only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
