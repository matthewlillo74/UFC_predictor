"""Fail-fast health check for unattended pipeline runs.

Checks the database invariants plus the production model artifacts. This is
read-only and safe to run before publishing automated changes.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import Prediction, Fight, get_session, init_db
from src.models.predict import UFCPredictor
from scripts.check_data_integrity import (
    check_duplicate_fights,
    check_sqlite_integrity,
    check_stuck_events,
)


def run_health_check() -> dict:
    init_db()
    session = get_session()
    problems = []
    try:
        problems.extend(check_sqlite_integrity(session))
        problems.extend(check_duplicate_fights(session))
        problems.extend(check_stuck_events(session))

        orphan_predictions = (
            session.query(Prediction)
            .outerjoin(Fight, Prediction.fight_id == Fight.id)
            .filter(Fight.id.is_(None))
            .count()
        )
        if orphan_predictions:
            problems.append(f"{orphan_predictions} prediction(s) reference missing fights")
    finally:
        session.close()

    model_loaded = False
    method_calibrated = False
    try:
        predictor = UFCPredictor()
        predictor.load()
        model_loaded = True
        method_calibrated = predictor.method_model_calibrated is not None
        if not method_calibrated:
            problems.append("production model is missing method probability calibration")
    except Exception as exc:
        problems.append(f"production model failed to load: {exc}")

    return {
        "healthy": not problems,
        "problems": problems,
        "model_loaded": model_loaded,
        "method_calibrated": method_calibrated,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_health_check()
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["healthy"]:
        print("System health check passed: database and production model are healthy")
    else:
        print("System health check failed:")
        for problem in report["problems"]:
            print(f"  - {problem}")
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
