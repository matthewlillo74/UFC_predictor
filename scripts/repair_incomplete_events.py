"""Automatically reconcile old incomplete events against the live UFCStats page.

Default is a dry run. The daily workflow uses ``--apply`` after the normal
pipeline load, so a future stale replacement or entirely unresolved placeholder
card is repaired before the integrity check runs. Ambiguous mappings fail loudly
and are left untouched for manual review.
"""

import argparse
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger

from src.database import Event, Fight, Prediction, get_session, init_db
from scripts.repair_event_results import (
    _result_values,
    rebuild_unresolved_event,
    reconcile_event,
    stale_unresolved_rows,
)


def incomplete_events(session, threshold_days: int) -> list[Event]:
    cutoff = datetime.utcnow() - timedelta(days=threshold_days)
    events = session.query(Event).filter(Event.date.isnot(None), Event.date < cutoff).all()
    return [
        event for event in events
        if session.query(Fight).filter_by(event_id=event.id).filter(
            Fight.winner_id.is_(None), Fight.finish_round.is_(None)
        ).count()
    ]


def repair_one(session, event: Event, apply: bool) -> bool:
    fights = session.query(Fight).filter_by(event_id=event.id).all()
    if fights and all(fight.winner_id is None and fight.finish_round is None for fight in fights):
        return rebuild_unresolved_event(session, event, apply) == 0

    matches, problems = reconcile_event(session, event)
    if problems:
        for problem in problems:
            logger.error(f"Event {event.id}: {problem}")
        session.rollback()
        return False

    matched_ids = {match["fight"].id for match in matches}
    stale_rows = stale_unresolved_rows(fights, matched_ids)
    if not apply:
        logger.info(f"Event {event.id}: dry run would remove {len(stale_rows)} stale row(s)")
        session.rollback()
        return True

    for fight in stale_rows:
        prediction = session.query(Prediction).filter_by(fight_id=fight.id).first()
        if prediction:
            session.delete(prediction)
        session.delete(fight)
    for match in matches:
        fight = match["fight"]
        if fight.winner_id is not None or fight.finish_round is not None:
            continue
        values = _result_values(fight, match["fd"], match["live_a"].id, match["live_b"].id)
        for key, value in values.items():
            setattr(fight, key, value)
    session.commit()
    logger.success(f"Event {event.id}: reconciled and removed {len(stale_rows)} stale row(s)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Commit verified repairs")
    parser.add_argument("--threshold-days", type=int, default=5)
    args = parser.parse_args()

    init_db()
    session = get_session()
    events = incomplete_events(session, args.threshold_days)
    logger.info(f"Found {len(events)} incomplete event(s) older than {args.threshold_days} days")
    failures = [event.id for event in events if not repair_one(session, event, args.apply)]
    session.close()
    if failures:
        logger.error(f"Unrepaired incomplete event IDs: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
