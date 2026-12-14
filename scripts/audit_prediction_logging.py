"""Audit prediction coverage across the database and live-results CSV.

This is intentionally read-only.  It answers whether every scored prediction
has a durable record, whether the CSV contains duplicates, and how much of the
historical log has real sportsbook odds attached.

Usage:
    python scripts/audit_prediction_logging.py
    python scripts/audit_prediction_logging.py --strict
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.database import Event, Fight, Prediction, Fighter, get_session, init_db
from config import PREDICTIONS_DIR


LIVE_LOG_PATH = PREDICTIONS_DIR / "live_accuracy.csv"


def _key(event: str, fighter_a: str, fighter_b: str) -> tuple[str, frozenset[str]]:
    return event.strip(), frozenset((fighter_a.strip(), fighter_b.strip()))


def audit(session) -> dict:
    csv_rows = []
    if LIVE_LOG_PATH.exists():
        with LIVE_LOG_PATH.open(newline="", encoding="utf-8") as handle:
            csv_rows = list(csv.DictReader(handle))

    csv_keys = [
        _key(row.get("event", ""), row.get("fighter_a", ""), row.get("fighter_b", ""))
        for row in csv_rows
    ]
    csv_counts = Counter(csv_keys)
    duplicate_csv_keys = sorted(key for key, count in csv_counts.items() if count > 1)

    db_predictions = session.query(Prediction, Fight, Event).join(
        Fight, Prediction.fight_id == Fight.id
    ).join(Event, Fight.event_id == Event.id).all()
    fighter_names = {
        fighter.id: fighter.name for fighter in session.query(Fighter).all()
    }
    db_keys = []
    for _, fight, event in db_predictions:
        db_keys.append(_key(
            event.name,
            fighter_names.get(fight.fighter_a_id, ""),
            fighter_names.get(fight.fighter_b_id, ""),
        ))

    csv_key_set = set(csv_keys)
    db_key_set = set(db_keys)
    rows_without_db_prediction = sorted(csv_key_set - db_key_set)
    db_predictions_without_csv_row = sorted(db_key_set - csv_key_set)
    rows_without_odds = sum(not (row.get("odds_favorite") or "").strip() for row in csv_rows)

    # A global fighter-pair match is useful for diagnosing historical damage,
    # but it is not safe to use as a repair key: the same matchup can happen
    # more than once. Report it separately from exact event-scoped coverage.
    global_unique_matches = 0
    global_event_mismatches = 0
    global_unmatched = 0
    for row in csv_rows:
        key = _key("", row.get("fighter_a", ""), row.get("fighter_b", ""))[1]
        candidates = {
            db_key[0] for db_key in db_keys if db_key[1] == key
        }
        if len(candidates) == 1:
            global_unique_matches += 1
            if row.get("event", "").strip() not in candidates:
                global_event_mismatches += 1
        elif not candidates:
            global_unmatched += 1

    return {
        "csv_rows": len(csv_rows),
        "csv_events": len({row.get("event", "").strip() for row in csv_rows if row.get("event")}),
        "csv_duplicate_keys": len(duplicate_csv_keys),
        "csv_rows_without_odds": rows_without_odds,
        "db_predictions": len(db_predictions),
        "db_events": len({event.name for _, _, event in db_predictions}),
        "csv_keys_without_db_prediction": len(rows_without_db_prediction),
        "db_keys_without_csv_row": len(db_predictions_without_csv_row),
        "global_unique_fighter_matches": global_unique_matches,
        "global_event_mismatches": global_event_mismatches,
        "global_unmatched_fighter_pairs": global_unmatched,
        "duplicate_examples": [list(key) for key in duplicate_csv_keys[:10]],
        "csv_only_examples": [list(key) for key in rows_without_db_prediction[:10]],
        "db_only_examples": [list(key) for key in db_predictions_without_csv_row[:10]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when CSV/DB coverage or duplicate checks are not clean",
    )
    args = parser.parse_args()

    init_db()
    session = get_session()
    try:
        report = audit(session)
    finally:
        session.close()

    print("Prediction logging audit")
    print(f"  CSV rows/events:             {report['csv_rows']}/{report['csv_events']}")
    print(f"  DB predictions/events:       {report['db_predictions']}/{report['db_events']}")
    print(f"  CSV duplicate keys:           {report['csv_duplicate_keys']}")
    print(f"  CSV rows without odds:        {report['csv_rows_without_odds']}")
    print(f"  CSV keys missing from DB:     {report['csv_keys_without_db_prediction']}")
    print(f"  DB keys missing from CSV:     {report['db_keys_without_csv_row']}")
    print(f"  Unique fighter-pair matches:  {report['global_unique_fighter_matches']}")
    print(f"  Cross-event matches:          {report['global_event_mismatches']}")
    print(f"  Unmatched fighter pairs:      {report['global_unmatched_fighter_pairs']}")
    for label in ("duplicate_examples", "csv_only_examples", "db_only_examples"):
        examples = report[label]
        if examples:
            print(f"  {label}: {examples}")

    clean = not any((
        report["csv_duplicate_keys"],
        report["csv_keys_without_db_prediction"],
        report["db_keys_without_csv_row"],
    ))
    return 0 if clean or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
