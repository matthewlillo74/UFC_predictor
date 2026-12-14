"""Produce a read-only reconciliation report for live prediction history.

The report never relinks, updates, or deletes records.  A fighter pair is only
considered an exact match when the event and both fighters match.  A unique
fighter-pair match on another event is reported separately because it may be a
pipeline error or a rematch and is not safe to repair automatically.

Usage:
    python scripts/reconcile_prediction_logging.py
    python scripts/reconcile_prediction_logging.py --json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PREDICTIONS_DIR
from src.database import Event, Fight, Fighter, Prediction, get_session, init_db


LIVE_LOG_PATH = PREDICTIONS_DIR / "live_accuracy.csv"


def pair_key(fighter_a: str, fighter_b: str) -> frozenset[str]:
    return frozenset((fighter_a.strip(), fighter_b.strip()))


def build_report(session) -> dict:
    with LIVE_LOG_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    names = {fighter.id: fighter.name for fighter in session.query(Fighter).all()}
    predictions = session.query(Prediction, Fight, Event).join(
        Fight, Prediction.fight_id == Fight.id
    ).join(Event, Fight.event_id == Event.id).all()

    report_sources = {}
    for report_path in PREDICTIONS_DIR.glob("*.txt"):
        report_text = report_path.read_text(encoding="utf-8", errors="ignore")
        for line in report_text.splitlines():
            if line.startswith("MATCHUP: ") and " vs " in line[9:]:
                fighter_a, fighter_b = line[9:].split(" vs ", 1)
                report_sources.setdefault(pair_key(fighter_a, fighter_b), []).append(
                    report_path.name
                )

    exact = []
    cross_event = []
    unmatched = []
    ambiguous = []

    for row_number, row in enumerate(rows, start=2):
        event_name = (row.get("event") or "").strip()
        fighter_a = (row.get("fighter_a") or "").strip()
        fighter_b = (row.get("fighter_b") or "").strip()
        key = pair_key(fighter_a, fighter_b)
        candidates = [
            {
                "event": event.name,
                "fight_id": fight.id,
                "prediction_id": prediction.id,
                "fighter_a": names.get(fight.fighter_a_id, ""),
                "fighter_b": names.get(fight.fighter_b_id, ""),
            }
            for prediction, fight, event in predictions
            if pair_key(
                names.get(fight.fighter_a_id, ""),
                names.get(fight.fighter_b_id, ""),
            ) == key
        ]
        item = {
            "csv_row": row_number,
            "event": event_name,
            "fighter_a": fighter_a,
            "fighter_b": fighter_b,
            "candidates": candidates,
            "report_files": report_sources.get(key, []),
        }
        if len(candidates) == 1:
            (exact if candidates[0]["event"] == event_name else cross_event).append(item)
        elif len(candidates) == 0:
            unmatched.append(item)
        else:
            ambiguous.append(item)

    return {
        "csv_path": str(LIVE_LOG_PATH),
        "csv_rows": len(rows),
        "exact_event_matches": exact,
        "cross_event_unique_matches": cross_event,
        "ambiguous_fighter_pair_matches": ambiguous,
        "unmatched_rows": unmatched,
        "summary": {
            "exact_event_matches": len(exact),
            "cross_event_unique_matches": len(cross_event),
            "ambiguous_fighter_pair_matches": len(ambiguous),
            "unmatched_rows": len(unmatched),
            "unmatched_rows_backed_by_report": sum(
                bool(item["report_files"]) for item in unmatched
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args()

    init_db()
    session = get_session()
    try:
        report = build_report(session)
    finally:
        session.close()

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print("Prediction logging reconciliation (read-only)")
        for label, count in report["summary"].items():
            print(f"  {label.replace('_', ' ')}: {count}")
        for label in ("cross_event_unique_matches", "ambiguous_fighter_pair_matches"):
            for item in report[label]:
                candidate = item["candidates"]
                target = candidate[0]["event"] if candidate else "multiple candidates"
                print(f"  REVIEW row {item['csv_row']}: {item['event']} | "
                      f"{item['fighter_a']} vs {item['fighter_b']} | candidate: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
