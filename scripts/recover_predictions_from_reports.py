"""Recover missing Prediction rows from archived report text and live results.

Default mode is a dry run.  ``--apply`` creates a database backup and inserts
only rows with an exact event/fighter fight row plus complete probability data
found in an archived report and outcome labels found in live_accuracy.csv.
Cross-event mismatches and the missing fight row are never auto-repaired.
"""

import argparse
import csv
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, PREDICTIONS_DIR
from src.database import Event, Fight, Fighter, Prediction, get_session, init_db


LIVE_LOG_PATH = PREDICTIONS_DIR / "live_accuracy.csv"
BACKUP_DIR = DATA_DIR / "backups"


def pair_key(a: str, b: str) -> frozenset[str]:
    return frozenset((a.strip(), b.strip()))


def _percent(block: str, label: str) -> float | None:
    match = re.search(rf"(?m)^\s*{re.escape(label)}:\s*([0-9.]+)%", block)
    return float(match.group(1)) / 100 if match else None


def parse_report_matchup(text: str, fighter_a: str, fighter_b: str) -> dict | None:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("MATCHUP: ") or " vs " not in line[9:]:
            continue
        report_a, report_b = line[9:].split(" vs ", 1)
        if pair_key(report_a, report_b) != pair_key(fighter_a, fighter_b):
            continue

        next_matchup = next(
            (i for i in range(index + 1, len(lines)) if lines[i].startswith("MATCHUP: ")),
            len(lines),
        )
        block = "\n".join(lines[index:next_matchup])
        winner_a = _percent(block, fighter_a)
        winner_b = _percent(block, fighter_b)
        ko = _percent(block, "KO / TKO")
        submission = _percent(block, "Submission")
        decision = _percent(block, "Decision")
        under_match = re.search(
            r"Fight ends early \(under ([23]\.5)\):\s*([0-9.]+)%", block
        )
        generated = re.search(r"Generated:\s*([^\r\n]+?) UTC", text)
        generated_at = None
        if generated:
            try:
                generated_at = datetime.strptime(generated.group(1).strip(), "%Y-%m-%d %H:%M")
            except ValueError:
                pass

        values = [winner_a, winner_b, ko, submission, decision, under_match]
        if any(value is None for value in values):
            return None
        return {
            "prob_fighter_a": winner_a,
            "prob_fighter_b": winner_b,
            "prob_ko_tko": ko,
            "prob_submission": submission,
            "prob_decision": decision,
            "prob_under": float(under_match.group(2)) / 100,
            "predicted_at": generated_at,
            "narrative": block,
        }
    return None


def _report_data(event_name: str, fighter_a: str, fighter_b: str) -> dict | None:
    for report_path in sorted(PREDICTIONS_DIR.glob("*.txt")):
        text = report_path.read_text(encoding="utf-8", errors="ignore")
        if event_name not in text:
            continue
        parsed = parse_report_matchup(text, fighter_a, fighter_b)
        if parsed:
            parsed["source"] = report_path.name
            return parsed
    return None


def _load_rows() -> list[dict]:
    with LIVE_LOG_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_candidates(session) -> tuple[list[dict], list[dict]]:
    fighters = {fighter.id: fighter for fighter in session.query(Fighter).all()}
    events = {event.id: event for event in session.query(Event).all()}
    fights = {}
    for fight in session.query(Fight).all():
        event = events.get(fight.event_id)
        if event:
            fa, fb = fighters.get(fight.fighter_a_id), fighters.get(fight.fighter_b_id)
            if fa and fb:
                fights[(event.name, pair_key(fa.name, fb.name))] = fight

    candidates, skipped = [], []
    for row in _load_rows():
        key = (row["event"].strip(), pair_key(row["fighter_a"], row["fighter_b"]))
        fight = fights.get(key)
        if not fight:
            skipped.append({"reason": "missing exact event/fight row", "row": row})
            continue
        if fight.prediction is not None:
            skipped.append({"reason": "prediction already exists", "row": row})
            continue
        report = _report_data(row["event"].strip(), row["fighter_a"], row["fighter_b"])
        if not report:
            skipped.append({"reason": "complete archived report not found", "row": row})
            continue
        candidates.append({"row": row, "fight": fight, "report": report})
    return candidates, skipped


def apply_candidates(session, candidates: list[dict]) -> Path:
    source_db = DATA_DIR / "ufc_predictor.db"
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup = BACKUP_DIR / f"ufc_predictor.db.before-prediction-recovery-{datetime.now():%Y%m%d%H%M%S}"
    shutil.copy2(source_db, backup)

    for item in candidates:
        row, fight, report = item["row"], item["fight"], item["report"]
        fa, fb = fight.fighter_a, fight.fighter_b
        predicted_id = fa.id if row["predicted_winner"] == fa.name else fb.id
        actual = fa if row["actual_winner"] == fa.name else fb if row["actual_winner"] == fb.name else None
        prob_under = report["prob_under"]
        session.add(Prediction(
            fight_id=fight.id,
            model_version="recovered-v1",
            predicted_at=report["predicted_at"],
            prob_fighter_a=report["prob_fighter_a"],
            prob_fighter_b=report["prob_fighter_b"],
            predicted_winner_id=predicted_id,
            prob_ko_tko=report["prob_ko_tko"],
            prob_submission=report["prob_submission"],
            prob_decision=report["prob_decision"],
            prob_under_2_5=prob_under if row["round_line"] == "under_2_5" else None,
            prob_under_3_5=prob_under if row["round_line"] == "under_3_5" else None,
            prob_goes_distance=1.0 - prob_under,
            confidence_score=max(report["prob_fighter_a"], report["prob_fighter_b"]),
            prediction_narrative=f"Recovered from {report['source']}\n{report['narrative']}",
            was_correct=row["winner_correct"] == "1",
            method_correct=row["method_correct"] == "1",
            round_correct=row["round_correct"] == "1",
        ))
    session.commit()
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="backup and insert complete candidates")
    args = parser.parse_args()
    init_db()
    session = get_session()
    try:
        candidates, skipped = find_candidates(session)
        print(f"Recovery candidates: {len(candidates)}")
        print(f"Skipped rows: {len(skipped)}")
        for item in skipped:
            if item["reason"] != "prediction already exists":
                row = item["row"]
                print(f"  {item['reason']}: {row['event']} | {row['fighter_a']} vs {row['fighter_b']}")
        if args.apply and candidates:
            backup = apply_candidates(session, candidates)
            print(f"Applied {len(candidates)} predictions; backup: {backup}")
        elif not args.apply:
            print("Dry run only; use --apply after reviewing the candidate count.")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
