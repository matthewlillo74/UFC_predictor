"""Safely reconcile one event's fight results against the live ufcstats page.

Usage:
    python scripts/repair_event_results.py --event-id 785
    python scripts/repair_event_results.py --event-id 785 --remove-stale
    python scripts/repair_event_results.py --event-id 785 --remove-stale --apply
    python scripts/repair_event_results.py --event-id 800 --rebuild-unresolved --apply

The default is a dry run. It refuses to apply anything unless every scraped
fight matches exactly one existing Fight row for the selected event. Stale
unresolved rows are only removed when --remove-stale is explicitly supplied.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger

from src.database import Event, Fight, Fighter, Prediction, get_session, init_db
from src.ingestion.data_loader import normalize_name, _load_fight
from src.ingestion.fight_scraper import get_event_fights


def is_resolved(fight) -> bool:
    """Return whether a fight has any recorded completion result."""
    return fight.winner_id is not None or fight.finish_round is not None


def stale_unresolved_rows(fights, matched_ids: set[int]) -> list:
    """Find unresolved DB rows not represented by the verified live card."""
    return [
        fight for fight in fights
        if fight.id not in matched_ids
        and fight.winner_id is None
        and fight.finish_round is None
    ]


def _find_fighter(session, name: str, url: str):
    if url:
        fighter = session.query(Fighter).filter_by(url=url).first()
        if fighter:
            return fighter
    return session.query(Fighter).filter_by(name_normalized=normalize_name(name)).first()


def reconcile_event(session, event: Event, allow_replacements: bool = False) -> tuple[list[dict], list[str]]:
    scraped = get_event_fights(event.url)
    if not scraped:
        return [], [f"No fights returned for event {event.id} ({event.name})"]

    matches = []
    problems = []
    for fd in scraped:
        fa = _find_fighter(session, fd["fighter_a_name"], fd.get("fighter_a_url", ""))
        fb = _find_fighter(session, fd["fighter_b_name"], fd.get("fighter_b_url", ""))
        replacement = False
        if not fa or not fb:
            if not allow_replacements or (fa is None and fb is None):
                problems.append(
                    f"Missing fighter mapping: {fd['fighter_a_name']} vs {fd['fighter_b_name']}"
                )
                continue

            known = fa or fb
            stale_rows = session.query(Fight).filter(
                Fight.event_id == event.id,
                Fight.winner_id.is_(None),
                Fight.finish_round.is_(None),
                ((Fight.fighter_a_id == known.id) | (Fight.fighter_b_id == known.id)),
            ).all()
            if len(stale_rows) != 1:
                problems.append(
                    f"Replacement candidate for {known.name} is ambiguous; found {len(stale_rows)} stale rows"
                )
                continue

            missing_name = fd["fighter_a_name"] if fa is None else fd["fighter_b_name"]
            missing_url = fd.get("fighter_a_url", "") if fa is None else fd.get("fighter_b_url", "")
            missing = Fighter(
                name=missing_name,
                name_normalized=normalize_name(missing_name),
                url=missing_url,
            )
            session.add(missing)
            session.flush()
            if fa is None:
                fa = missing
            else:
                fb = missing
            replacement = True

        rows = session.query(Fight).filter(
            Fight.event_id == event.id,
            (
                ((Fight.fighter_a_id == fa.id) & (Fight.fighter_b_id == fb.id)) |
                ((Fight.fighter_a_id == fb.id) & (Fight.fighter_b_id == fa.id))
            ),
        ).all()
        if replacement:
            rows = stale_rows
        if len(rows) != 1:
            problems.append(
                f"Expected exactly one DB fight for {fa.name} vs {fb.name}; found {len(rows)}"
            )
            continue
        matches.append({"fight": rows[0], "fd": fd, "live_a": fa, "live_b": fb, "replacement": replacement})

    if len(matches) != len(scraped):
        problems.append(f"Matched {len(matches)}/{len(scraped)} scraped fights")
    return matches, problems


def _result_values(fight: Fight, fd: dict, live_a_id: int, live_b_id: int) -> dict:
    if fd["winner"] == "fighter_a":
        winner_id = live_a_id
    elif fd["winner"] == "fighter_b":
        winner_id = live_b_id
    else:
        winner_id = None
    return {
        "winner_id": winner_id,
        "method": fd.get("method"),
        "finish_round": fd.get("finish_round"),
        "finish_time": fd.get("finish_time"),
        "weight_class": fd.get("weight_class", ""),
        "is_title_fight": fd.get("is_title_fight", False),
        "fight_url": fd.get("fight_url", ""),
    }


def rebuild_unresolved_event(session, event: Event, apply: bool) -> int:
    """Replace an entirely unresolved placeholder card with the live card.

    This is deliberately separate from normal reconciliation: it is only safe
    when every existing fight is unresolved, because the old rows may represent
    an outdated pre-event matchup list rather than the fights that happened.
    """
    scraped = get_event_fights(event.url)
    existing = session.query(Fight).filter_by(event_id=event.id).all()
    resolved = [fight for fight in existing if is_resolved(fight)]
    if resolved:
        logger.error(
            f"Refusing --rebuild-unresolved for Event {event.id}: "
            f"{len(resolved)} fight(s) already have results"
        )
        session.rollback()
        return 1
    logger.info(
        f"Verified live card has {len(scraped)} fights; event currently has "
        f"{len(existing)} unresolved placeholder rows"
    )
    if not apply:
        session.rollback()
        logger.info("Dry run only: use --apply to rebuild the unresolved event")
        return 0

    for fight in existing:
        prediction = session.query(Prediction).filter_by(fight_id=fight.id).first()
        if prediction:
            session.delete(prediction)
        session.delete(fight)
    session.flush()

    elo_ratings = {}
    for fight_data in scraped:
        _load_fight(session, event, fight_data, elo_ratings)
    session.commit()
    logger.success(f"Rebuilt Event {event.id} with {len(scraped)} verified live fights")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-id", type=int, required=True)
    parser.add_argument("--apply", action="store_true", help="Commit the verified repair")
    parser.add_argument("--allow-replacements", action="store_true",
                        help="Allow one verified unresolved opponent replacement")
    parser.add_argument("--remove-stale", action="store_true",
                        help="Allow removal of unresolved DB fights absent from the live card")
    parser.add_argument("--rebuild-unresolved", action="store_true",
                        help="Replace an entirely unresolved placeholder card from the live page")
    args = parser.parse_args()

    init_db()
    session = get_session()
    event = session.get(Event, args.event_id)
    if not event or not event.url:
        logger.error(f"Event {args.event_id} not found or has no URL")
        session.close()
        return 1

    if args.rebuild_unresolved:
        result = rebuild_unresolved_event(session, event, args.apply)
        session.close()
        return result

    matches, problems = reconcile_event(session, event, args.allow_replacements)
    if problems:
        for problem in problems:
            logger.error(problem)
        session.rollback()
        session.close()
        return 1

    matched_ids = {match["fight"].id for match in matches}
    stale_rows = stale_unresolved_rows(
        session.query(Fight).filter_by(event_id=event.id).all(), matched_ids
    )
    if stale_rows and not args.remove_stale:
        ids = ", ".join(str(fight.id) for fight in stale_rows)
        problems.append(
            f"Found unresolved DB fight row(s) absent from the live card (fight_ids: {ids}); "
            "rerun with --remove-stale only after reviewing the dry run"
        )
    for fight in stale_rows:
        logger.warning(
            f"Stale unresolved Fight {fight.id}: {fight.fighter_a_id} vs {fight.fighter_b_id} "
            "is absent from the verified live card"
        )

    changes = []
    for match in matches:
        fight = match["fight"]
        fd = match["fd"]
        live_a = match["live_a"]
        live_b = match["live_b"]
        if is_resolved(fight):
            # A repair run reconciles the complete live card, but most rows in
            # a partially broken event are already correct. Verify those rows
            # through reconcile_event() and leave them untouched; only repair
            # genuinely unresolved fights below.
            logger.debug(f"Fight {fight.id} is already resolved; leaving it unchanged")
            continue
        if match["replacement"]:
            stale_prediction = session.query(Prediction).filter_by(fight_id=fight.id).first()
            if stale_prediction:
                session.delete(stale_prediction)
                logger.info(f"Fight {fight.id}: removing stale prediction for opponent replacement")
            if fight.fighter_a_id == live_a.id:
                replacement_ids = {"fighter_b_id": live_b.id}
            elif fight.fighter_b_id == live_a.id:
                replacement_ids = {"fighter_a_id": live_b.id}
            else:
                problems.append(f"Replacement fighter pairing is inconsistent for Fight {fight.id}")
                continue
        else:
            replacement_ids = {}
        values = {
            **replacement_ids,
            **_result_values(fight, fd, live_a.id, live_b.id),
        }
        changes.append((fight, values))
        logger.info(f"Fight {fight.id}: {fd['fighter_a_name']} vs {fd['fighter_b_name']} -> {values['method']} R{values['finish_round']}")

    if problems:
        for problem in problems:
            logger.error(problem)
        session.rollback()
        session.close()
        return 1

    if args.apply:
        for fight in stale_rows:
            stale_prediction = session.query(Prediction).filter_by(fight_id=fight.id).first()
            if stale_prediction:
                session.delete(stale_prediction)
                logger.info(f"Removing prediction for stale Fight {fight.id}")
            session.delete(fight)
            logger.info(f"Removed stale Fight {fight.id}")
        for fight, values in changes:
            for key, value in values.items():
                setattr(fight, key, value)
        session.commit()
        logger.success(f"Applied {len(changes)} result updates for Event {event.id}")
    else:
        session.rollback()
        logger.info(f"Dry run only: {len(changes)} verified updates; use --apply to commit")

    session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
