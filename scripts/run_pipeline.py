"""
scripts/run_pipeline.py
────────────────────────
Master automation pipeline. Run this before every UFC event.

Does everything in the right order:
  1. Scrape any new completed events since last run
  2. Enrich any new fighters added
  3. Rebuild training dataset + retrain if 10+ new events
  4. Fetch current odds
  5. Generate predictions + save report to data/predictions/
  6. (Post-event) Score previous predictions against results

Usage:
    python scripts/run_pipeline.py                  # full pre-event run
    python scripts/run_pipeline.py --post-event     # score after event
    python scripts/run_pipeline.py --full-retrain   # force retrain
    python scripts/run_pipeline.py --no-odds        # skip odds fetch

Cron (every Tue + Fri at 9am):
    0 9 * * 2,5 cd /path/to/UFC_predictor && venv/bin/python scripts/run_pipeline.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import subprocess
import time
from datetime import datetime, timedelta
from loguru import logger

from src.database import init_db, get_session, Event, Fighter, Fight, Prediction, FighterStats
from config import PREDICTIONS_DIR


# ── Step 1: Scrape new events ─────────────────────────────────────────────────

def step_scrape_new_events(session) -> int:
    from src.ingestion.fight_scraper import get_all_events, get_event_fights
    from src.ingestion.data_loader import _load_fight
    from src.database import Event as EventModel
    from tqdm import tqdm

    # Cursor = latest event where EVERY fight is resolved, not just "some
    # fight resolved" (the old check). That weaker version breaks in a
    # real, fairly common scenario: opponent-replacement fights create a
    # brand-new Fight row that resolves immediately on creation, while the
    # stale pre-replacement row sits unresolved — so an event can show
    # "some resolved" long before it's actually done. A later event
    # getting even one fight resolved would then push the cursor past an
    # earlier, still-incomplete event, abandoning its remaining unresolved
    # fights permanently (confirmed happened for real: 2026-08-01's event
    # was abandoned once 2026-08-08's event got a result in, leaving 14 of
    # its 16 fights unresolved for over a week — see SESSION_LOG.md
    # 2026-08-09). Also using max(Event.date) alone breaks once
    # step_predict_next_event pre-creates an Event/Fight row for the
    # upcoming card — that event's date becomes "latest" before it has
    # happened, so its own results would never be picked up by a plain
    # date filter afterward.
    cutoff = datetime.utcnow() - timedelta(days=45)
    recent_events = (
        session.query(Event)
        .filter(Event.date.isnot(None), Event.date <= datetime.utcnow())
        .order_by(Event.date.desc())
        .all()
    )

    latest_fully_resolved_date = None
    incomplete_recent_names = set()
    for ev in recent_events:
        fights = session.query(Fight).filter_by(event_id=ev.id).all()
        is_complete = bool(fights) and all(f.winner_id is not None or f.finish_round is not None for f in fights)
        if is_complete and latest_fully_resolved_date is None:
            latest_fully_resolved_date = ev.date
        elif not is_complete and ev.date >= cutoff:
            incomplete_recent_names.add(ev.name)

    if latest_fully_resolved_date:
        logger.info(f"Latest FULLY resolved event: {latest_fully_resolved_date.date()}")
    if incomplete_recent_names:
        logger.info(f"Re-checking {len(incomplete_recent_names)} recent incomplete event(s) "
                    f"regardless of cursor: {sorted(incomplete_recent_names)}")

    all_events = list(reversed(get_all_events()))  # oldest first
    new_events = [
        e for e in all_events
        if e["date"] and (
            (not latest_fully_resolved_date or e["date"] > latest_fully_resolved_date)
            or e["name"] in incomplete_recent_names
        )
    ]

    if not new_events:
        logger.info("No new events to load")
        return 0

    logger.info(f"Loading {len(new_events)} new events...")
    elo_ratings = {}
    loaded = 0
    loaded_event_ids = []

    for event_data in tqdm(new_events, desc="New events"):
        # Get-or-create — an Event row may already exist as a pre-event placeholder
        # from step_predict_next_event. Always (re)process its fights: _load_fight
        # is idempotent and fills in results for existing unscored rows.
        event = session.query(EventModel).filter_by(name=event_data["name"]).first()
        if not event:
            event = EventModel(
                name=event_data["name"],
                date=event_data["date"],
                location=event_data.get("location", ""),
                is_ppv="Fight Night" not in event_data["name"],
            )
            session.add(event)
            session.flush()

        loaded_event_ids.append(event.id)

        for fight_data in get_event_fights(event_data["url"]):
            try:
                _load_fight(session, event, fight_data, elo_ratings)
            except Exception as e:
                logger.debug(f"Fight skip: {e}")

        session.commit()
        loaded += 1
        time.sleep(1.5)

    # Rebuild stats snapshots for new fights
    if loaded > 0:
        # Pass the exact event scope to enrichment so it does not scan every
        # historically incomplete fighter in the database.
        session.info["last_loaded_event_ids"] = loaded_event_ids
        from src.ingestion.data_loader import build_fighter_stats_snapshots
        build_fighter_stats_snapshots(session)

    logger.success(f"Loaded {loaded} new events")
    return loaded


# ── Step 2: Enrich new fighters ───────────────────────────────────────────────

def step_enrich_new_fighters(session) -> int:
    from src.ingestion.fight_scraper import search_fighter, get_fighter
    from tqdm import tqdm

    missing_query = session.query(Fighter).filter(
        (Fighter.reach_cm == None) | (Fighter.height_cm == None)
    )
    event_ids = session.info.pop("last_loaded_event_ids", [])
    if not event_ids:
        logger.info("No newly loaded event scope — skipping fighter enrichment")
        return 0

    missing = (
        missing_query
        .join(Fight, (Fight.fighter_a_id == Fighter.id) | (Fight.fighter_b_id == Fighter.id))
        .filter(Fight.event_id.in_(event_ids))
        .distinct()
        .all()
    )

    if not missing:
        logger.info("No fighters need enrichment")
        return 0

    logger.info(f"Enriching {len(missing)} fighters...")
    enriched = 0

    for fighter in tqdm(missing, desc="Enriching fighters"):
        try:
            # Fight scraping already stores the UFCStats profile URL. Prefer it
            # over a name search; names with accents, suffixes, or recent UFC
            # debuts are the most likely to fail fuzzy search.
            url = fighter.url or search_fighter(fighter.name)
            if not url:
                continue
            data = get_fighter(url)
            if not data:
                continue

            if not fighter.url:
                fighter.url = url

            for attr in ["height_cm", "reach_cm", "stance", "date_of_birth"]:
                if data.get(attr):
                    setattr(fighter, attr, data[attr])

            latest_stats = (
                session.query(FighterStats)
                .filter_by(fighter_id=fighter.id)
                .order_by(FighterStats.as_of_date.desc())
                .first()
            )
            if latest_stats:
                for attr in ["slpm", "strike_accuracy", "sapm", "strike_defense",
                             "td_avg", "td_accuracy", "td_defense", "sub_avg"]:
                    if data.get(attr) is not None:
                        setattr(latest_stats, attr, data[attr])

            session.commit()
            enriched += 1
            time.sleep(1.5)
        except Exception as e:
            logger.debug(f"Enrich failed {fighter.name}: {e}")
            session.rollback()

    logger.success(f"Enriched {enriched} fighters")
    return enriched


# ── Step 2b: Compute style features ──────────────────────────────────────────

def step_compute_styles() -> bool:
    """Compute style fingerprints, rolling windows, and momentum scores."""
    logger.info("Computing style features...")
    result = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "compute_styles.py")])
    if result.returncode == 0:
        logger.success("Style features computed")
    else:
        logger.error("Style computation failed")
    return result.returncode == 0


def step_compute_vulnerability() -> bool:
    """Compute opponent style vulnerability features."""
    logger.info("Computing style vulnerability features...")
    script = os.path.join(os.path.dirname(__file__), "compute_style_vulnerability.py")
    result = subprocess.run([sys.executable, script])
    if result.returncode == 0:
        logger.success("Style vulnerability computed")
    else:
        logger.warning("Style vulnerability computation failed (non-critical)")
    return result.returncode == 0


# ── Step 3: Retrain ───────────────────────────────────────────────────────────

def step_retrain(force: bool = False, new_events: int = 0) -> bool:
    if not force and new_events < 10:
        logger.info(f"{new_events} new events — skipping retrain (need 10+, or use --full-retrain)")
        return False

    csv = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "training_dataset.csv")
    if os.path.exists(csv):
        os.remove(csv)

    logger.info("Retraining model...")
    result = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "train_model.py")])
    success = result.returncode == 0
    if success:
        logger.success("Model retrained")
    else:
        logger.error("Retrain failed")
    return success


# ── Step 4: Fetch odds ────────────────────────────────────────────────────────

def step_fetch_odds(session, skip: bool = False) -> list:
    if skip:
        return []
    try:
        from src.database import BettingOdds
        from src.ingestion.odds_scraper import fetch_mma_odds, parse_odds_response, match_odds_to_db_fighters, store_odds

        raw = fetch_mma_odds()
        if not raw:
            return []
        parsed = parse_odds_response(raw)
        matched = match_odds_to_db_fighters(parsed, session)

        # Only tag a fight's odds as "opening" the first time we ever see a
        # line for it. store_odds() has no dedup — this runs once a day, so
        # blindly passing is_opening=True every time would tag every
        # subsequent daily snapshot "opening" too, for however many days
        # lead up to the event, defeating the point of the flag.
        first_time, routine = [], []
        for fo in matched:
            if not fo.get("matched"):
                continue
            fight = (
                session.query(Fight)
                .join(Event, Fight.event_id == Event.id)
                .filter(
                    ((Fight.fighter_a_id == fo["fighter_a_id"]) & (Fight.fighter_b_id == fo["fighter_b_id"]))
                    | ((Fight.fighter_a_id == fo["fighter_b_id"]) & (Fight.fighter_b_id == fo["fighter_a_id"])),
                    Fight.winner_id.is_(None),
                )
                .order_by(Event.date.desc(), Fight.id.desc())
                .first()
            )
            if fight is None:
                continue  # not a real upcoming fight in our DB (noise/hypothetical matchup) — store_odds() would drop it too
            has_prior_odds = session.query(BettingOdds).filter_by(fight_id=fight.id).first() is not None
            (routine if has_prior_odds else first_time).append(fo)

        stored = store_odds(first_time, session, is_opening=True) + store_odds(routine, session)
        logger.info(f"Fetched odds for {stored} fights ({len(first_time)} opening, {len(routine)} routine)")
        return [fo for fo in matched if fo.get("matched")]
    except Exception as e:
        logger.warning(f"Odds fetch failed: {e}")
        return []


# ── Step 5: Predict next event ────────────────────────────────────────────────

def step_predict_next_event(session, odds_data: list) -> str:
    from src.ingestion.fight_scraper import get_upcoming_events, get_event_fights
    from src.ingestion.data_loader import get_or_create_fighter, normalize_name
    from src.features.feature_builder import FeatureBuilder
    from src.models.predict import UFCPredictor
    from src.explainability.report_generator import ReportGenerator
    from rapidfuzz import fuzz

    upcoming = get_upcoming_events()
    if not upcoming:
        logger.warning("No upcoming events")
        return ""

    event_data = upcoming[0]
    event_name = event_data["name"]
    fight_date = event_data.get("date") or datetime.utcnow()
    logger.info(f"Predicting: {event_name}")

    # Get-or-create the Event row so placeholder Fight rows below can carry a real
    # event_id — otherwise step_scrape_new_events can't match them back up once the
    # event completes and creates duplicate Fight rows instead of filling in results.
    event = session.query(Event).filter_by(name=event_name).first()
    if not event:
        event = Event(
            name=event_name,
            date=fight_date,
            url=event_data.get("url", ""),
            location=event_data.get("location", ""),
            is_ppv="Fight Night" not in event_name,
        )
        session.add(event)
        session.flush()

    predictor = UFCPredictor()
    try:
        predictor.load()
    except Exception as e:
        logger.error(f"Model load failed: {e}. Run train_model.py first.")
        return ""

    builder = FeatureBuilder(session)
    report_gen = ReportGenerator()

    # Build odds lookup
    odds_map = {}
    for o in odds_data:
        key = (normalize_name(o.get("fighter_a", "")), normalize_name(o.get("fighter_b", "")))
        odds_map[key] = o

    report_lines = [
        f"\n{'═'*62}",
        f"  {event_name.upper()}",
        f"  Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        f"{'═'*62}\n",
    ]
    value_picks = []

    for f in get_event_fights(event_data["url"]):
        try:
            fa = get_or_create_fighter(session, f["fighter_a_name"], f.get("fighter_a_url", ""))
            fb = get_or_create_fighter(session, f["fighter_b_name"], f.get("fighter_b_url", ""))

            fight_obj = (
                session.query(Fight).filter_by(
                    event_id=event.id, fighter_a_id=fa.id, fighter_b_id=fb.id
                ).first() or
                session.query(Fight).filter_by(
                    event_id=event.id, fighter_a_id=fb.id, fighter_b_id=fa.id
                ).first()
            )
            if not fight_obj:
                fight_obj = Fight(
                    event_id=event.id,
                    fighter_a_id=fa.id, fighter_b_id=fb.id,
                    fight_date=fight_date, weight_class=f.get("weight_class", "")
                )
                session.add(fight_obj)
                session.flush()

            features = builder.build_matchup_features(
                fa.id, fb.id, fight_date,
                fight_weight_class=f.get("weight_class", ""),
            )
            features["is_title_fight"] = 1.0 if f.get("is_title_fight", False) else 0.0
            # weight_class re-enabled 2026-08-09 — the in-sample calibration bug that made
            # this worse (parked 2026-07-16) is fixed; genuine held-out calibration now
            # measurably improves log loss/Brier. See SESSION_LOG.md.
            pred = predictor.predict(features, fa.name, fb.name, weight_class=f.get("weight_class", ""))

            # Match odds
            fight_odds = None
            for (ok_a, ok_b), ov in odds_map.items():
                if (fuzz.token_sort_ratio(ok_a, normalize_name(fa.name)) > 80 and
                        fuzz.token_sort_ratio(ok_b, normalize_name(fb.name)) > 80):
                    fight_odds = ov
                    break

            # Store prediction (skip if already stored)
            if not session.query(Prediction).filter_by(fight_id=fight_obj.id).first():
                methods = pred.get("method_probabilities", {})
                rounds = pred.get("round_probabilities", {})
                session.add(Prediction(
                    fight_id=fight_obj.id,
                    model_version=pred["model_version"],
                    predicted_at=datetime.utcnow(),
                    prob_fighter_a=pred["prob_fighter_a"],
                    prob_fighter_b=pred["prob_fighter_b"],
                    predicted_winner_id=fa.id if pred["prob_fighter_a"] > 0.5 else fb.id,
                    prob_ko_tko=methods.get("ko_tko"),
                    prob_submission=methods.get("submission"),
                    prob_decision=methods.get("decision"),
                    prob_under_2_5=rounds.get("under_2_5"),
                    prob_under_3_5=rounds.get("under_3_5"),
                    prob_goes_distance=rounds.get("over_2_5") or rounds.get("over_3_5"),
                    confidence_score=pred["confidence"],
                    prediction_narrative=str(pred.get("explanation", "")),
                ))

            report_lines.append(report_gen.generate_fight_report(
                prediction=pred, odds_data=fight_odds,
                event_name=event_name, fight_date=event_data.get("date"),
                weight_class=f.get("weight_class", ""),
            ))

            if fight_odds:
                edge = pred["prob_fighter_a"] - fight_odds.get("fair_prob_a", 0.5)
                if abs(edge) > 0.07:
                    value_picks.append({
                        "fighter": fa.name if edge > 0 else fb.name,
                        "edge": abs(edge),
                        "model_prob": pred["prob_fighter_a"] if edge > 0 else pred["prob_fighter_b"],
                    })

        except Exception as e:
            logger.error(f"Prediction failed {f.get('fighter_a_name')} vs {f.get('fighter_b_name')}: {e}")

    session.commit()

    if value_picks:
        value_picks.sort(key=lambda x: x["edge"], reverse=True)
        report_lines += [f"\n{'═'*62}", "  TOP VALUE PICKS", f"{'═'*62}"]
        for i, p in enumerate(value_picks, 1):
            report_lines.append(f"  {i}. {p['fighter']}  (Model: {p['model_prob']:.1%}  Edge: +{p['edge']:.1%})")

    report = "\n".join(report_lines)
    print(report)

    fname = f"{event_name.replace(' ','_').replace(':','').replace('/','_')}_{datetime.utcnow().strftime('%Y%m%d')}.txt"
    path = PREDICTIONS_DIR / fname
    # Explicit UTF-8 -- Path.write_text() defaults to locale.getpreferredencoding(),
    # which is cp1252 on native Windows and can't encode the report's unicode
    # characters (═, →, etc.). Ubuntu (where the real automation runs) defaults to
    # UTF-8 so this likely never bit production, but it crashed every local Windows
    # run right after the DB writes succeeded -- real bug, not just a display glitch.
    path.write_text(report, encoding="utf-8")
    logger.success(f"Report saved: {path}")
    return str(path)


# ── Step 6: Score previous predictions ───────────────────────────────────────

def step_score_predictions(session):
    from src.evaluation.performance_tracker import PerformanceTracker
    tracker = PerformanceTracker(session)
    tracker.update_outcomes()
    tracker.print_report()


def step_auto_score_live_results(session):
    """
    Auto-detect and score any completed events that haven't been logged yet.
    Runs automatically after every pipeline execution — no manual --event flag needed.

    Logic:
      1. Find all events in DB that have completed fights (winner_id populated)
      2. Check which event names are already in live_accuracy.csv
      3. Score any that are missing
      4. Print the updated report
    """
    import csv
    from pathlib import Path
    from config import PREDICTIONS_DIR

    LIVE_LOG_PATH = PREDICTIONS_DIR / "live_accuracy.csv"

    # Get already-scored events from CSV — only count events with at least 3 scored fights
    scored_events = set()
    if LIVE_LOG_PATH.exists():
        with open(LIVE_LOG_PATH, newline="") as f:
            reader = csv.DictReader(f)
            from collections import Counter
            event_fight_counts = Counter()
            for row in reader:
                event_name = row.get("event", "").strip()
                if event_name and row.get("winner_correct", "") != "":
                    event_fight_counts[event_name] += 1
            scored_events = {name for name, count in event_fight_counts.items() if count >= 3}

    # Find completed events in DB not yet scored
    from src.database import Event, Fight
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    completed_events = (
        session.query(Event)
        .filter(Event.date <= now)
        .order_by(Event.date.desc())
        .limit(20)
        .all()
    )

    events_to_score = []
    for event in completed_events:
        if event.name in scored_events:
            continue
        # Check if this event has any completed fights
        completed_fights = session.query(Fight).filter(
            Fight.event_id == event.id,
            Fight.winner_id.isnot(None)
        ).count()
        if completed_fights > 0:
            events_to_score.append(event)

    if not events_to_score:
        logger.info("Auto-score: all completed events already logged")
        return

    logger.info(f"Auto-score: found {len(events_to_score)} unscored events")

    # Import score_event from log_live_results
    import importlib.util, sys, os
    script_path = os.path.join(os.path.dirname(__file__), "log_live_results.py")
    spec = importlib.util.spec_from_file_location("log_live_results", script_path)
    llr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(llr)

    for event in events_to_score:
        logger.info(f"Auto-scoring: {event.name}")
        try:
            llr.score_event(session, event.name)
        except Exception as e:
            logger.error(f"Failed to score {event.name}: {e}")

    # Print updated report
    logger.info("Auto-score complete — printing live accuracy report")
    try:
        llr.print_report(session)
    except Exception as e:
        logger.warning(f"Could not print report: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="UFC Predictor pipeline")
    parser.add_argument("--post-event",   action="store_true", help="Score predictions after event completes")
    parser.add_argument("--full-retrain", action="store_true", help="Force full dataset rebuild and retrain")
    parser.add_argument("--no-odds",      action="store_true", help="Skip odds fetch (no API key needed)")
    parser.add_argument("--no-auto-score", action="store_true", help="Skip auto-scoring of completed events")
    args = parser.parse_args()

    print("\n" + "═"*50)
    print("  UFC PREDICTOR PIPELINE")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═"*50 + "\n")

    init_db()
    session = get_session()

    if args.post_event:
        logger.info("Post-event mode: scoring predictions")
        step_score_predictions(session)
        if not args.no_auto_score:
            step_auto_score_live_results(session)
    else:
        logger.info("Pre-event mode: scrape → enrich → styles → vulnerability → (retrain) → predict")
        new_events = step_scrape_new_events(session)
        if new_events > 0:
            step_enrich_new_fighters(session)
            step_compute_styles()
            step_compute_vulnerability()
            # Auto-score any newly scraped completed events
            if not args.no_auto_score:
                step_auto_score_live_results(session)
        step_retrain(force=args.full_retrain, new_events=new_events)
        odds = step_fetch_odds(session, skip=args.no_odds)
        step_predict_next_event(session, odds)

    session.close()
    print("\n" + "═"*50)
    print("  PIPELINE COMPLETE")
    print("═"*50 + "\n")


if __name__ == "__main__":
    main()
