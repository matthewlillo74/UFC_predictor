"""
src/evaluation/performance_tracker.py
───────────────────────────────────────
Tracks model performance over time.

Compares stored predictions (made BEFORE fights) against actual results.
Measures: winner accuracy, method accuracy, calibration, simulated ROI.

This is what separates a serious prediction system from a toy.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import math
from datetime import datetime
from typing import Optional
import pandas as pd
from loguru import logger
from sqlalchemy.orm import Session


def _round_prediction_correct(prediction, fight) -> Optional[bool]:
    """Evaluate the stored early-finish probability for the fight's round line."""
    if fight.finish_round is None or not fight.method:
        return None

    if fight.is_title_fight:
        prob_under = prediction.prob_under_3_5
        threshold = 3
    else:
        prob_under = prediction.prob_under_2_5
        threshold = 2

    if prob_under is None:
        return None

    actual_under = (
        fight.method in ("KO_TKO", "Submission")
        and fight.finish_round <= threshold
    )
    return (prob_under > 0.5) == actual_under


class PerformanceTracker:
    """
    Measures prediction accuracy and betting ROI over time.

    Usage:
        tracker = PerformanceTracker(session)
        tracker.update_outcomes()        # call after each event
        summary = tracker.get_summary()
        tracker.print_report()
    """

    def __init__(self, db_session: Session):
        self.session = db_session

    def update_outcomes(self, event_id: int = None):
        """
        After an event completes, match stored predictions against results.
        Updates was_correct, method_correct, round_correct on each Prediction.

        Args:
            event_id: If provided, only update predictions for this event.
                      If None, update all unresolved predictions.
        """
        from src.database import Prediction, Fight

        query = (
            self.session.query(Prediction)
            .join(Fight, Prediction.fight_id == Fight.id)
            .filter(Prediction.was_correct == None)  # unresolved
            .filter(Fight.winner_id != None)          # fight has result
        )

        if event_id:
            query = query.filter(Fight.event_id == event_id)

        predictions = query.all()
        updated = 0

        for pred in predictions:
            fight = self.session.query(Fight).get(pred.fight_id)
            if not fight or fight.winner_id is None:
                continue

            # Winner correct?
            predicted_winner_id = pred.predicted_winner_id
            pred.was_correct = (predicted_winner_id == fight.winner_id)

            # Method correct?
            if pred.prob_ko_tko is not None and fight.method:
                method_map = {"KO_TKO": "ko_tko", "Submission": "submission", "Decision": "decision"}
                predicted_method = max(
                    method_map,
                    key=lambda m: getattr(pred, f"prob_{method_map[m]}", 0) or 0
                )
                pred.method_correct = (predicted_method == fight.method)

            round_correct = _round_prediction_correct(pred, fight)
            if round_correct is not None:
                pred.round_correct = round_correct

            updated += 1

        self.session.commit()
        logger.info(f"Updated {updated} prediction outcomes")

    def get_summary(self, since: Optional[datetime] = None) -> dict:
        """
        Return overall accuracy metrics.
        """
        from src.database import Prediction, Fight

        query = (
            self.session.query(Prediction)
            .join(Fight)
            .filter(Prediction.was_correct != None)
        )

        if since:
            query = query.filter(Fight.fight_date >= since)

        preds = query.all()

        if not preds:
            return {"error": "No resolved predictions found"}

        total = len(preds)
        correct = sum(1 for p in preds if p.was_correct)
        method_preds = [p for p in preds if p.method_correct is not None]
        method_correct = sum(1 for p in method_preds if p.method_correct)
        confidence_pairs = [
            (float(p.confidence_score), bool(p.was_correct))
            for p in preds
            if p.confidence_score is not None
        ]
        brier = (
            sum((prob - int(correct)) ** 2 for prob, correct in confidence_pairs)
            / len(confidence_pairs)
            if confidence_pairs else None
        )
        log_loss = (
            -sum(math.log(max(prob if correct else 1 - prob, 1e-15))
                 for prob, correct in confidence_pairs) / len(confidence_pairs)
            if confidence_pairs else None
        )

        return {
            "total_predictions": total,
            "winner_correct":    correct,
            "winner_accuracy":   round(correct / total, 4),
            "method_predictions": len(method_preds),
            "method_accuracy":   round(method_correct / len(method_preds), 4) if method_preds else None,
            "avg_confidence":    round(sum(p.confidence_score or 0 for p in preds) / total, 4),
            "confidence_brier":  round(brier, 4) if brier is not None else None,
            "confidence_log_loss": round(log_loss, 4) if log_loss is not None else None,
        }

    def get_calibration_data(self) -> pd.DataFrame:
        """
        Check if predicted probabilities match actual win rates.

        A well-calibrated model's 65% predictions should win ~65% of the time.
        Returns DataFrame showing predicted vs actual win rates by probability bucket.
        """
        from src.database import Prediction

        preds = self.session.query(Prediction).filter(Prediction.was_correct != None).all()
        if not preds:
            return pd.DataFrame()

        rows = [{
            # Confidence is the probability assigned to the side the model
            # actually picked. Comparing prob_fighter_a to overall correctness
            # is invalid when fighter B was selected.
            "prob": p.confidence_score,
            "correct": int(p.was_correct),
        } for p in preds if p.confidence_score is not None]

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["bucket"] = pd.cut(df["prob"], bins=[0, .50, .55, .60, .65, .70, .75, .80, .90, 1.0])
        summary = df.groupby("bucket").agg(
            count=("correct", "count"),
            actual_win_rate=("correct", "mean"),
            avg_prob=("prob", "mean"),
        ).reset_index()

        return summary

    def get_method_breakdown(self) -> pd.DataFrame:
        """Return predicted-versus-actual method counts for resolved fights."""
        from src.database import Prediction, Fight

        rows = []
        predictions = (
            self.session.query(Prediction, Fight)
            .join(Fight, Prediction.fight_id == Fight.id)
            .filter(Prediction.was_correct != None, Fight.method.isnot(None))
            .all()
        )
        for prediction, fight in predictions:
            probabilities = {
                "KO_TKO": prediction.prob_ko_tko or 0.0,
                "Submission": prediction.prob_submission or 0.0,
                "Decision": prediction.prob_decision or 0.0,
            }
            rows.append({
                "predicted_method": max(probabilities, key=probabilities.get),
                "actual_method": fight.method,
            })
        if not rows:
            return pd.DataFrame()
        return (
            pd.DataFrame(rows)
            .pivot_table(
                index="predicted_method", columns="actual_method",
                values="predicted_method", aggfunc="size", fill_value=0,
            )
            .reset_index()
        )

    def simulate_roi(
        self,
        stake_per_bet: float = 100.0,
        min_edge: float = 0.05,
        closing_only: bool = True,
    ) -> dict:
        """
        Simulate betting ROI using stored predictions + odds.

        Only bets when model edge exceeds min_edge threshold.
        """
        from src.database import Prediction, Fight, BettingOdds
        from src.betting.value_detector import classify_value
        from sqlalchemy import func

        def latest_odds_per_fight(closing_only: bool):
            filters = [BettingOdds.is_closing.is_(True)] if closing_only else []
            latest_ids = (
                self.session.query(func.max(BettingOdds.id).label("latest_id"))
                .filter(*filters)
                .group_by(BettingOdds.fight_id)
                .subquery()
            )
            return (
                self.session.query(Prediction, Fight, BettingOdds)
                .join(Fight, Prediction.fight_id == Fight.id)
                .join(BettingOdds, BettingOdds.fight_id == Fight.id)
                .join(latest_ids, BettingOdds.id == latest_ids.c.latest_id)
                .filter(Prediction.was_correct != None)
                .all()
            )

        # A fight may have several labeled closing snapshots. Use the latest
        # one once, rather than counting every snapshot as another bet.
        results = latest_odds_per_fight(closing_only=closing_only)

        bets = []
        for pred, fight, odds in results:
            if fight.winner_id is None:
                continue

            # Edge is checked on both sides — value isn't always on fighter A, and
            # `pred.was_correct` reflects whether the model's overall favorite won,
            # not whether the specific side we'd bet on (by edge) won.
            value_a = classify_value(
                pred.prob_fighter_a, odds.implied_prob_a or 0.5,
                odds.odds_fighter_a, min_edge=min_edge,
            )
            value_b = classify_value(
                pred.prob_fighter_b, odds.implied_prob_b or 0.5,
                odds.odds_fighter_b, min_edge=min_edge,
            )

            if value_a["bettable_value"] and (
                not value_b["bettable_value"] or value_a["edge"] >= value_b["edge"]
            ):
                side, o, edge, won = "A", odds.odds_fighter_a, value_a["edge"], (fight.winner_id == fight.fighter_a_id)
            elif value_b["bettable_value"]:
                side, o, edge, won = "B", odds.odds_fighter_b, value_b["edge"], (fight.winner_id == fight.fighter_b_id)
            else:
                continue

            if o is not None and won:
                payout = stake_per_bet * (100 / abs(o)) if o < 0 else stake_per_bet * (o / 100)
                profit = payout
            else:
                profit = -stake_per_bet
            bets.append({"fighter": side, "edge": edge, "profit": profit, "won": won})

        if not bets:
            source = "closing odds" if closing_only else "latest available odds"
            return {"error": f"No value bets found with {source} and current settings"}

        total_staked = len(bets) * stake_per_bet
        total_profit = sum(b["profit"] for b in bets)
        wins = sum(1 for b in bets if b["won"])

        return {
            "total_bets":    len(bets),
            "wins":          wins,
            "losses":        len(bets) - wins,
            "total_staked":  round(total_staked, 2),
            "total_profit":  round(total_profit, 2),
            "roi_pct":       round((total_profit / total_staked) * 100, 2),
            "win_rate":      round(wins / len(bets), 4),
            "min_edge_used": min_edge,
            "odds_source": "closing" if closing_only else "latest",
            "value_guardrails": {
                "min_upset_prob": 0.25,
                "max_underdog_odds": 400,
            },
        }

    def print_report(self):
        """Print a formatted performance report to console."""
        summary = self.get_summary()

        print("\n" + "═" * 50)
        print("  PREDICTION PERFORMANCE REPORT")
        print("═" * 50)

        if "error" in summary:
            print(f"  {summary['error']}")
            print("  Run update_outcomes() after fights complete.")
        else:
            print(f"  Total predictions:  {summary['total_predictions']}")
            print(f"  Winner accuracy:    {summary['winner_accuracy']:.1%}")
            if summary.get("method_accuracy"):
                print(f"  Method accuracy:    {summary['method_accuracy']:.1%}")
            print(f"  Avg confidence:     {summary['avg_confidence']:.1%}")

        roi = self.simulate_roi()
        if "error" not in roi:
            print(f"\n  SIMULATED BETTING ROI")
            print(f"  Total bets:    {roi['total_bets']}")
            print(f"  Win rate:      {roi['win_rate']:.1%}")
            print(f"  ROI:           {roi['roi_pct']:+.1f}%")

        print("═" * 50 + "\n")
