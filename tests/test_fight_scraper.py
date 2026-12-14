import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.evaluation.performance_tracker import _round_prediction_correct
from src.ingestion.fight_scraper import (
    ScrapeUnavailableError,
    _absolute_url,
    _is_challenge_page,
    _solve_pow_challenge,
    get_all_events,
    get_event_fights,
)
from bs4 import BeautifulSoup
from scripts import scrape_fight_stats
from scripts.repair_event_results import is_resolved, stale_unresolved_rows


CURRENT_CHALLENGE = '''
<title>Loading…</title>
<p>Checking your browser…</p>
<script>
var nonce="test-current",
    target="00";
</script>
'''

LEGACY_CHALLENGE = '''
<title>Loading…</title>
<p>Checking your browser…</p>
<script>
var nonce="test-legacy";
var target = new Array(2 + 1);
</script>
'''


class FightScraperChallengeTests(unittest.TestCase):
    def test_detects_current_challenge(self):
        self.assertTrue(_is_challenge_page(CURRENT_CHALLENGE))

    def test_solves_current_direct_target_format(self):
        solution = _solve_pow_challenge(CURRENT_CHALLENGE)
        self.assertIsNotNone(solution)
        self.assertEqual(solution["nonce"], "test-current")
        self.assertTrue(solution["n"] >= 0)

    def test_solves_legacy_difficulty_format(self):
        solution = _solve_pow_challenge(LEGACY_CHALLENGE)
        self.assertIsNotNone(solution)
        self.assertEqual(solution["nonce"], "test-legacy")
        self.assertTrue(solution["n"] >= 0)

    def test_rejects_challenge_without_parameters(self):
        self.assertIsNone(_solve_pow_challenge("Checking your browser…"))

    def test_normalizes_relative_ufcstats_links(self):
        self.assertEqual(
            _absolute_url("/event-details/example"),
            "http://www.ufcstats.com/event-details/example",
        )

    @patch("scripts.scrape_fight_stats._get_ufcstats")
    def test_fight_stats_scraper_uses_shared_fetcher(self, shared_fetcher):
        sentinel = object()
        shared_fetcher.return_value = sentinel
        self.assertIs(scrape_fight_stats._get("https://example.test/fight"), sentinel)
        shared_fetcher.assert_called_once_with("https://example.test/fight")

    @patch("src.ingestion.fight_scraper._get", return_value=None)
    def test_completed_event_fetch_failure_is_not_reported_as_empty_data(self, fetch):
        with self.assertRaises(ScrapeUnavailableError):
            get_all_events()

    def test_title_round_scoring_uses_under_3_5(self):
        prediction = SimpleNamespace(prob_under_2_5=0.1, prob_under_3_5=0.8)
        fight = SimpleNamespace(is_title_fight=True, finish_round=3, method="KO_TKO")
        self.assertTrue(_round_prediction_correct(prediction, fight))

    def test_regular_round_scoring_uses_under_2_5(self):
        prediction = SimpleNamespace(prob_under_2_5=0.8, prob_under_3_5=None)
        fight = SimpleNamespace(is_title_fight=False, finish_round=3, method="KO_TKO")
        self.assertFalse(_round_prediction_correct(prediction, fight))

    @patch("src.ingestion.fight_scraper._get")
    def test_empty_event_page_is_not_reported_as_no_fights(self, fetch):
        fetch.return_value = BeautifulSoup("<html><body></body></html>", "lxml")
        with self.assertRaises(ScrapeUnavailableError):
            get_event_fights("https://example.test/event")


class RepairEventGuardTests(unittest.TestCase):
    def test_is_resolved_accepts_winner_or_finish_round(self):
        self.assertTrue(is_resolved(SimpleNamespace(winner_id=1, finish_round=None)))
        self.assertTrue(is_resolved(SimpleNamespace(winner_id=None, finish_round=3)))
        self.assertFalse(is_resolved(SimpleNamespace(winner_id=None, finish_round=None)))

    def test_stale_unresolved_rows_excludes_live_matches_and_resolved_rows(self):
        live = SimpleNamespace(id=10, winner_id=None, finish_round=None)
        stale = SimpleNamespace(id=11, winner_id=None, finish_round=None)
        resolved = SimpleNamespace(id=12, winner_id=99, finish_round=3)
        self.assertEqual(stale_unresolved_rows([live, stale, resolved], {10}), [stale])


if __name__ == "__main__":
    unittest.main()
