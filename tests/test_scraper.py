import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tocuk_scraper as scraper


class FeedTests(unittest.TestCase):
    def test_empty_source_does_not_overwrite_feed_and_fails(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scraper, "OUTPUT_DIR", tmp):
            feed = Path(tmp) / "tocuk.ics"
            feed.write_text("previous feed")
            with patch.object(scraper, "fetch_tito_event_rows", return_value=[]), patch.object(scraper, "HEALTH_FILE", Path(tmp) / ".health_status.json"):
                with self.assertRaisesRegex(RuntimeError, "returned no events"):
                    scraper.main()
            self.assertEqual(feed.read_text(), "previous feed")
            self.assertIn('"status": "error"', (Path(tmp) / ".health_status.json").read_text())

    def test_expired_regional_feed_is_emptied_and_url_preserved(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scraper, "OUTPUT_DIR", tmp):
            expired = Path(tmp) / "tocuk-online.ics"
            expired.write_text("BEGIN:VEVENT\nEND:VEVENT\n")
            scraper.write_regional_feeds(
                [{"slug": "live", "location": "Bristol"}],
                {"live": "BEGIN:VEVENT\r\nEND:VEVENT\r\n"},
            )
            self.assertEqual(expired.read_text().count("BEGIN:VEVENT"), 0)
            self.assertIn("END:VCALENDAR", expired.read_text())
            self.assertIn("BEGIN:VEVENT", (Path(tmp) / "tocuk-west.ics").read_text())
            self.assertFalse((Path(tmp) / "tocuk-north.ics").exists())
